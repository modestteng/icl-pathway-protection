"""Queue unchanged author kernels; commit only after the full chunk is checked.

exp039 engine.py with two explicit arguments instead of globals: the arm's own
fork stage (offset of the protection batch cycle) and the protected path set.
"""
import science as R
from common import *


@jax.jit
def split_keys(data_key, model_key):
    dn, dk = jax.random.split(data_key)
    mn, mk = jax.random.split(model_key)
    return dn, dk, mn, mk


@eqx.filter_jit
def packed_status(model, state, metrics, kind):
    losses = (metrics['loss'], metrics.get('protection_loss', jnp.asarray([])))
    finite = R.finite_candidate(model, (state, losses)).astype(jnp.float32)
    if kind == 'A':
        return jnp.stack((finite, jnp.float32(1), jnp.float32(0), jnp.float32(1), jnp.float32(0), jnp.float32(0)))
    d = metrics['projection']
    return jnp.stack((finite, d['success'].astype(jnp.float32), d['relative_constraint_violation'],
                      d['update_norm_ratio'], d['correction_norm_ratio'], d['projected'].astype(jnp.float32)))


_STEP_KERNELS = {}


def _compiled_kernels(model_template, optimizer, kind, rho, path_ids):
    path_ids = tuple(path_ids)
    cache_key = (id(optimizer), kind, float(rho), path_ids)
    if cache_key in _STEP_KERNELS:
        return _STEP_KERNELS[cache_key]
    _, static_model = eqx.partition(model_template, eqx.is_array)
    train_raw = main.train_step.__wrapped__
    finite_raw = R.finite_candidate.__wrapped__
    adam_raw = R.adam_update_from_state.__wrapped__
    constrain_raw = R.constrain_update.__wrapped__
    task_raw = R.task_objective.__wrapped__
    func_raw = R.functional_objective.__wrapped__

    @jax.jit
    def step_primary(dyn_m, state, x, y, mk):
        m = eqx.combine(dyn_m, static_model)
        metrics, new_m, new_st = train_raw(
            model=m, fwd_fn=R.FWD, optimizer=optimizer, opt_state=state,
            microbs=BS, weight_decay=0., x=x, y=y, key=mk)
        return metrics, eqx.filter(new_m, eqx.is_array), new_st

    @jax.jit
    def status_a(dyn_m, state, loss):
        m = eqx.combine(dyn_m, static_model)
        fin = finite_raw(m, (state, (loss, jnp.asarray([])))).astype(jnp.float32)
        return jnp.stack((fin, jnp.float32(1), jnp.float32(0), jnp.float32(1), jnp.float32(0), jnp.float32(0)))

    if kind == 'A':
        bundle = (static_model, step_primary, status_a)
        _STEP_KERNELS[cache_key] = bundle
        return bundle

    @jax.jit
    def adam_step(new_state):
        return adam_raw(new_state)

    @jax.jit
    def constrain_step(dyn_m, raw, gradients):
        m = eqx.combine(dyn_m, static_model)
        new_m, diag = constrain_raw(m, raw, gradients, float(rho))
        return eqx.filter(new_m, eqx.is_array), diag

    @jax.jit
    def status_cp(dyn_m, state, loss, prot_loss, d):
        m = eqx.combine(dyn_m, static_model)
        fin = finite_raw(m, (state, (loss, prot_loss))).astype(jnp.float32)
        return jnp.stack((fin, d['success'].astype(jnp.float32), d['relative_constraint_violation'],
                          d['update_norm_ratio'], d['correction_norm_ratio'], d['projected'].astype(jnp.float32)))

    if kind == 'C':
        n_per_task = int(SETTINGS['protection_bs_per_task'])
        c_keys = tuple(jax.random.split(jax.random.fold_in(KEY, i), n_per_task) for i in range(2))

        @jax.jit
        def task_grad(dyn_m, px_i, py_i, keys_i):
            m = eqx.combine(dyn_m, static_model)
            loss, grad = task_raw(m, px_i, py_i, keys_i)
            return loss, eqx.filter(grad, eqx.is_array)

        bundle = (static_model, step_primary, adam_step, task_grad, c_keys, constrain_step, status_cp)
    elif kind == 'P':
        n_total = 2 * int(SETTINGS['protection_bs_per_task'])
        p_keys = jax.random.split(KEY, n_total)

        @jax.jit
        def func_grad(dyn_m, xx, yy, keys_p):
            m = eqx.combine(dyn_m, static_model)
            loss, grad = func_raw(m, xx, yy, keys_p, path_ids)
            return loss, eqx.filter(grad, eqx.is_array)

        bundle = (static_model, step_primary, adam_step, func_grad, p_keys, constrain_step, status_cp)
    else:
        raise ValueError('kind must be A, C or P')

    _STEP_KERNELS[cache_key] = bundle
    return bundle


def queue_steps(ck, count, kind, rho, path_ids, sample, optimizer, cache, start_stage, audit_offsets=()):
    """Run ``count`` author steps (A) or protected steps (C/P); validate before commit."""
    start_offset = (int(ck['iter']) - int(start_stage)) // BS
    hit_audit = any((start_offset + step_i) in audit_offsets for step_i in range(count))
    if not hit_audit:
        dyn_m = eqx.filter(ck['model'], eqx.is_array)
        state = ck['opt_state']
        d_seed = ck['seeds']['train_data_seed']
        m_seed = ck['seeds']['train_model_seed']
        it = int(ck['iter'])
        pending = []
        kernels = _compiled_kernels(ck['model'], optimizer, kind, rho, path_ids)
        static_model = kernels[0]
        if kind == 'A':
            _, step_primary, status_a = kernels
            for _ in range(count):
                d_seed, dk, m_seed, mk = split_keys(d_seed, m_seed)
                batch = sample(dk)
                metrics, dyn_m, state = step_primary(dyn_m, state, batch['examples'], batch['labels'], mk)
                pending.append(status_a(dyn_m, state, metrics['loss']))
                it += BS
        elif kind == 'C':
            _, step_primary, adam_step, task_grad, c_keys, constrain_step, status_cp = kernels
            for _ in range(count):
                d_seed, dk, m_seed, mk = split_keys(d_seed, m_seed)
                batch = sample(dk)
                offset = (it - int(start_stage)) // BS
                px, py = cache[offset % len(cache)]
                metrics, _, state = step_primary(dyn_m, state, batch['examples'], batch['labels'], mk)
                raw = adam_step(state)
                l0, g0 = task_grad(dyn_m, px[0], py[0], c_keys[0])
                l1, g1 = task_grad(dyn_m, px[1], py[1], c_keys[1])
                dyn_m, diag = constrain_step(dyn_m, raw, (g0, g1))
                pending.append(status_cp(dyn_m, state, metrics['loss'], jnp.asarray([l0, l1]), diag))
                it += BS
        else:
            _, step_primary, adam_step, func_grad, p_keys, constrain_step, status_cp = kernels
            for _ in range(count):
                d_seed, dk, m_seed, mk = split_keys(d_seed, m_seed)
                batch = sample(dk)
                offset = (it - int(start_stage)) // BS
                px, py = cache[offset % len(cache)]
                metrics, _, state = step_primary(dyn_m, state, batch['examples'], batch['labels'], mk)
                raw = adam_step(state)
                xx, yy = px.reshape(-1, 3, 512), py.reshape(-1, 3)
                loss_p, gp = func_grad(dyn_m, xx, yy, p_keys)
                dyn_m, diag = constrain_step(dyn_m, raw, (gp,))
                pending.append(status_cp(dyn_m, state, metrics['loss'], jnp.asarray([loss_p]), diag))
                it += BS
        status = np.asarray(jax.device_get(jnp.stack(pending)))
        valid = ((status[:, 0] == 1) & (status[:, 1] == 1) & np.isfinite(status).all(axis=1)
                 & (status[:, 2] <= SETTINGS['numeric_projection_relative_violation_max']))
        if not valid.all():
            raise RuntimeError('Uncommitted chunk rejected; first invalid offset=' + str(int(np.flatnonzero(~valid)[0]))
                               + ' status=' + repr(status.tolist()))
        keys = dict(ck['seeds'], train_data_seed=d_seed, train_model_seed=m_seed)
        current = dict(ck, model=eqx.combine(dyn_m, static_model), opt_state=state, iter=it, seeds=keys)
        return current, status, None

    current = dict(ck, seeds=dict(ck['seeds']))
    pending, audit = [], None
    for _ in range(count):
        old = current
        dn, dk, mn, mk = split_keys(old['seeds']['train_data_seed'], old['seeds']['train_model_seed'])
        batch = sample(dk)
        offset = (int(old['iter']) - int(start_stage)) // BS
        if kind == 'A':
            metrics, model, state = main.train_step(model=old['model'], fwd_fn=R.FWD, optimizer=optimizer,
                opt_state=old['opt_state'], microbs=BS, weight_decay=0., x=batch['examples'],
                y=batch['labels'], key=mk)
        else:
            px, py = cache[offset % len(cache)]
            metrics, model, state, raw, gradients = R.modified_step(old['model'], old['opt_state'],
                batch['examples'], batch['labels'], mk, px, py, kind, rho, path_ids, optimizer)
            if offset in audit_offsets:
                assert count == 1, 'audit updates remain individual transaction boundaries'
                audit = (int(old['iter']), old['model'], model, raw, gradients, px, py)
        pending.append(packed_status(model, state, metrics, kind))
        keys = dict(old['seeds'], train_data_seed=dn, train_model_seed=mn)
        current = dict(old, model=model, opt_state=state, iter=int(old['iter']) + BS, seeds=keys)
    status = np.asarray(jax.device_get(jnp.stack(pending)))
    valid = ((status[:, 0] == 1) & (status[:, 1] == 1) & np.isfinite(status).all(axis=1)
             & (status[:, 2] <= SETTINGS['numeric_projection_relative_violation_max']))
    if not valid.all():
        raise RuntimeError('Uncommitted chunk rejected; first invalid offset=' + str(int(np.flatnonzero(~valid)[0]))
                           + ' status=' + repr(status.tolist()))
    return current, status, audit


def serial_steps(ck, count, kind, rho, path_ids, sample, optimizer, protect, start_stage):
    """Reference one-step-at-a-time loop with host readback after every step."""
    current = dict(ck, seeds=dict(ck['seeds']))
    statuses = []
    for _ in range(count):
        dn, dk = jax.random.split(current['seeds']['train_data_seed'])
        mn, mk = jax.random.split(current['seeds']['train_model_seed'])
        batch = sample(dk)
        offset = (int(current['iter']) - int(start_stage)) // BS
        if kind == 'A':
            metrics, model, state = main.train_step(model=current['model'], fwd_fn=R.FWD, optimizer=optimizer,
                opt_state=current['opt_state'], microbs=BS, weight_decay=0., x=batch['examples'],
                y=batch['labels'], key=mk)
            row = [1., 1., 0., 1., 0., 0.]
            finite = bool(np.asarray(R.finite_candidate(model, (state, (metrics['loss'], jnp.asarray([]))))))
        else:
            px, py = R.protect_batch(protect, offset)
            metrics, model, state, raw, grads = R.modified_step(current['model'], current['opt_state'],
                batch['examples'], batch['labels'], mk, px, py, kind, rho, path_ids, optimizer)
            d = metrics['projection']
            finite = bool(np.asarray(R.finite_candidate(model, (state, (metrics['loss'], metrics['protection_loss'])))))
            row = [1., float(np.asarray(d['success'])), float(np.asarray(d['relative_constraint_violation'])),
                   float(np.asarray(d['update_norm_ratio'])), float(np.asarray(d['correction_norm_ratio'])),
                   float(np.asarray(d['projected']))]
        row[0] = float(finite)
        assert row[0] and row[1] and row[2] <= SETTINGS['numeric_projection_relative_violation_max']
        statuses.append(row)
        current = dict(current, model=model, opt_state=state, iter=int(current['iter']) + BS,
                       seeds=dict(current['seeds'], train_data_seed=dn, train_model_seed=mn))
    return current, np.asarray(statuses, np.float32)
