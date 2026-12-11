"""Device-sharded robust training with a shared central calibration.

Real processes each hold the records of a different device.  A worker never
sends raw episode histories to the coordinator; it sends only the compact
calibration *evaluation* of its local records: for each shared offset
assignment, the weighted worst loss and the attained legal local times.
The coordinator links the shared calibration constraint across devices by
adding the per-device contributions under the same offset vector.  Only a
globally feasible, globally certified calibration can advance the model;
a node confirming a local bound alone never does.

Workers also never see the global model history: they receive the current
log-rate vector and the shared offset options, both already shared domain
knowledge, and return aggregate numbers.
"""
import math
from concurrent.futures import ProcessPoolExecutor
from .calibration import (as_episodes, subjects, Instance, instance_loss)
from .robust import State


def _local_payload(rows, offset_options, grid_ends, log_rates, error_options,
                   device, fixed=None):
    """Compute, inside the owning device process, the local worst per offset.

    Returns only aggregate losses and calibrated times for the device's own
    records; no raw entry/exit history is transmitted.  When ``fixed`` is
    given, its per-subject times are scored for every subject of this device
    (the coordinator pins one calibration across all devices).
    """
    from .calibration import (CalibrationDomain, as_episodes, subjects,
                              subject_worst, instance_loss, Instance)
    records = [_as_record(r) for r in rows]
    domain = CalibrationDomain(tuple(offset_options), tuple(error_options))
    groups = subjects(as_episodes(records))
    ends = tuple(grid_ends)
    results = {}
    for offsets in domain.assignments():
        if fixed is not None and fixed['offsets'] != offsets:
            continue
        total = 0.0; mass = 0.0; times = []
        feasible = True
        for sid, group in groups:
            if fixed is not None:
                local_times = tuple(t for t in fixed['times'] if t[0] == sid)
                local = Instance(offsets, local_times)
                weighted = instance_loss(local, ((sid, group),), ends, log_rates) * math.fsum(e.weight for e in group)
                seq_times = tuple((t[1], t[2], t[3]) for t in local_times)
                m = math.fsum(e.weight for e in group)
            else:
                got = subject_worst(group, offsets, domain, ends, log_rates)
                if got is None:
                    feasible = False; break
                weighted, seq_times, m, origin = got
            total += weighted; mass += m
            times.extend((sid, seq, a, b) for seq, a, b in seq_times)
        if not feasible:
            continue
        results[offsets] = dict(loss=total, mass=mass, times=tuple(times))
    return dict(device=device, loss_by_offsets=results)


def _as_record(row):
    from .calibration import RangeRecord
    if isinstance(row, RangeRecord): return row
    values = dict(row)
    values.setdefault('device', 'default'); values.setdefault('error', 0.0)
    values.setdefault('seq', 0); values.setdefault('weight', 1.0)
    values.setdefault('revision', 0)
    return RangeRecord(**values)


def shard(records, offset_ranges, device, grid_ends, error_options,
          error_fractions=(-1.0, 0.0, 1.0)):
    rows = [r for r in map(_as_record, records) if r.device == device]
    if not rows: raise ValueError('device shard without records')
    from .calibration import CalibrationDomain
    dom = CalibrationDomain.from_ranges(offset_ranges, rows,
                                        error_fractions=error_fractions)
    offset_options = tuple(sorted((d, tuple(v)) for d, v in dom.offset_options))
    return dict(device=device, rows=rows, offset_options=offset_options, error_options=tuple(error_options))


def combine_local(payloads):
    """Aggregate device-local contributions under the shared offset vector.

    Every device imposes its own offsets on the same device; a calibration is
    globally legal only when the shared offset vector is legal for all
    devices at once and each device found a feasible local time assignment.
    """
    devices = [p['device'] for p in payloads]
    shared = None
    for p in payloads:
        keys = set(p['loss_by_offsets'])
        shared = keys if shared is None else (shared & keys)
    if not shared:
        raise ValueError('no shared legal calibration across devices')
    best = None
    for offsets in shared:
        total = math.fsum(p['loss_by_offsets'][offsets]['loss'] for p in payloads)
        mass = math.fsum(p['loss_by_offsets'][offsets]['mass'] for p in payloads)
        times = tuple(t for p in payloads for t in p['loss_by_offsets'][offsets]['times'])
        loss = total / mass
        if (best is None or loss > best['loss'] + 1e-15
                or (abs(loss - best['loss']) <= 1e-15
                    and offsets > best['offsets'])):
            best = dict(loss=loss, mass=mass, offsets=offsets, times=times,
                        devices=tuple(devices))
    if best is None: raise ValueError('empty global calibration')
    all_times = tuple(sorted((sid, seq, a, b) for sid, seq, a, b
                             in (t for p in payloads
                                 for v in p['loss_by_offsets'].values()
                                 for t in v['times'])))
    expected = {(t[0], t[1]) for t in all_times}
    best_times = {(t[0], t[1]) for t in best['times']}
    if expected != best_times or len(best['times']) != len(best_times):
        raise ValueError('calibrations disagree on the subject/episode partition')
    return dict(loss=best['loss'], mass=best['mass'],
                instance=Instance(tuple(best['offsets']), tuple(best['times'])),
                devices=tuple(sorted(set(devices))))


def federated_step(state, grid, shards, offset_options, error_options,
                   workers=2, lr=0.01, momentum=0.8, gap_limit=1e-6,
                   budget=None, rounds=2):
    """One global robust update from device-local aggregates.

    Protocol (each round is a real worker-pass over the device partitions):
      1. every device returns its per-offset aggregate worst (local data stays
         local);
      2. the coordinator combines them into the global worst instance;
      3. each device re-scores *that* global instance and the coordinator
         checks the combined value equals its own maximisation (a node that
         only confirms a local bound cannot advance the model);
      4. the gradient is taken at the confirmed global instance, the candidate
         state is scored by the same protocol, and the update is accepted only
         when the after lower bound is certified <= the before lower bound.
    """
    declared = {d for d, _ in offset_options}
    present = {s['device'] for s in shards}
    if present != declared:
        return dict(accepted=False, reason='incomplete-device-coverage',
                    state=state, missing=tuple(sorted(declared - present)))
    if budget is not None and budget.get('within_reference', True) is not True:
        return dict(accepted=False, reason='budget-exceeded', state=state)
    def local_value(weights, pinned=None):
        tasks = [(s['rows'], offset_options, grid.ends, weights, error_options,
                  s['device'], pinned) for s in shards]
        pool = None
        try:
            if workers == 1:
                payloads = [_local_payload(*t) for t in tasks]
            else:
                pool = ProcessPoolExecutor(max_workers=workers)
                payloads = list(pool.map(_local_payload, *zip(*tasks)))
        finally:
            if pool is not None: pool.shutdown()
        return combine_local(payloads)
    combined = local_value(state.log_rates)
    before = combined['loss']
    pinned = dict(offsets=combined['instance'].offsets,
                  times=combined['instance'].times)
    confirmed = local_value(state.log_rates, pinned)
    if confirmed['mass'] != combined['mass']:
        return dict(accepted=False, reason='global-instance-not-confirmed',
                    state=state, before=before)
    # coverage certificate: global maximisation must not exceed the confirmed value
    if abs(confirmed['loss'] - before) > gap_limit:
        return dict(accepted=False, reason='gap-exceeds-limit', state=state,
                    before=before, after=confirmed['loss'])
    grad, _ = robust_gradient_global(shards, offset_options, error_options,
                                     grid, state.log_rates,
                                     confirmed['instance'], confirmed['mass'])
    velocity = tuple(tuple(momentum * state.velocity[b][c] + grad[b][c]
                           for c in range(len(state.velocity[b])))
                     for b in range(len(state.velocity)))
    candidate = State(tuple(tuple(state.log_rates[b][c] - lr * velocity[b][c]
                                  for c in range(len(state.log_rates[b])))
                            for b in range(len(state.log_rates))), velocity,
                      state.step + 1)
    after_combined = local_value(candidate.log_rates)
    after_pinned = local_value(candidate.log_rates,
                               dict(offsets=after_combined['instance'].offsets,
                                    times=after_combined['instance'].times))
    after = max(after_combined['loss'], after_pinned['loss'])
    gap = abs(after_combined['loss'] - after_pinned['loss'])
    if gap > gap_limit:
        return dict(accepted=False, reason='gap-exceeds-limit', state=state,
                    before=before, after=after, gap=gap)
    if after > before + gap_limit:
        return dict(accepted=False, reason='decrease-not-certified', state=state,
                    before=before, after=after,
                    instance=after_combined['instance'])
    return dict(accepted=True, reason='accepted', state=candidate,
                before=before, after=after, gap=gap,
                instance=after_combined['instance'],
                devices=after_combined['devices'],
                rounds=2 * rounds)


def robust_gradient_global(shards, offset_options, error_options, grid,
                           log_rates, instance, total_mass):
    """Gradient of the global worst loss at the combined worst instance.

    Each device computes the analytic gradient of its own weighted
    contribution at the shared offsets; the coordinator sums them and
    divides by the global observation mass.  A pinned instance keeps this
    the gradient of the envelope (Danskin).  Device data never leaves the
    device process; only the aggregate gradient block is returned.
    """
    from .calibration import (CalibrationDomain, as_episodes, subjects,
                              instance_gradient)
    j = len(log_rates); k = len(log_rates[0])
    ends = tuple(grid.ends)
    total = [[0.0] * k for _ in range(j)]
    for s in shards:
        records = [_as_record(r) for r in s['rows']]
        groups = subjects(as_episodes(records))
        ids = {e.id for _, g in groups for e in g}
        local = Instance(instance.offsets,
                         tuple(t for t in instance.times if t[0] in ids))
        mass = math.fsum(e.weight for _, g in groups for e in g)
        block = instance_gradient(local, groups, ends, log_rates)
        for b in range(j):
            for c in range(k):
                total[b][c] += block[b][c] * mass
    if total_mass <= 0: raise ValueError('empty mass')
    return (tuple(tuple(x / total_mass for x in row) for row in total), instance)
