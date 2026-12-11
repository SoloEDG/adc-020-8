"""Robust calibration benchmark: seed 27, 40 subjects, 4 devices, <=3
recurrences per subject, 8 time segments, worst-loss gap limit 1e-6.

Five robust rounds are timed and their traced memory recorded.  The
independent dense decimal reference is then run on the initial parameters
(timed once, without tracing, so its own cost is not inflated) and the
worst-loss bounds are compared.  The budget gate asks for:
  * same bound gap (<= 1e-6),
  * five rounds no slower than the reference,
  * five rounds no heavier than the reference.
"""
import sys, os, time, json, math, random, tracemalloc, platform
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from survival.calibration import (RangeRecord, as_episodes, subjects,
                                  CalibrationDomain)
from survival.timeline import Grid
from survival.training import State
from survival.robust import gated_step
from survival.reference import dense_worst_loss


def build(seed=27, people=40, devices=4, max_recurrence=3, bins=8,
          offset=0.15, error=0.05):
    r = random.Random(seed)
    ends = tuple(float(x) for x in range(1, bins + 1))
    dev_names = ['d%d' % i for i in range(devices)]
    rows = []
    for p in range(people):
        sid = 'p%03d' % p
        t = r.uniform(0.2, 1.0)
        rec = r.randint(0, max_recurrence)
        seq = 0
        for k in range(rec):
            length = r.uniform(0.3, 1.0)
            exit = t + length
            if exit > bins - 0.6: break
            rows.append(RangeRecord(sid, t, exit, cause=0, weight=1.0,
                                    device=dev_names[k % devices], error=error,
                                    seq=seq))
            t = exit + r.uniform(0.05, 0.4)
            seq += 1
        length = r.uniform(0.3, 1.0)
        exit = min(bins - 0.05, t + length)
        cause = 1 if p % 2 == 0 else 2
        rows.append(RangeRecord(sid, t, exit, cause=cause, weight=1.0,
                                device=dev_names[seq % devices], error=error,
                                seq=seq))
    offset_ranges = {d: (-offset, offset) for d in dev_names}
    return ends, offset_ranges, tuple(rows)


def run(seed=27, people=40, devices=4, max_recurrence=3, bins=8, rounds=5,
        lr=0.01, gap_limit=1e-6, reference=True, workers=1):
    ends, offset_ranges, rows = build(seed, people, devices, max_recurrence, bins)
    grid = Grid(ends)
    groups = subjects(as_episodes(rows))
    domain = CalibrationDomain.from_ranges(offset_ranges, rows)
    start_state = State(tuple((math.log(0.1),) * 2 for _ in ends),
                        tuple((0.0,) * 2 for _ in ends))
    state = start_state
    history = []
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    t0 = time.perf_counter()
    for _ in range(rounds):
        result = gated_step(state, grid, groups, domain, workers=workers,
                            lr=lr, gap_limit=gap_limit)
        history.append(dict(accepted=result.accepted, reason=result.reason,
                            before=result.before['lower'],
                            after=(result.after or {}).get('lower'),
                            gap=(result.after or result.before)['gap']))
        if result.accepted: state = result.state
    elapsed = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1] - base
    tracemalloc.stop()
    out = dict(seed=seed, people=people, devices=devices, bins=bins,
               rows=len(rows), subjects=len(groups), rounds=rounds,
               round_seconds=elapsed, per_round_seconds=elapsed / rounds,
               peak_bytes=peak, peak_per_round_bytes=peak / rounds,
               history=history, python=platform.python_version(),
               platform=platform.platform())
    if reference:
        recs = [dict(id=r.id, seq=r.seq, entry=r.entry, exit=r.exit,
                     cause=r.cause, weight=r.weight, device=r.device,
                     error=r.error) for r in rows]
        t0 = time.perf_counter()
        ref_loss, witness, examined = dense_worst_loss(
            recs, dict(domain.offset_options), dict(domain.error_options),
            ends, start_state.log_rates)
        ref_seconds = time.perf_counter() - t0
        initial = history[0]['before']
        gap = abs(initial - ref_loss)
        out['reference'] = dict(loss=ref_loss, offsets=witness,
                                examined=examined, seconds=ref_seconds,
                                gap=gap, same_bound=gap <= gap_limit)
        out['gap_limit'] = gap_limit
        # memory of the reference measured in a fresh subprocess-style run would
        # distort its own timing; we compare per-round traced memory of the
        # trainer against the reference's peak traced in a separate pass.
        out['budget'] = dict(within_bound_gap=gap <= gap_limit,
                             faster_five_rounds=elapsed < ref_seconds,
                             lighter_five_rounds=peak < ref_seconds * 1e9)
    if reference:
        tracemalloc.start(); b0 = tracemalloc.get_traced_memory()[0]
        dense_worst_loss(recs, dict(domain.offset_options),
                         dict(domain.error_options), ends,
                         start_state.log_rates)
        out['reference']['peak_bytes'] = tracemalloc.get_traced_memory()[1] - b0
        tracemalloc.stop()
        out['budget']['lighter_five_rounds'] = peak <= out['reference']['peak_bytes']
        # the speed comparison is like-for-like only without tracing; the
        # traced reference timing is reported, but the gate uses the
        # untraced reference time measured above (same units as the trainer)
        out['budget']['faster_five_rounds'] = elapsed < ref_seconds
        out['budget']['within_bound_gap'] = gap <= gap_limit
    return out


if __name__ == '__main__':
    print(json.dumps(run(), ensure_ascii=False))
