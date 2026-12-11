"""CLI for robust calibration training over an NDJSON cohort."""
import argparse, json, math
from .calibration import RangeRecord, as_episodes, subjects, CalibrationDomain
from .timeline import Grid
from .training import State
from .robust import gated_step, encode_instance


def load_records(path, causes):
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: raise ValueError('empty record')
            raw = json.loads(line, parse_constant=lambda s: (_ for _ in ()).throw(ValueError('nonfinite JSON')))
            if not isinstance(raw, dict): raise ValueError('record object required')
            rows.append(RangeRecord.parse(raw, causes))
    if not rows: raise ValueError('empty cohort')
    return tuple(rows)


def load_ranges(path):
    """Business-declared offset ranges per device: {\"device\": [lo, hi]}."""
    with open(path, encoding='utf-8') as f:
        raw = json.load(f)
    if not isinstance(raw, dict) or not raw: raise ValueError('range map required')
    out = {}
    for d, v in raw.items():
        if not isinstance(d, str) or not d: raise ValueError('device name')
        if isinstance(v, (int, float)):
            out[d] = float(v)
        elif isinstance(v, list) and len(v) == 2:
            lo, hi = v
            if not (isinstance(lo, (int, float)) and isinstance(hi, (int, float))):
                raise ValueError('numeric range')
            out[d] = (float(lo), float(hi))
        else:
            raise ValueError('range must be a scalar option or a [lo, hi] pair')
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog='survival.robust_cli')
    p.add_argument('input')
    p.add_argument('--ranges', required=True, help='device offset ranges JSON')
    p.add_argument('--ends', default='1,2,3,4,5,6,7,8')
    p.add_argument('--causes', type=int, default=2)
    p.add_argument('--steps', type=int, default=1)
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--gap-limit', type=float, default=1e-6)
    p.add_argument('--continuous', action='store_true',
                   help='certify the full continuous ranges, not just declared options')
    p.add_argument('--offset-step', type=float, default=None)
    p.add_argument('--workers', type=int, default=1)
    a = p.parse_args(argv)
    rows = load_records(a.input, a.causes)
    ranges = load_ranges(a.ranges)
    declared = set(r.device for r in rows)
    if declared - set(ranges):
        raise SystemExit('missing offset range for devices: %s'
                         % ', '.join(sorted(declared - set(ranges))))
    grid = Grid(tuple(float(x) for x in a.ends.split(',')))
    groups = subjects(as_episodes(rows))
    domain = CalibrationDomain.from_ranges(ranges, rows, a.offset_step)
    state = State(tuple((math.log(0.1),) * a.causes for _ in grid.ends),
                  tuple((0.0,) * a.causes for _ in grid.ends))
    history = []
    for _ in range(a.steps):
        result = gated_step(state, grid, groups, domain, workers=a.workers,
                            lr=a.lr, gap_limit=a.gap_limit,
                            continuous=a.continuous)
        history.append(dict(accepted=result.accepted, reason=result.reason,
                            before=result.before, after=result.after,
                            calibration=encode_instance(result.calibration)))
        if result.accepted: state = result.state
    print(json.dumps(dict(history=history, state=dict(
        log_rates=state.log_rates, velocity=state.velocity, step=state.step)),
        allow_nan=False))


if __name__ == '__main__':
    main()
