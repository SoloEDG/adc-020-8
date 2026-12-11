"""Independent dense high-precision reference for robust worst-loss.

The reference shares no algorithm with ``calibration``: for every legal
combination of shared device offsets it enumerates the complete Cartesian
product of measurement-error choices for every episode of every subject
(no dynamic programming, no pruning beyond genuine infeasibility), and
evaluates the weighted mean loss with 50-digit ``decimal`` arithmetic.
Subjects are independent once the shared offsets are fixed, and the
weighted mean's denominator is constant, so the exact worst is the sum of
per-subject maxima.  It is deliberately slow and memory hungry; the
benchmark compares the robust trainer against it.
"""
from decimal import Decimal, getcontext
from bisect import bisect_left
import itertools


getcontext().prec = 60


def _rate(log_rate):
    return Decimal(log_rate).exp()


def log_rates_of(e, log_rates, ends, exit_value):
    idx = bisect_left(ends, float(exit_value))
    if idx >= len(log_rates): idx = len(log_rates) - 1
    return log_rates[idx][e['cause'] - 1]


def _episode_loss(e, start, b, ends, total_rate, log_rates):
    left = Decimal(0); hz = Decimal(0)
    for bnd, tr in zip(ends, total_rate):
        piece = min(b, bnd) - max(start, left)
        if piece > 0: hz += piece * tr
        left = bnd
    return_hz = hz
    w = Decimal(str(e['weight']))
    term = w * hz
    if e['cause']:
        term -= w * Decimal(str(log_rates_of(e, log_rates, ends, b)))
    return term


def _subject_candidates(group, offsets, error_options, ends, total_rate, log_rates):
    """All feasible full time choices for one subject (Cartesian product)."""
    per_episode = []
    for e in group:
        errs = error_options[e['error']]
        a0 = Decimal(str(e['entry'])) + Decimal(str(offsets[e['device']]))
        b0 = Decimal(str(e['exit'])) + Decimal(str(offsets[e['device']]))
        # the same signed error options apply to the entry and the exit,
        # but they are independent measurements: the product is mandatory
        per_episode.append([(Decimal(str(e['entry'])) + Decimal(str(offsets[e['device']])) + Decimal(str(x)),
                             Decimal(str(e['exit'])) + Decimal(str(offsets[e['device']])) + Decimal(str(y)))
                            for x, y in itertools.product(errs, errs)])
    out = []
    for choice in itertools.product(*per_episode):
        prev = None; origin = None; ok = True
        for idx, (a, b) in enumerate(choice):
            if not (0 <= a < b <= ends[-1]): ok = False; break
            if prev is not None and a < prev: ok = False; break
            if idx == 0: origin = a
            prev = b
        if not ok: continue
        total = Decimal(0)
        for idx, (e, (a, b)) in enumerate(zip(group, choice)):
            start = origin if e['seq'] == group[-1]['seq'] else a
            total += _episode_loss(e, start, b, ends, total_rate, log_rates)
        out.append((total, choice))
    return out


def dense_worst_loss(records, offset_options, error_options, ends, log_rates):
    """Exact worst discrete loss by dense decimal enumeration.

    Returns ``(worst_loss, witness_offsets, examined_combinations)``.
    """
    ends = tuple(Decimal(str(x)) for x in ends)
    rates = [[_rate(x) for x in row] for row in log_rates]
    total_rate = [sum(row) for row in rates]
    subjects = {}
    for r in records:
        subjects.setdefault(r['id'], []).append(r)
    ordered = [tuple(sorted(v, key=lambda x: x['seq'])) for v in subjects.values()]
    dev_names = sorted(offset_options)
    worst = None; witness = None; examined = 0
    for combo in itertools.product(*(offset_options[d] for d in dev_names)):
        offsets = dict(zip(dev_names, combo))
        subs = []
        ok = True
        for group in ordered:
            cands = _subject_candidates(group, offsets, error_options, ends,
                                        total_rate, log_rates)
            if not cands:
                ok = False; break
            subs.append(max(cands, key=lambda c: c[0]))
        if not ok: continue
        examined += 1
        mass = sum(Decimal(str(e['weight'])) for g in ordered for e in g)
        value = sum(c[0] for c in subs) / mass
        if worst is None or value > worst:
            worst = value; witness = combo
    return float(worst), witness, examined
