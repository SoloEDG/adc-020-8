"""Calibration domain and legal robust risk intervals.

Terms
-----
* Reported record: one episode with nominal ``entry``/``exit`` times, an
  independent measurement error half-width ``error``, a ``device`` and a
  confirmed within-subject order ``seq``.
* Shared offset: every record measured by device ``d`` is shifted by one
  common bias ``delta[d]`` within the range declared by the business.
* Independent error: the entry and the exit measurement of every record
  are separately perturbed inside ``[-error, error]``.  Choosing the worst
  error for every record independently is *not* allowed when it would break
  the subject order or the shared device bias.
* Legal calibration: one assignment of device offsets and per-measurement
  errors that simultaneously satisfies (i) every offset is inside its
  declared range, (ii) every true entry/exit stays inside the grid and
  entry < exit, (iii) the confirmed same-subject order is preserved
  (``exit[k] <= entry[k+1]``, terminal episode last), and (iv) there is no
  exposure after the terminal exit.

The set of legal calibrations used for certificates is the explicit
Cartesian product of the device offset options and the independent error
options declared on the domain.  Ranges are represented by their option
endpoints, so the enumeration never silently drops a legal discrete
calibration.  Continuous ranges are handled by a separate relaxation
(``range_upper``) and are never claimed as certified unless exhaustive
coverage or a certified bound covers them.
"""
from dataclasses import dataclass
import math
from bisect import bisect_left, bisect_right

INF = float('inf')


@dataclass(frozen=True)
class RangeRecord:
    """One reported episode with legal time ranges (nominal + error)."""
    id: str
    entry: float
    exit: float
    cause: int = 0
    weight: float = 1.0
    device: str = ''
    error: float = 0.0
    seq: int = 0
    revision: int = 0

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id: raise ValueError('identity')
        if type(self.seq) is not int or self.seq < 0: raise ValueError('sequence')
        if type(self.cause) is not int or self.cause < 0: raise ValueError('cause')
        if type(self.revision) is not int or self.revision < 0: raise ValueError('revision')
        if any(type(v) not in (int, float) or not math.isfinite(v)
               for v in (self.entry, self.exit, self.weight, self.error)):
            raise ValueError('finite record required')
        if not 0 <= self.entry < self.exit or self.weight <= 0 or self.error < 0:
            raise ValueError('record bounds')
        if not isinstance(self.device, str) or not self.device: raise ValueError('device')

    @staticmethod
    def parse(raw, causes=None, default_device='default'):
        allowed = {'id','entry','exit','cause','weight','revision','device','error','seq'}
        if set(raw) - allowed: raise ValueError('unsupported record fields')
        values = dict(raw)
        values.setdefault('device', default_device)
        o = RangeRecord(**values)
        if causes is not None and o.cause > causes: raise ValueError('cause out of range')
        return o


@dataclass(frozen=True)
class Episode:
    """A RangeRecord together with its within-subject position."""
    record: RangeRecord
    terminal: bool

    @property
    def id(self): return self.record.id
    @property
    def seq(self): return self.record.seq
    @property
    def entry(self): return self.record.entry
    @property
    def exit(self): return self.record.exit
    @property
    def device(self): return self.record.device
    @property
    def error(self): return self.record.error
    @property
    def cause(self): return self.record.cause
    @property
    def weight(self): return self.record.weight


def as_episodes(records):
    """Order records per subject; the last record is the terminal episode.

    Confirmed order is the explicit ``seq``; a subject may not repeat a
    sequence number.  All earlier episodes are non-terminal recurrences.
    """
    by_subject = {}
    for r in records:
        if r.cause < 0: raise ValueError('cause')
        by_subject.setdefault(r.id, []).append(r)
    episodes = []
    for sid in sorted(by_subject):
        rows = by_subject[sid]
        seqs = [r.seq for r in rows]
        if len(set(seqs)) != len(seqs): raise ValueError('duplicate episode sequence')
        rows = sorted(rows, key=lambda r: r.seq)
        for k, r in enumerate(rows):
            terminal = k == len(rows) - 1
            if not terminal and r.cause != 0:
                raise ValueError('only the terminal episode may carry an event cause')
            episodes.append(Episode(r, terminal))
    return tuple(episodes)


def subjects(episodes):
    """Group ordered episodes by subject, preserving order."""
    groups = {}
    for e in episodes:
        groups.setdefault(e.id, []).append(e)
    return tuple((sid, tuple(groups[sid])) for sid in sorted(groups))


def risk_interval(group, k, origin, instance):
    """Risk interval of episode ``k`` for a given calibration instance.

    A non-terminal recurrence restarts the waiting clock of that episode,
    so it is exposed over its own true entry..exit.  The terminal risk keeps
    the duration interpretation from the subject origin (the first true
    entry), so it is exposed over origin..exit.  ``origin`` is that first
    true entry.
    """
    e = group[k]
    a, b = instance.time_for(e.id, e.seq)
    return (origin if e.terminal else a), b


@dataclass(frozen=True)
class CalibrationDomain:
    """Declared legal discrete calibration options.

    ``offset_options`` maps each device to the tuple of allowed shared
    offsets.  ``error_options`` maps an independent error half-width to the
    tuple of allowed signed error offsets used for both measurements of a
    record.  The legal calibration set is the Cartesian product of all
    device offsets and all per-measurement errors subject to feasibility.
    """
    offset_options: tuple          # ((device, (value, ...)), ...)
    error_options: tuple           # ((halfwidth, (signed offset, ...)), ...)

    def __post_init__(self):
        devices = tuple(d for d, _ in self.offset_options)
        if not devices or len(set(devices)) != len(devices): raise ValueError('device options')
        for d, vals in self.offset_options:
            if not isinstance(d, str) or not d or not vals:
                raise ValueError('offset options')
            for v in vals:
                if type(v) not in (int, float) or not math.isfinite(v): raise ValueError('offset value')
            if any(a > b for a, b in zip(vals, vals[1:])): raise ValueError('offset order')
        widths = tuple(w for w, _ in self.error_options)
        if len(set(widths)) != len(widths): raise ValueError('error option widths')
        for w, vals in self.error_options:
            if w < 0 or not math.isfinite(w): raise ValueError('error width')
            if not isinstance(vals, tuple): raise ValueError('error option tuple')
            for v in vals:
                if type(v) not in (int, float) or not math.isfinite(v) or abs(v) > w + 1e-15:
                    raise ValueError('error value outside range')

    def covers_devices(self, records):
        """Whether every record's device has a declared offset range."""
        declared = {d for d, _ in self.offset_options}
        return all(r.device in declared for r in records)

    @staticmethod
    def from_ranges(offset_ranges, records, offset_step=None, error_fractions=(-1.0, 0.0, 1.0)):
        """Build the declared discrete domain from business ranges.

        A device offset range ``(lo, hi)`` is turned into the option tuple
        ``lo, lo+step, ..., hi`` (``hi`` always included).  Without a step
        the endpoints and zero (when legal) are used.  Measurement error
        half-widths come from the records; each gets the signed multiples
        given by ``error_fractions`` (clipped to the range).
        """
        offsets = []
        for d in sorted(offset_ranges):
            declared = offset_ranges[d]
            if isinstance(declared, (int, float)):
                lo = hi = declared
                vals = (float(lo),)
            elif len(declared) == 2:
                lo, hi = declared
                vals = None
            else:
                vals = tuple(sorted(float(v) for v in declared))
                lo, hi = vals[0], vals[-1]
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi: raise ValueError('offset range')
            if vals is not None:
                pass
            elif offset_step:
                n = 0
                vals = [lo]
                while lo + (n + 1) * offset_step < hi - 1e-15:
                    n += 1; vals.append(lo + n * offset_step)
                if vals[-1] != hi: vals.append(hi)
                vals = tuple(sorted(set(vals)))
            else:
                vals = [lo, hi]
                if lo < 0 < hi: vals.insert(1, 0.0)
                vals = tuple(vals)
            offsets.append((d, vals))
        widths = sorted({r.error for r in records})
        errors = tuple((w, tuple(sorted(set(max(-w, min(w, f * w)) for f in error_fractions))))
                       for w in widths)
        return CalibrationDomain(tuple(offsets), errors)

    def offset_values(self, device):
        for d, vals in self.offset_options:
            if d == device: return vals
        raise ValueError('device without declared offset range: %s' % device)

    def error_values(self, width):
        for w, vals in self.error_options:
            if abs(w - width) <= 1e-15: return vals
        raise ValueError('undeclared error width: %r' % (width,))

    def device_names(self):
        return tuple(d for d, _ in self.offset_options)

    def digest(self):
        import hashlib, json
        payload = json.dumps([[d, list(v)] for d, v in self.offset_options]
                             + [[w, list(v)] for w, v in self.error_options],
                             sort_keys=True, separators=(',', ':')).encode()
        return hashlib.sha256(payload).hexdigest()

    def assignments(self):
        """Yield every tuple of device offsets (device names, values)."""
        devices = tuple(d for d, _ in self.offset_options)
        values = tuple(vals for _, vals in self.offset_options)
        def walk(i, acc):
            if i == len(devices):
                yield tuple(acc); return
            for v in values[i]:
                acc.append((devices[i], v))
                yield from walk(i + 1, acc)
                acc.pop()
        yield from walk(0, [])


@dataclass(frozen=True)
class Instance:
    """A complete countably-valued legal calibration instance."""
    offsets: tuple                 # ((device, value), ...)
    times: tuple                   # ((subject, seq, true_entry, true_exit), ...)

    def offset_for(self, device):
        for d, v in self.offsets:
            if d == device: return v
        raise KeyError(device)

    def time_for(self, sid, seq):
        for row in self.times:
            if row[0] == sid and row[1] == seq: return row[2], row[3]
        raise KeyError((sid, seq))


_PAIR_CACHE = {}


def _grid_ends(grid):
    return tuple(getattr(grid, 'ends', grid))


def validate_instance(instance, groups, domain, grid):
    """Check a calibration instance against all four legal conditions.

    The instance must name exactly the declared devices and exactly the
    calibrated time of every subject episode.  Each condition is reported
    separately: shared/declared offset, measurement error inside its range,
    positive duration inside the grid, confirmed same-subject order, a
    single terminal episode last, and no exposure after the terminal exit.
    """
    ends = _grid_ends(grid)
    if not ends: raise ValueError('empty grid')
    seen_offsets = dict(instance.offsets)
    declared = {d for d, _ in domain.offset_options}
    if set(seen_offsets) != declared: raise ValueError('device offset coverage mismatch')
    checks = dict(offset_shared=True, offset_range=True, measurement_error=True,
                  positive_duration=True, grid_range=True, subject_order=True,
                  terminal_last=True, no_exposure_after_terminal=True,
                  episode_coverage=True)
    for d, v in seen_offsets.items():
        if v not in domain.offset_values(d):
            checks['offset_range'] = False
    if len(set((r[0], r[1]) for r in instance.times)) != len(instance.times):
        raise ValueError('duplicate calibrated time')
    expected = {(sid, e.seq) for sid, group in groups for e in group}
    if {(r[0], r[1]) for r in instance.times} != expected:
        checks['episode_coverage'] = False
        raise ValueError('calibration instance does not cover subjects/episodes exactly')
    for sid, group in groups:
        terminal_seen = False
        prev_exit = -INF
        origin = None
        for k, e in enumerate(group):
            a, b = instance.time_for(sid, e.seq)
            delta = seen_offsets[e.device]
            tol = 1e-12 * max(1.0, abs(delta), abs(e.entry), abs(e.exit), abs(e.error))
            eb_entry = a - e.entry - delta
            eb_exit = b - e.exit - delta
            if abs(eb_entry) > e.error + tol or abs(eb_exit) > e.error + tol:
                checks['measurement_error'] = False
            if not (0 <= a < b <= ends[-1]):
                checks['grid_range'] = False
                checks['positive_duration'] = False
            if k == 0: origin = a
            if a < prev_exit - tol: checks['subject_order'] = False
            if e.terminal:
                if terminal_seen: checks['terminal_last'] = False
                terminal_seen = True
                if b < prev_exit - tol: checks['no_exposure_after_terminal'] = False
            elif terminal_seen:
                checks['terminal_last'] = False
            prev_exit = b
        if not terminal_seen: checks['terminal_last'] = False
    return checks


def instance_loss(instance, groups, grid, log_rates):
    """Weighted mean negative log-likelihood of an instance."""
    ends = _grid_ends(grid)
    rates = [[math.exp(x) for x in row] for row in log_rates]
    if not rates or not rates[0]: raise ValueError('rate shape')
    terms = []; mass = 0.0
    hazard = _Hazard(ends, _totals(log_rates))
    for sid, group in groups:
        origin = instance.time_for(sid, group[0].seq)[0]
        for e in group:
            a, b = instance.time_for(sid, e.seq)
            start = origin if e.terminal else a
            terms.append(_term(e, start, b, ends, hazard.totals, log_rates, hazard))
            mass += e.weight
    if mass <= 0: raise ValueError('empty mass')
    return math.fsum(terms) / mass


def _duration(entry, exit, ends):
    left = 0.0; out = []
    for right in ends:
        out.append(max(0.0, min(exit, right) - max(entry, left)))
        left = right
    return tuple(out)


def candidate_pairs(episode, offsets, domain, grid):
    """All legal (entry, exit) measurements for one episode given offsets.

    The absolute time is shifted by the shared device offset; relative
    positions and positivity/order later in the subject only depend on time
    differences.  The key is therefore derived from the nominal record and
    the device offset only, and shared across every device pass through this
    function.  The returned pairs are true calibrated times.
    """
    ends = _grid_ends(grid)
    delta = dict(offsets)[episode.device]
    errs = domain.error_values(episode.error)
    key = (episode.entry, episode.exit, episode.error, delta, ends[-1],
           errs)
    cached = _PAIR_CACHE.get(key)
    if cached is not None:
        return cached
    out = []
    for ee in errs:
        a = episode.entry + delta + ee
        for ex in errs:
            b = episode.exit + delta + ex
            if 0 <= a < b <= ends[-1]:
                out.append((a, b))
    out = tuple(sorted(out))
    if len(_PAIR_CACHE) > 512: _PAIR_CACHE.clear()
    _PAIR_CACHE[key] = out
    return out


def subject_worst(group, offsets, domain, grid, log_rates):
    """Exact maximum loss of one subject over all declared error choices.

    Dynamic program over the confirmed episode order.  The state is the true
    last exit (the next episode may not start earlier) and the subject origin
    (the first true entry, from which the terminal risk is measured).
    States with the same (last exit, origin) keep only the larger accumulated
    loss; no other state can be better, so pruning preserves the maximum.
    Returns ``(weighted_loss, times, mass, origin)`` or ``None`` when no legal
    choice exists.
    """
    ends = _grid_ends(grid)
    totals = _totals(log_rates)
    hazard = _hazard(ends, totals)
    first = group[0]
    states = {}
    for a, b in candidate_pairs(first, offsets, domain, grid):
        term = _term(first, a, b, ends, totals, log_rates, hazard)
        key = (b, a)
        if key not in states or term > states[key][0]:
            states[key] = (term, ((first.seq, a, b),), first.weight)
    for k in range(1, len(group)):
        e = group[k]
        nxt = {}
        cand = candidate_pairs(e, offsets, domain, grid)
        for (last_exit, origin), (acc, times, mass_prev) in states.items():
            for a, b in cand:
                if a < last_exit - 1e-12: continue
                start = origin if e.terminal else a
                term = _term(e, start, b, ends, totals, log_rates, hazard)
                key = (b, origin)
                if key not in nxt or acc + term > nxt[key][0]:
                    nxt[key] = (acc + term, times + ((e.seq, a, b),),
                                mass_prev + e.weight)
        if not nxt: return None
        states = nxt
    best = None
    for (last_exit, origin), (acc, times, mass) in states.items():
        if (best is None or acc > best[0] + 1e-15
                or (abs(acc - best[0]) <= 1e-15 and times > best[1])):
            best = (acc, times, mass, origin)
    return best


def _totals(log_rates):
    return tuple(math.fsum(math.exp(x) for x in row) for row in log_rates)



def instance_gradient(instance, groups, grid, log_rates):
    """Exact gradient of the instance loss with respect to log rates.

    d loss / d lograte[b][c] =
        (1/mass) * sum_i w_i * (exposure_i[b] * rate[b][c]
                                - [cause_i == c and event bin == b])
    with the same exposure semantics as ``instance_loss`` (a non-terminal
    recurrence uses its own interval, the terminal risk uses the subject
    origin).
    """
    ends = _grid_ends(grid)
    j = len(log_rates); k = len(log_rates[0])
    rates = [[math.exp(x) for x in row] for row in log_rates]
    parts = [[0.0] * k for _ in range(j)]
    mass = 0.0
    for sid, group in groups:
        origin = instance.time_for(sid, group[0].seq)[0]
        for e in group:
            a, b = instance.time_for(sid, e.seq)
            start = origin if e.terminal else a
            exposure = _duration(start, b, ends)
            target = e.cause - 1
            event_bin = bisect_left(ends, b) if e.cause else -1
            if len(exposure) != j: raise ValueError('grid mismatch')
            for jj in range(j):
                d = e.weight * exposure[jj]
                for c in range(k):
                    parts[jj][c] += d * rates[jj][c]
            if e.cause:
                parts[event_bin][target] -= e.weight
            mass += e.weight
    if mass <= 0: raise ValueError('empty mass')
    return tuple(tuple(x / mass for x in row) for row in parts)


def _hazard(ends, totals):
    return _Hazard(ends, totals)


class _Hazard:
    """H(x) = integral of the total intensity from 0 to x on the grid.

    The hazard over [start, b] is H(b) - H(start); the per-segment walk of
    ``_duration`` is folded into a prefix sum and interpolated inside the
    containing segment.
    """
    __slots__ = ('ends', 'totals', 'cum', 'cache', 'bins')

    def __init__(self, ends, totals):
        if len(ends) != len(totals): raise ValueError('grid mismatch')
        self.ends = ends
        self.totals = totals
        cum = [0.0]; left = 0.0
        for right, t in zip(ends, totals):
            cum.append(cum[-1] + t * (right - left))
            left = right
        self.cum = cum
        self.cache = {}
        self.bins = ends

    def __call__(self, x):
        got = self.cache.get(x)
        if got is not None: return got
        idx = bisect_right(self.bins, x)
        if idx == 0:
            value = self.totals[0] * x
        elif idx >= len(self.totals):
            value = self.cum[-1]
        else:
            value = self.cum[idx] + self.totals[idx] * (x - self.bins[idx - 1])
        self.cache[x] = value
        return value

    def bin(self, x):
        return bisect_left(self.bins, x)


def _term(episode, start, b, ends, totals, log_rates, hazard=None):
    if hazard is None: hazard = _Hazard(ends, totals)
    value = hazard(b) - hazard(start)
    penalty = log_rates[hazard.bin(b)][episode.cause - 1] if episode.cause else 0.0
    return episode.weight * (value - penalty)


def all_feasible_instances_for_subject(group, offsets, domain, grid, log_rates):
    """Exhaustively enumerate every legal complete time choice and its loss.

    This reference enumerator does not prune anything beyond genuinely
    infeasible measurements; it is the coverage oracle for the DP in
    ``subject_worst``.  Returns a tuple of ``(weighted_loss, times, mass)``
    sorted by weighted loss (largest first).
    """
    ends = _grid_ends(grid)
    totals = _totals(log_rates)
    hazard = _hazard(ends, totals)
    partial = []
    first = group[0]
    for a, b in candidate_pairs(first, offsets, domain, grid):
        term = _term(first, a, b, ends, totals, log_rates, hazard)
        partial.append((b, a, term, ((first.seq, a, b),), first.weight))
    for k in range(1, len(group)):
        e = group[k]
        nxt = []
        for last_exit, origin, acc, times, mass_prev in partial:
            for a, b in candidate_pairs(e, offsets, domain, grid):
                if a < last_exit - 1e-12: continue
                start = origin if e.terminal else a
                term = _term(e, start, b, ends, totals, log_rates, hazard)
                nxt.append((b, origin, acc + term, times + ((e.seq, a, b),), mass_prev + e.weight))
        partial = nxt
        if not partial: return ()
    total_mass = math.fsum(e.weight for e in group)
    rows = [(acc, times, total_mass) for _, _, acc, times, _ in partial]
    rows.sort(key=lambda r: r[0], reverse=True)
    return tuple(rows)


def exhaustive_worst(groups, domain, grid, log_rates):
    """Global worst legal calibration using exhaustive per-subject checks.

    This is the independent reference used to validate ``subject_worst``;
    it shares no pruning logic with the DP.  Returns a dict like
    ``worst_calibration``.
    """
    assignments = tuple(domain.assignments())
    if not assignments: raise ValueError('empty calibration domain')
    best = None; feasible = 0; infeasible = []
    for offsets in assignments:
        total = 0.0; mass = 0.0; rows = []
        ok = True
        for sid, group in groups:
            cand = all_feasible_instances_for_subject(group, offsets, domain, grid, log_rates)
            if not cand:
                ok = False; break
            loss, times, m = cand[0]
            total += loss; mass += m
            rows.extend((sid, seq, a, b) for seq, a, b in times)
        if not ok:
            infeasible.append(offsets); continue
        feasible += 1
        inst = Instance(offsets, tuple(rows))
        value = total / mass
        if best is None or value > best['loss'] + 1e-15:
            best = dict(loss=value, instance=inst, mass=mass, offsets=offsets)
    if best is None: raise ValueError('no legal calibration in declared domain')
    best['assignments_examined'] = len(assignments)
    best['assignments_feasible'] = feasible
    best['assignments_infeasible'] = tuple(infeasible)
    return best


def worst_calibration(groups, domain, grid, log_rates):
    """Global worst legal discrete calibration.

    Returns a dict with the worst weighted-mean loss (lower bound), the
    Instance attaining it, per-subject mass, the number of legal offset
    assignments examined, and the offset assignments that were infeasible.
    """
    assignments = tuple(domain.assignments())
    if not assignments: raise ValueError('empty calibration domain')
    best = None; feasible_count = 0; infeasible = []
    best_offsets = None
    for offsets in assignments:
        total_weighted = 0.0; total_mass = 0.0; rows = []
        feasible = True
        for sid, group in groups:
            got = subject_worst(group, offsets, domain, grid, log_rates)
            if got is None:
                feasible = False; break
            weighted, times, mass, origin = got
            total_weighted += weighted; total_mass += mass
            rows.extend((sid, seq, a, b) for seq, a, b in times)
        if not feasible:
            infeasible.append(offsets); continue
        feasible_count += 1
        loss = total_weighted / total_mass
        inst = Instance(offsets, tuple(rows))
        if (best is None or loss > best['loss'] + 1e-15
                or (abs(loss - best['loss']) <= 1e-15 and offsets > best_offsets)):
            best = dict(loss=loss, instance=inst, mass=total_mass, offsets=offsets)
            best_offsets = offsets
    if best is None:
        raise ValueError('no legal calibration in declared domain')
    best['assignments_examined'] = len(assignments)
    best['assignments_feasible'] = feasible_count
    best['assignments_infeasible'] = tuple(infeasible)
    return best


def range_upper(groups, domain, grid, log_rates):
    """Relaxed upper bound over the full continuous business ranges.

    Every legal calibration (continuous or discrete) is dominated by this
    bound: per episode the hazard is bounded by its maximal possible span
    times the largest total intensity, and the event penalty by the
    smallest possible log intensity of the event's cause.  Subject order,
    shared feasibility and per-bin alignment are deliberately ignored, so
    the bound can be loose and is always >= the exact discrete worst.
    """
    ends = _grid_ends(grid)
    rates = [[math.exp(x) for x in row] for row in log_rates]
    if not rates or not rates[0]: raise ValueError('rate shape')
    k = len(rates[0]); j = len(rates)
    max_rate = max(math.fsum(r) for r in rates)
    # smallest log intensity per cause: maximises the -log(rate) reward
    min_log = [min(log_rates[b][c] for b in range(j)) for c in range(k)]
    total = 0.0; mass = 0.0
    for sid, group in groups:
        origin_lo = None
        for idx, e in enumerate(group):
            delta_vals = domain.offset_values(e.device)
            d_lo, d_hi = min(delta_vals), max(delta_vals)
            err_vals = domain.error_values(e.error)
            e_lo, e_hi = min(err_vals), max(err_vals)
            a_lo = e.entry + d_lo + e_lo
            b_hi = e.exit + d_hi + e_hi
            if idx == 0: origin_lo = a_lo
            if b_hi > ends[-1]: b_hi = ends[-1]
            if a_lo < 0.0: a_lo = 0.0
            start_lo = origin_lo if e.terminal else a_lo
            length = max(0.0, b_hi - start_lo)
            hazard = e.weight * length * max_rate
            penalty = 0.0
            if e.cause:
                penalty = -e.weight * min_log[e.cause - 1]
            total += hazard + penalty
            mass += e.weight
    if mass <= 0: raise ValueError('empty mass')
    return total / mass


def certify(groups, domain, grid, log_rates, gap_limit=1e-6, continuous=False):
    """Produce a robust certificate.

    The exhaustive discrete worst is exact for the declared option domain
    (lower == upper, gap 0).  When ``continuous`` is requested the relaxed
    continuous range bound is reported; if its gap exceeds ``gap_limit``
    the certificate is not proven for the continuous claim
    (``continuous_proven=False``) and ``upper`` stays the discrete bound.
    Returns dict(lower, upper, gap, proven, instance, coverage,
    range_upper, continuous_proven, continuous_gap, ...).
    """
    if not groups: raise ValueError('empty cohort')
    worst = worst_calibration(groups, domain, grid, log_rates)
    lower = worst['loss']
    upper = lower
    coverage = dict(domain='declared-discrete', exhaustive=True,
                    assignments=worst['assignments_examined'],
                    feasible_assignments=worst['assignments_feasible'])
    out = dict(lower=lower, upper=upper, gap=0.0, proven=True,
               instance=worst['instance'], mass=worst['mass'],
               coverage=coverage, domain='declared-discrete')
    ub = range_upper(groups, domain, grid, log_rates)
    out['range_upper'] = ub
    out['continuous_gap'] = ub - lower
    if ub < lower - 1e-12:
        raise RuntimeError('continuous relaxation is not an upper bound')
    if continuous:
        out['continuous_proven'] = (ub - lower) <= gap_limit
        if out['continuous_proven']:
            out['upper'] = ub   # the continuum bound is the certified one
            out['gap'] = ub - lower
        else:
            # the continuum claim fails: keep the discrete bound separately
            out['gap'] = ub - lower
    else:
        out['continuous_proven'] = False
    return out
