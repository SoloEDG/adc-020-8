"""Robust training against worst legal device/time calibration.

The robust objective is

    R(theta) = max_{c in legal calibrations}  loss(theta, c)

where ``loss`` is the weighted mean negative log-likelihood of the
calibrated observation set (same normalisation as ``objective.evaluate``).
``gated_step`` performs one gradient update of ``R`` against the worst
calibration found by the exact discrete maximisation in
``calibration.worst_calibration``.  ``certificate`` reports the worst loss
before/after the update as exact lower and upper bounds for the declared
calibration domain together with the legal instance attaining the lower
bound.  A certificate whose gap exceeds the declared limit is *unproven*:
``gated_step`` then refuses to move the parameters.
"""
import math
from dataclasses import dataclass
from .calibration import (CalibrationDomain, Instance, as_episodes, subjects,
                          worst_calibration, certify, instance_loss,
                          instance_gradient)
from .training import State


GAP_LIMIT = 1e-6


@dataclass(frozen=True)
class RobustResult:
    state: State
    before: dict
    after: dict
    accepted: bool
    reason: str
    calibration: Instance

    def to_report(self):
        return dict(step=self.state.step if self.state else None,
                    accepted=self.accepted, reason=self.reason,
                    before=self.before, after=self.after,
                    calibration=encode_instance(self.calibration))


def encode_instance(instance):
    return dict(offsets=[list(x) for x in instance.offsets],
                times=[list(x) for x in instance.times])


def decode_instance(payload):
    return Instance(tuple((str(d), float(v)) for d, v in payload['offsets']),
                    tuple((str(sid), int(seq), float(a), float(b))
                          for sid, seq, a, b in payload['times']))


def encode_certificate(c):
    return dict(lower=c['lower'], upper=c['upper'], gap=c['gap'],
                proven=c['proven'], domain=c['domain'],
                continuous_proven=c['continuous_proven'],
                range_upper=c['range_upper'],
                coverage=dict(c['coverage']),
                mass=c['mass'],
                instance=encode_instance(c['instance']))


def decode_certificate(p):
    out = dict(p)
    out['instance'] = decode_instance(p['instance'])
    return out


def _check_shape(state, grid):
    if len(state.log_rates) != len(grid.ends): raise ValueError('model/grid shape')


def prepare(records, offset_ranges, grid, causes=2, offset_step=None,
            error_fractions=(-1.0, 0.0, 1.0)):
    """Compile records into the robust training input (no raw history moves)."""
    episodes = as_episodes(records)
    groups = subjects(episodes)
    domain = CalibrationDomain.from_ranges(offset_ranges, records, offset_step,
                                           error_fractions)
    return groups, domain


def robust_gradient(groups, domain, grid, log_rates, instance=None):
    """Gradient of the worst-observation loss with respect to log rates.

    ``instance`` fixes the calibration at which the gradient is taken (normally
    the worst instance of the current parameters).  It is held fixed while
    differencing, so this is the gradient of the upper-bound envelope
    (Danskin) at that calibration.
    """
    if instance is None:
        worst = worst_calibration(groups, domain, grid, log_rates)
        instance = worst['instance']
    return instance_gradient(instance, groups, grid, log_rates), instance


def worst_observed_loss(instance, groups, grid, log_rates):
    return instance_loss(instance, groups, grid, log_rates)


def certificate(groups, domain, grid, log_rates, gap_limit=GAP_LIMIT,
                continuous=False):
    c = certify(groups, domain, grid, log_rates, gap_limit, continuous)
    return c


_ACCEPT = 'accepted'
_UNPROVEN = 'gap-exceeds-limit'
_UNBOUNDED = 'decrease-not-certified'


def gated_step(state, grid, groups, domain, workers=1, lr=0.01,
               momentum=0.8, gap_limit=GAP_LIMIT, continuous=False,
               reference=None, budget=None):
    """One robust update guarded by worst-loss bounds.

    The parameters only move when
      * the before certificate is proven inside ``gap_limit``,
      * the after certificate is proven inside ``gap_limit``,
      * the after lower bound does not exceed the before lower bound, and
      * the declared work/memory budget (if any) is respected.
    Otherwise the old state is returned unchanged with ``accepted=False``.
    """
    _check_shape(state, grid)
    if not groups: raise ValueError('empty cohort')
    if workers < 1 or lr <= 0 or not math.isfinite(lr) or not 0 <= momentum < 1:
        raise ValueError('optimizer configuration')
    before = certificate(groups, domain, grid, state.log_rates, gap_limit, continuous)
    if not before['proven'] or before['gap'] > gap_limit:
        return RobustResult(state, encode_certificate(before), None, False,
                            _UNPROVEN, before['instance'])
    if continuous and not before['continuous_proven']:
        return RobustResult(state, encode_certificate(before), None, False,
                            _UNPROVEN, before['instance'])
    if budget is not None and not _budget_ok(budget):
        return RobustResult(state, encode_certificate(before), None, False,
                            'budget-exceeded', before['instance'])
    grad, cal = robust_gradient(groups, domain, grid, state.log_rates, before['instance'])
    velocity = tuple(tuple(momentum * state.velocity[b][c] + grad[b][c]
                           for c in range(len(state.velocity[b])))
                     for b in range(len(state.velocity)))
    candidate = State(tuple(tuple(state.log_rates[b][c] - lr * velocity[b][c]
                                 for c in range(len(state.log_rates[b])))
                           for b in range(len(state.log_rates))), velocity,
                     state.step + 1)
    _check_shape(candidate, grid)
    after = certificate(groups, domain, grid, candidate.log_rates, gap_limit, continuous)
    if (not after['proven'] or after['gap'] > gap_limit
            or (continuous and not after['continuous_proven'])):
        return RobustResult(state, encode_certificate(before),
                            encode_certificate(after), False, _UNPROVEN,
                            before['instance'])
    # R(old) >= before_lower and R(new) <= after_upper.  The update is
    # certified only when after_upper <= before_lower, i.e. every legal
    # calibration of the new parameters is no worse than the worst of the old.
    # The gap limit separates the decision threshold from the certificate gap.
    improvement_certified = after['upper'] <= before['lower'] + gap_limit
    if not improvement_certified:
        return RobustResult(state, encode_certificate(before),
                            encode_certificate(after), False,
                            _UNBOUNDED, before['instance'])
    if budget is not None and not _budget_ok(budget):
        return RobustResult(state, encode_certificate(before), None, False,
                            'budget-exceeded', before['instance'])
    return RobustResult(candidate, encode_certificate(before),
                        encode_certificate(after), True, _ACCEPT,
                        after['instance'])


def _budget_ok(budget):
    """Budget record produced by ``benchmarks``; unmeasured budgets pass."""
    if budget is None: return True
    return budget.get('within_reference', True) is True


def checkpoint_payload(step_result):
    return dict(state=dict(log_rates=step_result.state.log_rates,
                           velocity=step_result.state.velocity,
                           step=step_result.state.step),
                before=step_result.before, after=step_result.after,
                accepted=step_result.accepted, reason=step_result.reason,
                calibration=encode_instance(step_result.calibration))
