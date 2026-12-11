import math, unittest, itertools
from survival.calibration import (RangeRecord, as_episodes, subjects,
    CalibrationDomain, Instance, validate_instance, instance_loss,
    worst_calibration, exhaustive_worst, certify, range_upper, subject_worst,
    all_feasible_instances_for_subject, risk_interval)
from survival.timeline import Grid
from survival.observations import Observation
from survival.objective import evaluate
from survival.robust import prepare, gated_step, robust_gradient, encode_instance, decode_instance
from survival.training import State, train_step
from survival.reference import dense_worst_loss

G = Grid((1., 3., 8.))
LR = ((math.log(.2), math.log(.3)),) * 3

def recs():
    return [
        RangeRecord("s1", 0.55, 1.0, cause=0, device="d1", error=0.1, seq=0),
        RangeRecord("s1", 1.5, 2.0, cause=0, device="d1", error=0.1, seq=1),
        RangeRecord("s1", 2.6, 3.0, cause=1, device="d1", error=0.1, seq=2),
        RangeRecord("s2", 1.0, 5.0, cause=0, weight=2.0, device="d2", error=0.05, seq=0),
    ]

OFF = {"d1": (-0.2, 0.2), "d2": (-0.1, 0.1)}

def ref_dicts(rows):
    return [dict(id=r.id, seq=r.seq, entry=r.entry, exit=r.exit, cause=r.cause,
                 weight=r.weight, device=r.device, error=r.error) for r in rows]


class Calibration(unittest.TestCase):
    def setUp(self):
        self.rows = recs()
        self.groups, self.dom = prepare(self.rows, OFF, G)

    def test_dp_matches_exhaustive(self):
        a = worst_calibration(self.groups, self.dom, G, LR)
        b = exhaustive_worst(self.groups, self.dom, G, LR)
        self.assertLessEqual(abs(a["loss"] - b["loss"]), 1e-14)

    def test_dp_matches_decimal_reference(self):
        a = worst_calibration(self.groups, self.dom, G, LR)
        ref, _, _ = dense_worst_loss(ref_dicts(self.rows),
            dict(self.dom.offset_options), dict(self.dom.error_options),
            G.ends, LR)
        self.assertLessEqual(abs(a["loss"] - ref), 1e-13)

    def test_instance_is_feasible_and_attains_lower(self):
        c = certify(self.groups, self.dom, G, LR)
        checks = validate_instance(c["instance"], self.groups, self.dom, G)
        self.assertTrue(all(checks.values()), checks)
        self.assertLessEqual(abs(instance_loss(c["instance"], self.groups, G, LR)
                                 - c["lower"]), 1e-14)
        self.assertLessEqual(c["lower"], c["upper"] + 1e-14)
        self.assertEqual(c["gap"], 0.0)

    def test_interval_certificate_gap_limit(self):
        c = certify(self.groups, self.dom, G, LR, gap_limit=1e-6, continuous=True)
        self.assertTrue(c["proven"])
        self.assertGreaterEqual(c["range_upper"], c["lower"] - 1e-12)
        self.assertFalse(c["continuous_proven"])  # honest: continuum gap exceeds limit
        d = certify(self.groups, self.dom, G, LR, gap_limit=1.0, continuous=True)
        self.assertTrue(d["continuous_proven"])
        self.assertEqual(d["gap"], d["range_upper"] - d["lower"])

    def _instance(self, offsets, times):
        return Instance(offsets, tuple((r.id, r.seq, a, b)
                                       for r, (a, b) in zip(self.rows, times)))

    def test_shared_offset_constraint(self):
        # one offset per device, applied to every record of that device
        legal = self._instance((("d1", -0.2), ("d2", 0.1)),
                               ((.45, .9), (1.4, 1.9), (2.5, 2.9), (1.05, 5.05)))
        self.assertTrue(all(validate_instance(legal, self.groups, self.dom, G).values()))
        # s2 shifted as if its device offset were 0.2 while d2 is declared 0.1
        # s2 shifted by 0.25 although its declared device offset is only 0.1
        bad = self._instance((("d1", -0.2), ("d2", 0.1)),
                             ((.45, .9), (1.4, 1.9), (2.5, 2.9), (1.25, 5.25)))
        self.assertFalse(validate_instance(bad, self.groups, self.dom, G)["measurement_error"])

    def test_subject_order_violation_detected(self):
        # true episode 1 entry precedes true episode 0 exit
        inst = self._instance((("d1", -0.2), ("d2", -0.1)),
                              ((.35, 1.3), (1.2, 1.9), (2.3, 2.9), (.85, 4.85)))
        checks = validate_instance(inst, self.groups, self.dom, G)
        self.assertFalse(checks["subject_order"])
        # as_episodes refuses an event cause on a non-terminal recurrence
        self.assertRaises(ValueError, as_episodes,
                          [RangeRecord("q", 1, 2, cause=1, device="d", seq=0),
                           RangeRecord("q", 3, 4, cause=0, device="d", seq=1)])

    def test_risk_interval_semantics(self):
        rows = [RangeRecord("q", 1, 2, cause=0, device="d", seq=0),
                RangeRecord("q", 3, 4, cause=0, device="d", seq=1),
                RangeRecord("q", 5, 6, cause=1, device="d", seq=2)]
        groups = subjects(as_episodes(rows))
        inst = Instance((("d", 0.),), (("q", 0, 1., 2.), ("q", 1, 3., 4.), ("q", 2, 5., 6.)))
        group = groups[0][1]
        self.assertEqual(risk_interval(group, 0, 1., inst), (1., 2.))
        self.assertEqual(risk_interval(group, 1, 1., inst), (3., 4.))
        self.assertEqual(risk_interval(group, 2, 1., inst), (1., 6.))  # terminal from origin

    def test_nonterminal_restart_and_terminal_from_origin(self):
        rows = [RangeRecord("q", 0.5, 1.0, cause=0, device="d", seq=0),
                RangeRecord("q", 2.0, 3.0, cause=0, device="d", seq=1),
                RangeRecord("q", 4.0, 5.0, cause=1, device="d", seq=2)]
        groups = subjects(as_episodes(rows))
        g = Grid((3., 6.))
        lr = ((math.log(.1),), (math.log(.1),))
        inst = Instance((("d", 0.0),), tuple((r.id, r.seq, r.entry, r.exit) for r in rows))
        # recurrence 1 uses its own interval (2,3] = 1.0 unit of exposure;
        # the terminal uses the origin (0.5,5.0] = 2.5 units in bin 1 + 2.0 in bin 2
        a = instance_loss(inst, groups, g, lr)
        longer = Instance((("d", 0.0),),
                          (("q", 0, 0.5, 1.0), ("q", 1, 2.0, 6.0), ("q", 2, 4.0, 5.0)))
        b = instance_loss(longer, groups, g, lr)
        self.assertGreater(b, a)   # a longer recurrence exposes more hazard

    def test_zero_width_degenerates_to_exact(self):
        rows = [RangeRecord("x", .5, 2, 1, device="d", error=0.0, seq=0),
                RangeRecord("y", 1, 5, 0, weight=2.0, device="d", error=0.0, seq=0),
                RangeRecord("z", 0, 3, 2, device="d", error=0.0, seq=0)]
        groups, dom = prepare(rows, {"d": (0.0,)}, G)
        c = worst_calibration(groups, dom, G, LR)
        inst = Instance((("d", 0.0),),
                        tuple((r.id, 0, r.entry, r.exit) for r in rows))
        exact = instance_loss(inst, groups, G, LR)
        self.assertLessEqual(abs(c["loss"] - exact), 1e-13)
        # the interval trainer's worst loss equals the exact observed loss
        obs = (Observation('x', .5, 2, 1), Observation('y', 1, 5, 0, 2),
               Observation('z', 0, 3, 2))
        st = State(LR, tuple((0.,) * 2 for _ in range(3)))
        res = gated_step(st, G, groups, dom)
        want, _ = train_step(st, G, obs)
        self.assertEqual(res.state.log_rates, want.log_rates)
        for a, b in zip(res.state.velocity, want.velocity):
            for x, y in zip(a, b): self.assertLessEqual(abs(x - y), 1e-12)

    def test_bound_coverage_over_every_legal_calibration(self):
        c = certify(self.groups, self.dom, G, LR)
        seen_min = None; seen_max = None
        for off in self.dom.assignments():
            choices = []
            for sid, group in self.groups:
                cands = all_feasible_instances_for_subject(group, off, self.dom, G, LR)
                if not cands: break
                choices.append((sid, group, cands))
            else:
                # enumerate every combination of per-subject legal choices
                import itertools
                for pick in itertools.product(*(c[2] for c in choices)):
                    times = []
                    for (sid, group, _), (_, chosen_times, _) in zip(choices, pick):
                        times.extend((sid, seq, a, b) for seq, a, b in chosen_times)
                    inst = Instance(off, tuple(times))
                    checks = validate_instance(inst, self.groups, self.dom, G)
                    self.assertTrue(all(checks.values()), checks)
                    value = instance_loss(inst, self.groups, G, LR)
                    seen_min = value if seen_min is None else min(seen_min, value)
                    seen_max = value if seen_max is None else max(seen_max, value)
        # the lower bound is attained, and every legal calibration is under the upper bound
        self.assertGreaterEqual(seen_max, c["upper"] - 1e-12)
        self.assertLessEqual(seen_min, c["lower"] + 1e-12)
        self.assertLessEqual(abs(c["lower"] - c["upper"]), 1e-12)

    def test_no_missed_worst_package(self):
        # every legal offset assignment must be examined, not sampled
        c = worst_calibration(self.groups, self.dom, G, LR)
        declared = 3 * 3
        self.assertEqual(c["assignments_examined"], declared)
        self.assertEqual(c["assignments_feasible"] + len(c["assignments_infeasible"]), declared)
        # worst over every assignment equals the DP result
        best = -1e9
        for off in self.dom.assignments():
            total = 0.0
            mass = 0.0
            for sid, group in self.groups:
                got = subject_worst(group, off, self.dom, G, LR)
                if got is None: total = None; break
                total += got[0]; mass += got[2]
            if total is not None: best = max(best, total / mass)
        self.assertLessEqual(abs(best - c["loss"]), 1e-14)

    def test_gated_step_keeps_old_params_when_unproven(self):
        groups, dom = self.groups, self.dom
        st = State(LR, tuple((0.,) * 2 for _ in range(3)))
        res = gated_step(st, G, groups, dom, gap_limit=-1.0)
        self.assertFalse(res.accepted)
        self.assertEqual(res.state, st)
        res = gated_step(st, G, groups, dom, budget={"within_reference": False})
        self.assertFalse(res.accepted)
        self.assertEqual(res.reason, "budget-exceeded")

    def test_robust_update_is_certified(self):
        st = State(LR, tuple((0.,) * 2 for _ in range(3)))
        res = gated_step(st, G, self.groups, self.dom)
        self.assertTrue(res.accepted)
        self.assertEqual(res.state.step, 1)
        self.assertLessEqual(res.after["upper"], res.before["lower"] + 1e-12)
        self.assertEqual(decode_instance(encode_instance(res.calibration)),
                         res.calibration)

    def test_analytic_gradient(self):
        grad, inst = robust_gradient(self.groups, self.dom, G, LR)
        h = 1e-6
        for b in range(3):
            for c in range(2):
                up = [[LR[i][d] for d in range(2)] for i in range(3)]
                dn = [[LR[i][d] for d in range(2)] for i in range(3)]
                up[b][c] += h; dn[b][c] -= h
                num = (instance_loss(inst, self.groups, G, up)
                       - instance_loss(inst, self.groups, G, dn)) / (2 * h)
                self.assertAlmostEqual(grad[b][c], num, places=5)


class SpecLoad(unittest.TestCase):
    """The declared workload: seed 27, 40 subjects, 4 devices, <=3
    recurrences, 8 segments, worst-loss bound gap limit 1e-6."""

    def test_five_rounds_and_reference_budget(self):
        import benchmarks.robust as B
        ends, offset_ranges, rows = B.build()
        grid = Grid(ends)
        groups, domain = prepare(rows, offset_ranges, grid)
        self.assertEqual(len(groups), 40)
        self.assertEqual(len(set(r.device for r in rows)), 4)
        self.assertLessEqual(max(len(g) for _, g in groups), 4)   # <= 3 recurrences
        self.assertEqual(len(ends), 8)
        st = State(tuple((math.log(0.1),) * 2 for _ in ends),
                   tuple((0.0,) * 2 for _ in ends))
        seen = st
        for _ in range(5):
            res = gated_step(seen, grid, groups, domain, gap_limit=1e-6)
            self.assertLessEqual(res.before["gap"], 1e-6)
            if res.after is not None:
                self.assertLessEqual(res.after["gap"], 1e-6)
            if res.accepted:
                self.assertLessEqual(res.after["upper"], res.before["lower"] + 1e-12)
                seen = res.state
        self.assertEqual(seen.step, 5)

    def test_reference_gap(self):
        import benchmarks.robust as B
        from survival.reference import dense_worst_loss
        ends, offset_ranges, rows = B.build()
        grid = Grid(ends)
        groups, domain = prepare(rows, offset_ranges, grid)
        lr = tuple((math.log(0.3),) * 2 for _ in ends)
        ours = worst_calibration(groups, domain, grid, lr)["loss"]
        ref, _, _ = dense_worst_loss(
            [dict(id=r.id, seq=r.seq, entry=r.entry, exit=r.exit,
                  cause=r.cause, weight=r.weight, device=r.device,
                  error=r.error) for r in rows],
            dict(domain.offset_options), dict(domain.error_options),
            ends, lr)
        self.assertLessEqual(abs(ours - ref), 1e-6)


if __name__ == '__main__':
    unittest.main()
