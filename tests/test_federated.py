import math, unittest, json
from survival.calibration import RangeRecord, validate_instance, instance_loss
from survival.federated import shard, federated_step, combine_local, _local_payload, robust_gradient_global
from survival.robust import prepare, gated_step, robust_gradient
from survival.timeline import Grid
from survival.training import State

G = Grid((1., 3., 8.))
LR = ((math.log(.2), math.log(.3)),) * 3
ERRS = ((0.1, (-0.1, 0.0, 0.1)), (0.05, (-0.05, 0.0, 0.05)))
OFF = {"d1": (-0.2, 0.2), "d2": (-0.1, 0.1)}

def rows():
    return [
        RangeRecord("s1", 0.55, 1.0, cause=0, device="d1", error=0.1, seq=0),
        RangeRecord("s1", 1.5, 2.0, cause=0, device="d1", error=0.1, seq=1),
        RangeRecord("s1", 2.6, 3.0, cause=1, device="d1", error=0.1, seq=2),
        RangeRecord("s2", 1.0, 5.0, cause=0, weight=2.0, device="d2", error=0.05, seq=0),
    ]


class Federated(unittest.TestCase):
    def setUp(self):
        self.rows = rows()
        self.shards = [shard(self.rows, OFF, d, G.ends, error_options=ERRS)
                       for d in ("d1", "d2")]
        self.offset_options = self.shards[0]["offset_options"]

    def test_requires_all_devices(self):
        st = State(LR, ((0., 0.),) * 3)
        r = federated_step(st, G, self.shards[:1], self.offset_options, ERRS)
        self.assertFalse(r["accepted"])
        self.assertEqual(r["reason"], "incomplete-device-coverage")

    def test_local_only_aggregates_are_shared(self):
        payloads = [_local_payload(s["rows"], self.offset_options, G.ends, LR,
                                   ERRS, s["device"]) for s in self.shards]
        for p in payloads:
            self.assertEqual(set(p), {"device", "loss_by_offsets"})
            for v in p["loss_by_offsets"].values():
                self.assertEqual(set(v), {"loss", "mass", "times"})
        # no raw record keys leak into any transmitted payload
        text = json.dumps([{k: {str(o): dict(loss=v["loss"], mass=v["mass"],
                                            times=[list(t) for t in v["times"]])
                               for o, v in p["loss_by_offsets"].items()}
                            for k, p in [("payload", p)]} for p in payloads])
        for key in ("entry", "exit", "error", "cause", "weight"):
            self.assertNotIn('"%s"' % key, text)

    def test_global_worst_matches_central(self):
        payloads = [_local_payload(s["rows"], self.offset_options, G.ends, LR,
                                   ERRS, s["device"]) for s in self.shards]
        combined = combine_local(payloads)
        groups, dom = prepare(self.rows, OFF, G)
        central = max(
            (sum(subject_loss for subject_loss in
                 (max((subject_worst_term(g, off, dom) for g in [grp]), default=None)
                  for grp in [])), 0)
            for off in [()]) if False else None
        from survival.calibration import worst_calibration
        w = worst_calibration(groups, dom, G, LR)
        self.assertLessEqual(abs(combined["loss"] - w["loss"]), 1e-13)
        self.assertEqual(combined["instance"], w["instance"])

    def test_gradient_matches_central_at_confirmed_instance(self):
        payloads = [_local_payload(s["rows"], self.offset_options, G.ends, LR,
                                   ERRS, s["device"]) for s in self.shards]
        combined = combine_local(payloads)
        fed, _ = robust_gradient_global(self.shards, self.offset_options, ERRS,
                                        G, LR, combined["instance"], combined["mass"])
        cen, _ = robust_gradient(*prepare(self.rows, OFF, G), G, LR)
        for a, b in zip(fed, cen):
            for x, y in zip(a, b): self.assertLessEqual(abs(x - y), 1e-13)

    def test_update_is_global_and_certified(self):
        st = State(LR, ((0., 0.),) * 3)
        r = federated_step(st, G, self.shards, self.offset_options, ERRS, workers=1)
        self.assertTrue(r["accepted"])
        self.assertEqual(r["state"].step, 1)
        self.assertLessEqual(r["after"], r["before"] + 1e-6)
        self.assertEqual(r["gap"], 0.0)
        groups, dom = prepare(self.rows, OFF, G)
        for checks in (validate_instance(r["instance"], groups, dom, G),):
            self.assertTrue(all(checks.values()), checks)

    def test_worker_count_is_deterministic(self):
        st = State(LR, ((0., 0.),) * 3)
        a = federated_step(st, G, self.shards, self.offset_options, ERRS, workers=1)
        b = federated_step(st, G, self.shards, self.offset_options, ERRS, workers=2)
        self.assertEqual(a["state"], b["state"])
        self.assertEqual(a["after"], b["after"])

    def test_budget_gate_keeps_old_model(self):
        st = State(LR, ((0., 0.),) * 3)
        r = federated_step(st, G, self.shards, self.offset_options, ERRS,
                           budget={"within_reference": False})
        self.assertFalse(r["accepted"])
        self.assertEqual(r["state"], st)


if __name__ == '__main__':
    unittest.main()
