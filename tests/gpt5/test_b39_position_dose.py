"""Engineering fixtures for the frozen matching and panel gates. No model results are stored."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from color_b39_position_dose import source


def fixtures():
    selected = []
    for i in range(16):
        arms = {}
        for prefix in ("top", "equal"):
            for k, margin in ((1, -0.5), (4, 0.0), (16, 0.5)):
                arms[prefix + str(k)] = dict(m=margin, control=0.0, token=int(margin > 0),
                                             control_token=0, dose=[1.0, 1.0])
        condition = dict(common_dose=1.0, arms=arms)
        selected.append(dict(family_id=str(i), answer_ids=[1], expected=("红", "蓝")[i % 2],
                             free_correct=True, eligible=["natural"],
                             conditions={"paired": condition, "natural": condition}))
    return selected


class TestDose(unittest.TestCase):
    def test_pairing_and_sign(self):
        rows = fixtures()
        paired = source.summarize(rows + deepcopy(rows), "paired")
        self.assertTrue(paired["passed"])
        self.assertEqual(paired["matched_families"], 16)
        self.assertEqual(paired["increment"], 1.0)
        self.assertEqual(paired["word_increment"], 1.0)
        self.assertEqual(source.summarize(rows, "natural")["increment"], -1.0)

    def test_cross_arm_and_control_matching(self):
        rows = fixtures()
        for r in rows[:5]:
            r["conditions"]["paired"]["arms"]["equal16"]["dose"][1] = 1.2
        rows[5]["conditions"]["paired"]["arms"]["equal1"]["dose"] = [0.92, 0.92]
        rows[5]["conditions"]["paired"]["arms"]["equal16"]["dose"] = [1.04, 1.04]
        result = source.summarize(rows, "paired")
        self.assertFalse(result["passed"])
        self.assertEqual((result["eligible_families"], result["matched_families"]), (16, 10))
        self.assertFalse(source.summarize(rows[::2], "paired")["passed"])
        self.assertEqual(source.summarize(rows, "routed")["cases"], 0)

    def test_both_placements_and_frames(self):
        records = {(panel, i): r | {"panel": panel} for panel in source.PANELS
                   for i, r in enumerate(fixtures())}
        report = {key: {p: {"passed": True} for p in source.PANELS} for key in ("behavior", "numeric")}
        source.finish(report, records, {})
        self.assertEqual(report["qualified_placement"], "adjacent")
        self.assertTrue(report["common_dose_gate"])
        report["behavior"]["registry-adjacent"]["passed"] = False
        source.finish(report, records, {})
        self.assertEqual(report["qualified_placement"], "recent")
        for r in records.values():
            if r["panel"] == "ticket-recent":
                r["eligible"] = []
                r["conditions"] = {}
        source.finish(report, records, {})
        self.assertIsNone(report["qualified_placement"])
        self.assertFalse(report["common_dose_gate"])
