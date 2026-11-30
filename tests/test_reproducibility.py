"""Exercise the frozen aggregates and invariants without training or research data."""
import csv
from hashlib import sha256
from pathlib import Path
import sys
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "workflow"))
from analyze import score
from composition import groups_for_composition, normalize


def records(filename):
    with (ROOT / "results" / filename).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class ReproducibilityTests(unittest.TestCase):
    def test_aggregate_checksums(self):
        for line in (ROOT / "FROZEN_AGGREGATES.sha256").read_text().splitlines():
            digest, name = line.split("  ", 1)
            with self.subTest(name=name):
                self.assertEqual(sha256((ROOT / name).read_bytes()).hexdigest(), digest)

    def test_transitive_composition_isolation(self):
        labels = normalize(pd.Series([" a", "A ", "b", "b", "c", "d"]))
        profiles = [0, 1, 1, 2, 2, 3]
        groups = groups_for_composition(labels, profiles)
        self.assertEqual(len(set(groups[:5])), 1)
        self.assertNotEqual(groups[0], groups[-1])

    def test_equal_component_scores_use_within_group_means(self):
        toy = pd.DataFrame(dict(protocol=["test"] * 3, method=["test"] * 3,
                                degree=[2] * 3, process=["Log rate"] * 3,
                                observed=[700, 700, 710], predicted=[700, 700, 700],
                                component=["A", "A", "B"]))
        summary, _ = score(toy)
        self.assertAlmostEqual(float(summary.RMSE.iloc[0]), (100 / 3)**0.5)
        self.assertAlmostEqual(float(summary.equal_RMSE.iloc[0]), 50**0.5)

    def test_primary_wider_grid_claim(self):
        primary = [row for row in records("grid_comparison.csv") if row["process"] != "Log rate + Pa"]
        result = min(primary, key=lambda row: float(row["RMSE_wide"]))
        self.assertEqual((result["method"],result["degree"],result["process"]), ("LASSO","2","Log rate"))
        self.assertAlmostEqual(float(result["RMSE_wide"]), 22.54, places=2)

    def test_point_estimates_and_intervals(self):
        pairs = [row for row in records("rmse_contrasts.csv")
                 if row["grid"] == "wide" and row["contrast"] == "Triads minus pairs"]
        self.assertEqual(len(pairs), 4)
        covered = []
        for weight in ("pooled", "equal"):
            self.assertTrue(all(float(row[f"{weight}_estimate"]) > 0 for row in pairs))
            covered.append(sum(float(row[f"{weight}_low"]) <= 0 <= float(row[f"{weight}_high"])
                               for row in pairs))
        self.assertEqual(covered, [2, 4])


if __name__ == "__main__":
    unittest.main()
