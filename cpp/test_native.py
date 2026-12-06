import csv
import io
import math
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest


class NativeSimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.binary = Path(cls.tmp.name) / "hawking_sim"
        source = Path(__file__).with_name("hawking_sim.cpp")
        subprocess.run(
            [*shlex.split(os.environ.get("CXX", "c++")), "-O2", "-std=c++17",
             str(source), "-o", str(cls.binary)], check=True
        )

    def rows(self, *options):
        data = subprocess.check_output([self.binary, *options], text=True)
        return list(csv.DictReader(io.StringIO(data)))

    def test_no_click_survival_and_switching(self):
        alpha, beta, t = 0.25, 0.40, 1.5
        h0, h1 = 1.0 * (1.0 - 0.35**2), 1.8 * (1.0 - 0.65**2)
        a, d = -h0 - alpha, -h1 - beta
        center = (a + d) / 2
        delta = math.sqrt(((a - d) / 2)**2 + alpha * beta)
        survival = math.exp(t * center) * (
            math.cosh(t * delta) + (-h0 - center) / delta * math.sinh(t * delta)
        )
        for method in ("direct", "thinned"):
            rows = self.rows("--method", method, "--paths", "12000", "--channels", "2",
                             "--times", str(t), "--seed", "175")
            observed = sum(int(row["count"]) == 0 for row in rows) / len(rows)
            se = math.sqrt(survival * (1 - survival) / len(rows))
            self.assertLess(abs(observed - survival), 6 * se, method)
            self.assertTrue(all(0 < float(r["energy"]) <= 1 for r in rows))

    def test_hidden_limit_and_fast_stiff_clock(self):
        t, alpha, beta = 400000, 1e7, 2e7
        rows = self.rows("--paths", "5000", "--times", str(t), "--alpha", str(alpha),
                         "--beta", str(beta), "--m0", "0", "--m1", "0")
        expected = alpha / (alpha + beta)
        observed = sum(int(r["z"]) for r in rows) / len(rows)
        self.assertLess(abs(observed - expected), 6 * math.sqrt(expected*(1-expected)/len(rows)))
        self.assertTrue(all(r["energy"] == "1" and r["count"] == "0" for r in rows))

    def test_emissions_and_path_energy_conservation(self):
        path = Path(self.tmp.name) / "emissions.csv"
        for method in ("direct", "thinned"):
            rows = self.rows("--method", method, "--times", "0,1,5", "--paths", "1000",
                             "--events", str(path), "--channels", "3", "--seed", "17")
            with path.open() as stream:
                events = list(csv.DictReader(stream))
            losses = {}
            counts = {}
            for event in events:
                n = int(event["channel"])
                self.assertIn(n, (0, 1, 2))
                self.assertEqual(int(event["z_before"]) ^ (n % 2), int(event["z_after"]))
                p = event["path"]
                losses[p] = losses.get(p, 0) + float(event["emitted"])
                counts[p] = counts.get(p, 0) + 1
            for row in (r for r in rows if r["t"] == "5"):
                self.assertAlmostEqual(float(row["energy"]) + losses.get(row["path"], 0), 1)
                self.assertEqual(int(row["count"]), counts.get(row["path"], 0))

    def test_parameter_validation(self):
        for options in [("--q1", "1"), ("--times", "2,1"), ("--beta", "nan"),
                        ("--channels", "0"), ("--m0", "-1"), ("--seed", "-7")]:
            p = subprocess.run([self.binary, *options], capture_output=True)
            self.assertNotEqual(p.returncode, 0, options)


if __name__ == "__main__":
    unittest.main()
