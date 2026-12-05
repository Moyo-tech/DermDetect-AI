"""The published test-set predictions must reproduce every reported HAM metric exactly."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class PublishedReplay(unittest.TestCase):
    def test_bundle_reproduces_recorded_metrics_and_intervals(self):
        spec = importlib.util.spec_from_file_location(
            "replay_published_predictions", ROOT / "scripts/m9/replay_published_predictions.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        report = module.replay()
        self.assertEqual({name: s["lesions"] for name, s in report["systems"].items()},
                         {"dense7": 1117, "med7": 1117, "dense2": 1083, "med2": 1083})
        for name, system in report["systems"].items():
            self.assertTrue(system["exact_match"], name)
        self.assertEqual(report["intervals"], {"7": True, "2": True})
        self.assertTrue(report["all_exact"])


if __name__ == "__main__":
    unittest.main()
