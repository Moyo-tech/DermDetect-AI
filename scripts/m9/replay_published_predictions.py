"""Recompute every reported HAM internal-test metric from the published predictions.

    python scripts/m9/replay_published_predictions.py            # verify (standard library only)
    python scripts/m9/replay_published_predictions.py --export   # rebuild the bundle (needs the private run outputs)

The bundle `docs/results/replay/ham_test_replay_bundle.json` holds, for each of the four
locked systems, one record per test lesion: an opaque lesion identifier, its bootstrap
cluster, the label and the mean logits. It also holds the frozen temperatures and
confidence cutoffs, and the metrics recorded by the single locked test run. It contains
no images, no image identifiers and no DDI data.

Verification feeds the logits through the unchanged evaluator (`dermdetect.evaluation`)
and requires the full metric tree and both sets of paired bootstrap intervals to equal
the recorded values exactly.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from dermdetect.evaluation.engine import paired_intervals  # noqa: E402
from dermdetect.evaluation.metrics import scores  # noqa: E402

BUNDLE = ROOT / "docs/results/replay/ham_test_replay_bundle.json"
SYSTEMS = ("dense7", "med7", "dense2", "med2")
JOINT_LOCK_SHA = "560952b7f5d3c88c5cd9ea77b7f04f250d3dc6c8cdac0cd359f44af95ff6d7e8"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export(private_root):
    """Build the bundle from the hash-checked private run outputs."""
    private_root = Path(private_root)
    run = private_root / "outputs/m7-run-20261122/retrieved/m7_output/internal_test"
    lock_path = private_root / "outputs/m6-rebind-20261122/joint_lock.json"
    receipt = json.loads((run / "receipt.json").read_text())
    if sha(run / "predictions.json") != receipt["predictions_SHA"] or sha(run / "metrics.json") != receipt["metrics_SHA"]:
        raise SystemExit("Run outputs do not match their receipt")
    if sha(lock_path) != JOINT_LOCK_SHA:
        raise SystemExit("Joint lock changed")
    lock = json.loads(lock_path.read_text())
    manifest = json.loads((private_root / lock["system_manifest"]["path"]).read_text())["systems"]
    physical = json.loads((run / "predictions.json").read_text())["physical"]
    recorded = json.loads((run / "metrics.json").read_text())["result"]
    bundle = {
        "schema": "ham-test-replay-bundle-v1",
        "source": {"joint_lock_SHA": JOINT_LOCK_SHA, "receipt_SHA": sha(run / "receipt.json"),
                   "predictions_SHA": receipt["predictions_SHA"], "metrics_SHA": receipt["metrics_SHA"]},
        "systems": {},
        "recorded_paired_intervals": recorded["paired_intervals"],
    }
    for name in SYSTEMS:
        spec = manifest[name]
        bundle["systems"][name] = {
            "temperature": spec["temperature"]["temperature"],
            "cutoffs": [rule["cutoff"] for rule in spec["confidence_rules"]],
            "lesions": [{"physical_id": r["physical_id"], "cluster_id": r["cluster_id"],
                         "label": r["label"], "mean_logits": r["mean_logits"]} for r in physical[name]],
            "recorded_metrics": recorded["systems"][name]["metrics"],
        }
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    BUNDLE.write_text(json.dumps(bundle, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    print(f"wrote {BUNDLE.relative_to(ROOT)} ({BUNDLE.stat().st_size:,} bytes)")


def replay():
    """Return a report; `all_exact` is True only if every number is reproduced."""
    bundle = json.loads(BUNDLE.read_text())
    same = lambda a, b: json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    report = {"systems": {}, "intervals": {}}
    tasks = {}
    for name in SYSTEMS:
        system = bundle["systems"][name]
        rows = system["lesions"]
        logits = tuple(tuple(r["mean_logits"]) for r in rows)
        labels = tuple(r["label"] for r in rows)
        got = scores(logits, labels, system["temperature"], cutoffs=system["cutoffs"])
        report["systems"][name] = {"lesions": len(rows), "exact_match": same(got, system["recorded_metrics"])}
        tasks[name] = dict(ids=tuple(r["physical_id"] for r in rows), logits=logits, labels=labels,
                           clusters=tuple(r["cluster_id"] for r in rows), temperature=system["temperature"])
    for kind in ("7", "2"):
        got = paired_intervals(tasks["dense" + kind], tasks["med" + kind], partition="internal_test")
        report["intervals"][kind] = same(got, bundle["recorded_paired_intervals"][kind])
    report["all_exact"] = all(s["exact_match"] for s in report["systems"].values()) and all(report["intervals"].values())
    return report


if __name__ == "__main__":
    if sys.argv[1:2] == ["--export"]:
        export(sys.argv[2] if len(sys.argv) > 2 else ROOT)
    else:
        result = replay()
        print(json.dumps(result, indent=1))
        sys.exit(0 if result["all_exact"] else 1)
