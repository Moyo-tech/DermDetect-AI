"""Cross-check the standard-library metrics against scikit-learn on random invented data."""
import importlib.util as _spec
import unittest

if any(_spec.find_spec(_m) is None for _m in ("numpy", "scipy", "sklearn")):
    raise unittest.SkipTest("requires the model-development environment (requirements-m3-model-dev.txt)")

import numpy as np
from scipy.special import logsumexp
from sklearn import metrics as reference

from dermdetect.evaluation.metrics import probabilities, scores


def random_case(rng, trial):
    """Invented logits with class signal, optional heavy ties and integer multiplicities."""
    classes = int(rng.choice([2, 7]))
    n = int(rng.integers(30, 300))
    labels = rng.integers(0, classes, n)
    labels[:classes] = np.arange(classes)  # every class present
    logits = rng.normal(size=(n, classes)) * rng.choice([0.5, 2.0, 5.0])
    logits += np.eye(classes)[labels] * rng.choice([0.0, 1.0, 3.0])
    if trial % 3 == 0:
        logits = np.round(logits)  # many exactly tied scores
    if classes == 2:
        logits[:, 0] = 0.0
    weights = rng.integers(0, 4, n) if trial % 2 else np.ones(n, dtype=int)
    weights[:classes] = np.maximum(weights[:classes], 1)
    temperature = float(rng.choice([0.5, 1.0, 1.7]))
    return classes, logits, labels, weights, temperature


class ReferenceAgreement(unittest.TestCase):
    def test_metrics_match_scikit_learn_including_ties_and_weights(self):
        rng = np.random.default_rng(20260729)
        for trial in range(60):
            classes, logits, labels, weights, temperature = random_case(rng, trial)
            got = scores(logits.tolist(), [int(y) for y in labels], temperature,
                         weights=[int(w) for w in weights])
            # Integer weights mean "this lesion appears w times": expand for the reference.
            y = np.repeat(labels, weights)
            z = np.repeat(logits, weights, axis=0) / temperature
            # Same probabilities as the evaluator, so tied scores stay exactly tied.
            p = np.repeat(np.array(probabilities(logits.tolist(), temperature)[0]), weights, axis=0)
            predicted = (p[:, 1] >= 0.5).astype(int) if classes == 2 else p.argmax(axis=1)
            auroc = [reference.roc_auc_score(y == c, p[:, c]) for c in range(classes)]
            ap = [reference.average_precision_score(y == c, p[:, c]) for c in range(classes)]
            confidence, correct = p.max(axis=1), predicted == y
            bins = np.minimum(14, (confidence * 15).astype(int))
            ece = sum(abs(confidence[bins == b].mean() - correct[bins == b].mean()) * (bins == b).mean()
                      for b in set(bins))
            expected = {
                "accuracy": reference.accuracy_score(y, predicted),
                "macro_F1": reference.f1_score(y, predicted, average="macro", labels=range(classes), zero_division=0),
                "balanced_accuracy": reference.balanced_accuracy_score(y, predicted),
                "MCC": reference.matthews_corrcoef(y, predicted),
                "NLL": float(np.mean(logsumexp(z, axis=1) - z[np.arange(len(y)), y])),
                "multiclass_Brier": float(((p - np.eye(classes)[y]) ** 2).sum(axis=1).mean()),
                "macro_AUROC": float(np.mean(auroc)),
                "macro_AP": float(np.mean(ap)),
                "ECE": float(ece),
            }
            if classes == 2:
                expected.update(AUROC=auroc[1], AP=ap[1], binary_Brier=reference.brier_score_loss(y, p[:, 1]),
                                sensitivity=reference.recall_score(y, predicted),
                                specificity=reference.recall_score(y, predicted, pos_label=0))
            for name, value in expected.items():
                with self.subTest(trial=trial, classes=classes, metric=name):
                    if got[name]["value"] is None:  # e.g. MCC with a single predicted class
                        self.assertEqual(name, "MCC")
                        self.assertEqual(value, 0.0)
                    else:
                        self.assertAlmostEqual(got[name]["value"], value, places=12)


if __name__ == "__main__":
    unittest.main()
