# Reproducibility and evidence map — DermDetect-R

This document shows how each reported number traces to a saved, hash-bound record, and what can be re-checked without new experiments. Held-out HAM and DDI evaluations were single locked runs. **Do not re-run them to "reproduce" results**: the protocol forbids outcome-driven reruns.

## 1. Environment

| Use | Python | Pins |
|---|---|---|
| Local development, tests, report build | 3.11.13 (`env/m3-model-dev`) | `requirements-m3-model-dev.txt`, hash lock `requirements-m3-model-dev.lock.txt` (macOS arm64) |
| Cloud CPU inference (M6–M8) | 3.11.13 | 47 Linux distributions: `outputs/m8-ddi-run-20261123/setup_input/requirements-linux.lock.txt` (unpublished; `uv`-installed, version-checked at runtime) |
| HAM integrity (M2) | 3.11 (`env/m2-integrity`) | `requirements-m2-integrity.txt` (Pillow 12.3.0) |

**Model artifacts** (private, not in Git):
- MedSigLIP revision `9cea28a1a1195f665105faa6e8544c112fd960a4`, `model.safetensors` SHA `3e1722b8…`.
- DenseNet selected checkpoint `outputs/m4-trained-private-handoff-20261004/best_epoch_021.pt`, SHA `5cfda594…`.

## 2. Checks

### 2.1 Checks anyone can run from this repository

1. **Regression suite** (433 tests; invented data only). Last run 5 Dec 2026 with the pinned environment: `Ran 433 tests … OK`.

```bash
pip install -r requirements-m3-model-dev.txt
PYTHONPATH=src:tests python -m unittest discover -s tests
```

Without the requirements installed, the standard-library tests still run and the tests that need NumPy, PyTorch or Pillow are skipped.

2. **Replay of the HAM internal-test metrics.** `docs/results/replay/ham_test_replay_bundle.json` holds one record per test lesion for each of the four locked systems (opaque lesion identifier, bootstrap cluster, label, mean logits), the frozen temperatures and cutoffs, and the metrics recorded by the locked run. The script feeds the logits through the unchanged evaluator and requires every metric and both paired-interval sets to match exactly. It uses the standard library only and takes about 20 s. Last run: `all_exact: true`.

```bash
python scripts/m9/replay_published_predictions.py
```

The bundle contains no images, no image identifiers and no DDI data.

### 2.2 Checks that need the unpublished run outputs

These read the original run directories under `outputs/`, which are not in the repository. They are listed so the provenance of the tables is clear.

- `scripts/m9/replay_m7_metrics.py` is the original replay against the full run output.
- `scripts/m9/build_m9_tables.py` rebuilds `docs/results/*.csv` and `docs/figures/*.svg` from the hash-checked run records and writes `m9_build_manifest.json`.
- `scripts/m9/check_report_numbers.py` checks the figures quoted in the report against those records (60 checks, none failing at the last run).

**DDI cannot be replayed at the prediction level.** Under aggregate-only retention, no per-image DDI predictions exist. The DDI tables are derived from the hash-checked `metrics.json` of the single locked run, bound by receipt `74805d76…`.

## 3. Evidence map

Paths under `outputs/` and `env/` refer to the author's unpublished working records. They are named here so that each claim has a specific, hash-bound source.

| Claim area | Primary evidence | Binding |
|---|---|---|
| Split and lesion identities | `outputs/m2-production-closeout/production_seal.json` | 5,214 / 1,118 / 1,117 units; seal recorded in M2 |
| DenseNet training and selection | `outputs/m4-full-execution-proposal/MedSigLIP_next_preparation/completed_private_handoff_closeout_pending.json`; checkpoint above | epoch 21; CUDA reload difference 0.0 |
| MedSigLIP embedding cache | `outputs/m4-Med-private-cache-20261004/`; verification `outputs/m4-Med-private-cache-verification-20261004/verification.json` | features `bde1f577…`, metadata `8feb14d1…` |
| Probes, temperatures, cutoffs | `outputs/m5-CPU-reactivation-execution-20261007/M5_summary_for_M6_proposal.json` | 71 files hash-verified |
| CPU route equivalence | M6 compatibility check, 22 Nov (development log, unpublished) | DenseNet exact; MedSigLIP ≤ 7.4e-7 vs GPU cache |
| Joint lock (all four systems + evaluator) | `outputs/m6-rebind-20261122/joint_lock.json` | `560952b7…`; scientific digest `3398a83c…`; numerical policy `4cc2dcf4…` |
| HAM internal-test results | `outputs/m7-run-20261122/retrieved/m7_output/internal_test/` | receipt `f704be72…`; metrics `05d3cd36…`; predictions `4471d112…`; compute `be423658…` |
| DDI add-on lock | `outputs/m8-ddi-lock-20261123/ddi_addon_lock.json` | `126ff64f…`; evaluator `af158446…`; integrity `3b15b22a…` |
| DDI results | `outputs/m8-ddi-run-20261123/retrieved/dermdetect_runpod/m8_output/ddi/` | receipt `74805d76…`; metrics `eeb35776…`; compute `1241f943…`; run approval `68bee0a2…` |
| M4 GPU time and credits | `outputs/m4-full-execution-proposal/MedSigLIP_next_preparation/M4_user_attested_resource_cost_closeout.json` | 10,911.68 s; 21.61 → 19.61 credits (user-attested) |
| M5 CPU time | `outputs/m5-CPU-reactivation-execution-20261007/completed_private_handoff_Sleep_pending.json` | features 2,125.7 s; fits 99.7 s |
| Runpod spend | `benchmark_provider.json`/receipts in `outputs/runpod-*`, `outputs/m7-run-20261122/`, `outputs/m8-ddi-run-20261123/`; final balance read 23 Nov ($6.8151) | first recorded balance $10.00 (17 Nov) |
| Approvals and authority | review and decision logs (unpublished) | author's approval recorded per gate |
| Historical-claim corrections | [claim ledger](PROVENANCE.md) | |
| Report tables and figures | `results/`, `figures/`, `results/m9_build_manifest.json` | input and output SHA-256 |

## 4. Rebuilding the systems from scratch

Rebuilding is possible in principle but needs:
- the HAM files;
- the pinned weights, with acceptance of MedSigLIP's terms;
- the M2 sealed manifests;
- an accelerator for DenseNet training and MedSigLIP extraction (about 0.5–1.8 L4-hours each in this study).

The stages run in order: split and seal (M2), environment (M3), training and extraction (M4), probes and calibration (M5), joint lock (M6). The runner for each stage is in `scripts/`; [methods](METHODS_AND_STATUS.md) gives the settings.

Bitwise identity of a retrained DenseNet is **not** expected across hardware or driver versions. Deterministic algorithms were enabled, but this was a single seed. The probe and calibration stages are deterministic given the caches (reload differences 0.0).

## 5. What is excluded from any release

- Raw HAM or DDI images.
- DDI per-image data, which was never retained.
- Model weights and caches, which are private by licence and size.
- Credentials and tokens. Hugging Face access stayed with the user's local client; signed links were never logged.
- Private provider identifiers beyond what these records already contain.
