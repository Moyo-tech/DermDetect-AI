# DermDetect-R

**A protocol-locked rebuild of DermDetect-AI. It compares frozen MedSigLIP embeddings with an ImageNet DenseNet121 on skin-lesion images, from a leakage-safe split through calibration and a single external test, to measured compute cost.**

Status, November 2026: the study is complete. The results come from single locked runs and have not been peer-reviewed. This is research only, not a clinical tool.

[Final report](docs/final_experiment_report.md) · [Model card](docs/model_card.md) · [Data statement](docs/data_statement.md) · [Reproducibility and evidence map](docs/reproducibility.md) · [Protocol](docs/METHODS_AND_STATUS.md)

## Why this project exists

DermDetect-AI began as an educational prototype: a DenseNet121 classifier behind a Streamlit app, which reported **91.68% accuracy**. An audit found that number could not be trusted as a measure of performance:
- it came from the same validation data used to pick the model;
- lesion and patient separation were never shown;
- training could not be reproduced from the notebooks;
- the app preprocessed images differently from training;
- its confidence scores were uncalibrated.

None of this is unusual. It is how many medical-imaging results end up overstated.

So the prototype was rebuilt as a controlled experiment around one practical question:

> Under limited compute, how do frozen medical foundation-model embeddings (MedSigLIP) and a conventional ImageNet-pretrained DenseNet121 compare in class-balanced performance, calibration, selective prediction and end-to-end cost, on the same leakage-safe HAM10000 split? And how well do both transfer to clinical photographs across skin tones (DDI)?

The question matters because a frozen foundation model plus a linear probe is the cheapest way to adapt AI to a new medical task. Whether that shortcut is accurate, well calibrated and robust, and what it costs, are usually asserted rather than measured.

## What we found

| | DenseNet121 | MedSigLIP probe | MedSigLIP − DenseNet (95% CI) |
|---|---:|---:|---|
| HAM test, seven-class macro-F1 | 0.644 | **0.710** | +0.018 to +0.111 |
| HAM test, seven-class Brier (lower is better) | 0.274 | **0.227** | −0.074 to −0.019 |
| HAM test, binary AUROC | 0.897 | **0.924** | |
| **DDI clinical photos, AUROC** | **0.583** | 0.447 | −0.201 to −0.077 |
| L4 accelerator time to adapt | 6,442 s | **1,959 s** | |
| CPU inference per image | **0.1 s** | 6.8–7.9 s | |

- **On dermoscopy (HAM10000)**, the MedSigLIP probe was more accurate and better calibrated, and it abstained more usefully. It needed about a third of DenseNet's accelerator time to adapt.
- **The trade-off** is inference: MedSigLIP is about 70–80× slower per image on CPU, and its weights are about 70× larger.
- **On clinical photographs (DDI)**, both systems lost most of their ability to tell malignant from benign. DenseNet stayed weakly above chance; MedSigLIP fell slightly below it. Both were lowest in Fitzpatrick V–VI. These group results are descriptive, with wide intervals, and are not a fairness claim.
- **Takeaway:** an advantage on one image type did not carry over to another. Domain-matched validation is required before any practical use.

![AUROC on the HAM test and on DDI by Fitzpatrick group](docs/figures/auroc_ham_vs_ddi_groups.svg)

The full results, figures, per-class detail and compute ledger are in the [final report](docs/final_experiment_report.md).

## Why the results can be trusted

The point of the rebuild was to make each number traceable, and to make it hard to fool ourselves:
- **Leakage-safe data.** All 10,015 HAM images were checked for exact and near duplicates. 665 candidate pairs were reviewed, with source, agent and human decisions recorded separately. Images were grouped into 7,449 physical lesions before a sealed 70/15/15 split. Uncertain links were kept together, never silently merged or dropped.
- **Decisions made before results.** All four systems were frozen in a joint lock before any test outcome was seen: checkpoints, probes, temperatures, decision thresholds and the evaluator code. That includes seven-class and binary versions of each model. The DDI rules were locked separately before any DDI label was read.
- **One shot per test set.** The HAM test and DDI were each evaluated once by a supervised runner. Metrics were recorded before any error review, with no reruns, no tuning on test data and no threshold shopping.
- **Uncertainty, not just accuracy.** The evaluation reports calibration (Brier, NLL, ECE, reliability diagrams), abstention at fixed coverage, and paired bootstrap intervals for every primary comparison.
- **An external test.** DDI is a different modality (clinical photos), has a different disease mix and covers predefined skin-tone groups.
- **Real cost accounting.** GPU, CPU, storage and money are measured per stage, and first-run cost is kept separate from cached re-adaptation.
- **Negative findings kept.** The DDI collapse, inconclusive comparisons, failed runs and one protocol deviation are all reported, not hidden.
- **Replayable.** The lesion-level HAM test predictions are published. Running them through the locked evaluator reproduces every reported HAM metric and interval exactly ([how to check](#run-the-checks)). 433 tests pass.

## What this does not show

- No clinical, diagnostic, safety or fairness claim follows from this work.
- It compares **complete systems**: architecture, input resolution, adaptation method and pretraining data all differ, so no difference can be credited to medical pretraining alone.
- The evidence base is one training seed, one split, and validation data reused for model selection and calibration.
- DDI has no patient IDs, so DDI intervals treat each image as independent.
- See the report's limitations and deviations sections.

## Who can use this, and how

- **Choosing a model under limited compute.** A medical-imaging researcher or ML engineer deciding between reusing a large medical encoder and adapting a smaller general-purpose model can use this comparison to plan their own tests. The two lessons that transfer are to budget for inference on the hardware you actually have, and to test on relevant external images before committing to a model.
- **Checking the evidence.** Anyone can clone the repository and recompute every reported HAM test metric and interval from the published lesion-level predictions ([how to check](#run-the-checks)). DDI is different: per-image scores were not retained, so the DDI numbers can be checked against the released aggregate tables but an ROC curve cannot be rebuilt.
- **Extending the protocol.** A graduate researcher with access to HAM10000 and the pinned weights can rerun stages or swap in a different encoder while keeping the data split, label mapping and evaluation rules fixed, so that the new result is directly comparable. The [reproducibility guide](docs/reproducibility.md) lists what is needed.

## Repository map

| Path | Contents |
|---|---|
| `docs/` | Methods, final report, model card, data statement, reproducibility guide and provenance notes; result tables in `docs/results/`, figures in `docs/figures/` |
| `src/dermdetect/` | Data contracts, model wrappers, probes and calibration, the locked evaluator and metrics, and the DDI adapter |
| `scripts/` | Supervised runners for each stage; `scripts/m9/` builds the tables and replays the test metrics |
| `tests/` | 433 tests on invented or synthetic data, plus the replay of the published predictions |
| `requirements-m3-model-dev*.txt` | Pinned Python 3.11 environment (hash lock) |
| `Notebooks/`, `app.py`, `model/` | The original prototype, preserved as history; not the rebuilt pipeline |

## Run the checks

Python 3.11 is the tested version.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-m3-model-dev.txt
PYTHONPATH=src:tests python -m unittest discover -s tests
python scripts/m9/replay_published_predictions.py
```

- The first check runs 433 tests on invented data. Without the requirements installed, the standard-library tests still run and the rest are skipped.
- The second check recomputes every reported HAM test metric and bootstrap interval from the published lesion-level predictions and requires an exact match. It needs no dependencies and takes about 20 seconds.

Real data, weights and caches are not distributed. Rebuilding needs HAM10000, the pinned weights (including accepting MedSigLIP's terms) and an accelerator; see [reproducibility](docs/reproducibility.md).

## Agentic engineering

This project was built with AI coding agents (OpenAI Codex and Claude Code) as engineering assistance, under a protocol in which no consequential step went ahead without the author's approval.

**The author:**
- set the research question and scope, and decided to rebuild the prototype after auditing it;
- approved every gate: data access, split targets and seed, the lock, the opening of each test set, spending and retention;
- made the 366 visual duplicate-review decisions, which were the binding ones;
- revised or rejected plans, held the accounts, licences and budget, and reviewed and approved the code and results.

**The agents** assisted with implementation under that direction. They wrote pipeline code alongside the author's, wrote and ran the tests, gave first-pass, non-binding recommendations on 647 of the 665 candidate duplicate pairs, ran the approved compute jobs, drafted documentation and carried out a pre-publication code review. Agent recommendations and human decisions are recorded separately throughout.

## Data and licences

- **Code:** MIT licence ([LICENSE](LICENSE)). The licence covers the code only, not the datasets, the model weights or the historical example images.
- **HAM10000:** Tschandl, Rosendahl and Kittler, *Scientific Data* 5, 180161 (2018). Harvard Dataverse, DOI 10.7910/DVN/DBW86T, CC BY-NC 4.0.
- **DDI:** Daneshjou et al., "Disparities in dermatology AI performance on a diverse, curated clinical image set", *Science Advances* (2022), DOI 10.1126/sciadv.abq6147; dataset DOI 10.71718/kqee-3z39 (Stanford AIMI). Used under its Research Use Agreement (personal, non-commercial, non-clinical research; no redistribution). Only aggregate results are reported; no DDI images or per-image outputs are stored or shared.
- **MedSigLIP:** Health AI Developer Foundations terms.
- **This repository** contains no research images, patient data, credentials or trained research weights. The replay bundle in `docs/results/replay/` is derived from HAM10000 (lesion-level labels and logits, no image identifiers) and is shared under CC BY-NC 4.0.

## The original prototype

The historical DermDetect-AI app (`app.py`, `model/optimisedmodel121.h5`, `Notebooks/`) is kept unchanged for provenance. Its scores are uncalibrated, its SSIM "relevance" filter is unvalidated, and its metrics are not independent-test evidence. Do not use it, or anything here, to guide diagnosis or treatment, and do not upload identifiable medical images to any demo.
