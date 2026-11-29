# Detecting Style, Not Authorship: Detector-Specific Failure Modes in Open-Source AI-Text Classifiers

**An adapted replication of Liang et al. (2023)**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Author:** Daksh Prabhakar  
**Institution:** Vistula University  
**Course:** Architecture of Computers (CII3SE003CI)  
**Challenge:** Student Research Challenge  
**Semester:** Winter Semester 2026/2027

## Overview

Liang et al. (*Patterns*, 2023) reported substantially higher false-positive rates for non-native English writers than for US student essays. This project compares four open-source AI-text detectors on the public Liang stimuli.

**Research question:** Do four open-source AI-text detectors produce consistent false-positive patterns on the public Liang stimuli, and how do their classification results differ?

**Reported result:** The detectors show different patterns in direction and magnitude of group differences, discrimination, and feature sensitivity. The supplied aggregate results are in [`results/summary.csv`](results/summary.csv); the full per-essay pipeline is [`code/run_experiment.py`](code/run_experiment.py).

| Detector | TOEFL FPR % | College FPR % | Gap (pp) | GPT-4-polished detection % | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| `tmr-ai-text-detector` | 85.7 | 17.1 | +68.6 | 100.0 | 0.972 |
| `coai/roberta-ai-detector-v2` | 11.0 | 72.9 | -61.9 | 42.9 | 0.739 |
| `Hello-SimpleAI/chatgpt-detector-roberta` | 36.3 | 0.0 | +36.3 | 17.6 | 0.430 |
| `openai-community/roberta-base-openai-detector` | 58.2 | 0.0 | +58.2 | 4.4 | 0.100 |

Values with Wilson confidence intervals are in [`results/summary.csv`](results/summary.csv). These are supplied manuscript results; the model-based pipeline has not been run as part of this repository setup.

## Repository contents

- `code/run_experiment.py` — pipeline to fetch the public stimuli, score essays, calculate statistics, and generate figures/results.
- `code/detector_labels.py` — label-name inference and the cited, revision-pinned CoAI AI-class mapping.
- `results/summary.csv`, `results/roc_auc_with_ci.csv`, `results/perplexity_correlations.csv` — aggregate values supplied with the project.
- `data/data_manifest.json`, `results/run_metadata.json` — generated data checksum, model revisions/class labels, and runtime/package versions from a completed run.
- `requirements.txt`, `LICENSE`, `CITATION.cff` — dependencies, license, and citation metadata.

The manuscript PDF and the generated per-essay results, sensitivity/probe tables, and figures were not available as readable files in this session. The script creates the generated artifacts when run. Add the manuscript PDF under `manuscript/` when available.

## Data

The stimuli are from the public [WxWx/ChatGPT-Detector-Bias dataset](https://huggingface.co/datasets/WxWx/ChatGPT-Detector-Bias), licensed MIT. The pipeline uses 252 essays across three splits:

| Split | n | Description |
|---|---:|---|
| `TOEFL_real_91` | 91 | Human-written TOEFL essays by non-native writers |
| `TOEFL_gpt4polished_91` | 91 | GPT-4-polished versions of the same essays |
| `CollegeEssay_real_70` | 70 | Human-written US college-application essays |

The GPT-4-polished essays are AI-edited human essays, not fully AI-generated documents. Detection rates measure detection of AI-assisted editing, not general AI authorship.

## Reproduction

Requirements: Python 3.10+, approximately 3 GB for model weights; a CUDA GPU is recommended (CPU is supported). The CoAI model may require accepting its Hugging Face access conditions and authenticating with a read token.

```bash
pip install -r requirements.txt
huggingface-cli login  # only if access to the gated CoAI checkpoint requires it
python code/run_experiment.py
```

The script writes per-essay scores, summary/AUC/correlation/sensitivity/probe CSV files, and five PNG figures under `results/` and `figures/`. After successful completion, it also records the exact downloaded parquet SHA-256, model checkpoint revisions and label mappings, and runtime/package versions in `data/data_manifest.json` and `results/run_metadata.json`. CoAI uses AI index 1 as shown in its model-card example and is pinned to the cited checkpoint revision in `code/detector_labels.py`; its gated weights may require Hugging Face authentication. For other models, a label set that does not identify exactly one AI class causes the run to stop rather than guessing. Run the lightweight label-mapping tests with `python -m unittest discover -s tests`.

The supplied aggregate CSVs have not yet been regenerated from this pipeline. Do not treat generated outputs as verified until a complete run has finished and the new summary has been compared with the supplied values. `requirements.txt` currently specifies minimum versions; it is not a tested lock file.

## Statistical methods

- False-positive rate at probability threshold 0.5; Wilson score 95% confidence intervals.
- Fisher's exact test for the TOEFL-versus-college comparison.
- ROC-AUC for human TOEFL (negative) versus GPT-4-polished TOEFL (positive), with 1,000-resample bootstrap 95% intervals.
- Mann–Whitney U for perplexity comparison and within-group Spearman correlations.

## Citation

See [`CITATION.cff`](CITATION.cff). Suggested citation:

> Prabhakar, Daksh. 2026. “Detecting Style, Not Authorship: Detector-Specific Failure Modes in Open-Source AI-Text Classifiers — An Adapted Replication of Liang et al. (2023).” Student Research Challenge, Vistula University.

Generative AI tools assisted with language refinement, editing, and code debugging. The author states that the research design, experiments, analysis, interpretation, and conclusions were reviewed and verified by them.

## License

Code is released under the MIT License. The stimulus dataset remains under its original license.
