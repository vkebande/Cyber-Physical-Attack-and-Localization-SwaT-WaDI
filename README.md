# CPS-ADL: Event-Safe Cyber-Physical Attack Detection and Localization

Reproducibility materials for the manuscript **“Intelligent Event-Safe Cyber-Physical Attack Detection and Localization in Critical Water Infrastructure: A Cross-Dataset Study of SWaT and WADI.”**

The project evaluates a Cyber-Physical Attack Detection and Localization (CPS-ADL) framework on the Secure Water Treatment (SWaT) and Water Distribution (WADI) testbeds. The framework combines an autoencoder, Isolation Forest, temporal XGBoost, validation-calibrated late fusion, reconstruction-based component and zone localization, and SHAP explanations.

## Repository contents

```text
.
├── notebooks/
│   └── CPS_ADL_complete_pipeline.ipynb
├── scripts/
│   ├── check_reported_results.py
│   ├── generate_figure10.py
│   ├── generate_combined_event_matrix.py
│   ├── generate_validation_curves.py
│   ├── make_combined_fusion_weights.py
│   ├── make_event_performance_large.py
│   └── make_score_streams.py
├── results/
│   ├── swat/
│   ├── wadi/
│   └── ablation/
├── docs/
│   └── DATA.md
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

The notebook outputs have been cleared to keep the repository compact. The committed `results/` files are the final lightweight tables, configurations, feature policies, partition summaries, and audit outputs used to verify the manuscript.

## Data access

The raw SWaT and WADI datasets are **not redistributed** in this repository. They must be obtained from their official custodians under the applicable access conditions. See [docs/DATA.md](docs/DATA.md) for the expected files and placement guidance.

## Environment

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The main notebook was originally executed in Google Colab. Its upload cells can be replaced with local paths when running outside Colab.

## Reproducing the workflow

1. Obtain the official SWaT and WADI files.
2. Start Jupyter:

   ```bash
   jupyter lab
   ```

3. Open `notebooks/CPS_ADL_complete_pipeline.ipynb`.
4. Run the WADI workflow first, followed by the SWaT workflow and the fusion-ablation cells.
5. Compare the generated outputs with the committed files under `results/`.

The notebook implements:

- official-label reconciliation;
- chronological, event-safe partitioning;
- leakage-aware preprocessing;
- autoencoder and Isolation Forest normal-behaviour models;
- causal temporal XGBoost features;
- validation-based score calibration, fusion-weight selection, and threshold freezing;
- untouched-test observation- and event-level evaluation;
- detection-delay analysis;
- reconstruction-based component and zone localization;
- SHAP-based predictive explanation; and
- detector-combination ablation.

## Verify reported results

Run the lightweight consistency check without the raw datasets:

```bash
python scripts/check_reported_results.py
```

The check validates the principal SWaT and WADI test metrics, selected fusion weights, event coverage, and localization values against the committed result files. The same check runs automatically through GitHub Actions on every push and pull request.

## Principal reported results

| Dataset | Method highlighted in manuscript | F1 | ROC-AUC | PR-AUC | Detected events |
|---|---|---:|---:|---:|---:|
| SWaT | Isolation Forest (highest event coverage) | 0.2925 | 0.6949 | 0.2614 | 5/7 |
| WADI | Late-fusion ensemble | 0.3184 | 0.8390 | 0.2735 | 3/4 |

The SWaT autoencoder achieved ROC-AUC 0.9121 and PR-AUC 0.5940. Reconstruction-based localization achieved a top-5 component hit rate and zone accuracy of 0.6667 among late-fusion-detected events on both datasets.

## Reproducibility notes

- Validation-selected preprocessing, fusion weights, and thresholds are frozen before untouched-test evaluation.
- Complete attack events are assigned to one partition; events are not split across training, validation, and test data.
- Localization is evaluated only for events detected by the final late-fusion ensemble.
- Some saved result files retain the earlier label `Proposed Late-Fusion Ensemble`; this refers to the same method called `Late-fusion ensemble` in the manuscript.
- Large datasets, fitted model binaries, and intermediate arrays are intentionally excluded from version control.

## Citation

Citation metadata are provided in [CITATION.cff](CITATION.cff). Update the repository URL, publication year, volume, pages, and DOI after archival or journal publication.

## License

The source code is released under the MIT License. Dataset licenses and access conditions remain with the respective dataset custodians.

