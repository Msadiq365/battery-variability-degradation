# Archive: superseded scripts

These scripts are from the first version of the analysis. They are kept for transparency only and should not be used to reproduce the paper.

The first version merged each cell's preliminary workbook (cycles 1 to 21) with its degradation-stage workbook (cycles 1 to 101) on `Cycle_Index`. Because both files are numbered from cycle 1, the merge mixed preliminary and protocol cycles. This created spurious charge-current variability in the fixed-rate cells and contaminated the fade rates. Results from these scripts, including the reported dominance of charge-current variability, the cubic degradation law, the 2 A threshold and the economic results built on them, are invalid.

| File | What it was |
|---|---|
| `battery_analysis_pipeline.py` | First pipeline (mean-rate hypothesis) |
| `revision_analysis.py` | First revision analysis on the merged features |
| `revision_v3_corrected.py` | First attempt at separate processing; its superposition calibration was later found to be biased |
| `revision_v4_path_dependence.py` | Predecessor of `revision_v4_1.py` |
| `battery_diagnostic.py`, `figure1_generator.py`, `find_dataset.py` | Helpers for the first version |

The corrected analysis is in the repository root; see the main `README.md`.
