# Deep Learning-Based Missing 3D Marker Reconstruction

A course project on reconstructing missing optical-motion-capture marker coordinates using **PyTorch BiGRU**, **1D U-Net**, **SAITS-inspired attention**, and **residual BiGRU**. Includes a native-R `imputeTS` comparison, an optional OpenSim-derived *rigid-body* baseline, **fine-tuning**, and a **Gradio demo**.

> **Scope:** Offline, non-causal reconstruction on recorded 3D trajectories. This is a research/education demo, **not** live NDI tracking or a validated medical device. The OpenSim-derived rigid baseline is an implementation in this repository; it is **not** the dataset owner's full OpenSim Inverse Kinematics algorithm.

## Project overview

- Data explored: 21 participants, 99 TRC trials, 39 markers, 120 Hz.
- Windowing: 120 frames (1 s), stride 60 frames.
- Participant-disjoint split: 15 train, 3 validation, 3 test participants.
- Preprocessing output: 13,261 train / 3,337 validation / 3,252 test *overlapping windows*.
- Synthetic occlusions: 50, 100, 250, 500 ms.
- Training: BiGRU, SAITS-inspired network, 1D U-Net; residual correction experiment.
- Fine-tuning: BiGRU checkpoint, 15 additional epochs, LR 1e-4, long-gap focus (250/500 ms).

## Results (recorded experiments; not rerun in this repository)

| Validation (mean 3D error, four durations) | Error (mm) |
|---|---:|
| Original BiGRU (50-epoch checkpoint) | 105.84 |
| Fine-tuned BiGRU | **82.88** |
| imputeTS Spline | **12.51** |
| Linear interpolation | 28.36 |

Fine-tuning improved the BiGRU average validation error by approximately **21.7% relative to the original BiGRU**. The spline baseline remains more accurate. The independent **Phase 5 test-subset** experiment used 240 windows (not all 3,252 windows) and evaluated *pre-fine-tuning* checkpoints; **do not** report the fine-tuned validation error as a final test-set result. The residual BiGRU run retained the zero-correction Spline initialization (best epoch 0), so its Spline-level error is not evidence of a learned improvement. Kalman coverage can be less than 100%; compare coverage as well as error.

## Notebook order

| File | Purpose |
|---|---|
| `01_Data_Understanding.ipynb` | Read TRC files; inspect markers, recording quality, activities, and missingness |
| `02_Data_Preprocessing.ipynb` | Participant-disjoint split, normalization, fixed-length windows and saved arrays |
| `03_Deep_Learning_vs_imputeTS.ipynb` | Implement, train, and compare BiGRU, 1D U-Net, SAITS-inspired and R baselines |
| `03b_Refresh_Trained_Checkpoints.ipynb` | Reevaluate newer checkpoints without retraining |
| `04_Residual_BiGRU.ipynb` | Train correction model using spline-filled initial trajectories |
| `04b_OpenSim_Baseline_Comparison.ipynb` | Compare an approximate OpenSim-derived rigid-body geometry method |
| `05_Final_Test_Evaluation.ipynb` | Evaluate previously trained models on a held-out test *subset* |
| `06_BiGRU_Fine_Tuning.ipynb` | Continue updating pretrained BiGRU weights; compare before and after |

## Run locally (Windows / VS Code)

1. Prepare a Python environment (use a version supported by PyTorch and Gradio on your computer) and install dependencies: `python -m pip install -r requirements.txt`.
2. Obtain the **original dataset under its own terms** and keep it outside this GitHub checkout. **The path finder supports the Windows layout used in this course:**

   ```text
   Deep Learning/
   ├── Project/Data_v3/                      # original data and prior experiment outputs
   │   └── phase2_outputs/
   └── Deep_Learning_Final_Project/
       └── deep-learning-marker-reconstruction/  # this GitHub repo
   ```

   Both `Data_v3` and `phase2_outputs` are auto-detected from sibling/parent folders. If your layout differs, set `DATA_V3_DIR` and/or `PHASE2_OUTPUT_DIR` explicitly. The raw motion-capture data, participant information, and owner's `.osim` model are **not included** in the repository.
3. **Check paths first:** run `python check_paths.py` from the repository folder. `Raw Data_v3` is needed only for notebooks 01/02; `Phase 2 output` plus the trained checkpoints is needed for the Gradio demo.

   For the exact Windows folder layout above, no absolute path needs to be embedded in Python/Notebooks. If the auto-detector does not find data, set this in the **same PowerShell session**:

   ```powershell
   $env:DATA_V3_DIR = "C:\Users\Jirat\OneDrive\Desktop\MU\Y1Term1\Deep Learning\Project\Data_v3"
   $env:PHASE2_OUTPUT_DIR = "C:\Users\Jirat\OneDrive\Desktop\MU\Y1Term1\Deep Learning\Project\Data_v3\phase2_outputs"
   # Only if your R installation is not auto-detected:
   $env:RSCRIPT_EXE = "C:\Program Files\R\R-4.6.2\bin\Rscript.exe"
   ```

   Run notebook 01 and 02 to create `Data_v3/phase2_outputs` **only if these outputs do not already exist**. If needed, set the environment variable `PHASE2_OUTPUT_DIR` to the actual folder containing `window_manifest.csv`, `normalization_stats.npz`, and `trial_arrays`.
4. Run training notebook 03 to generate checkpoint files (`best_BiGRU.pt`, etc.) and its benchmark outputs. If using the native-R baselines, install **R** and the R package `imputeTS`; put the `.R` runners next to the notebooks and make sure `Rscript` is discoverable, or set `RSCRIPT_EXE`.
5. Fine-tune using notebook 06. Trained files are intentionally excluded from GitHub by `.gitignore`.
6. Start the demo after the saved Phase 2 data and the Phase 3/6 BiGRU checkpoints exist:

   ```bash
   python check_paths.py
   python 7_Gradio_App.py --check
   python 7_Gradio_App.py
   ```

   Open `http://127.0.0.1:7860`. Tabs: **Validation Demo** (known validation examples) and **Upload & Predict** (a new compatible `.trc` recording with real gaps; select original/fine-tuned BiGRU or Python linear baseline). Uploads require 39 matching marker names, 120 Hz and at least 120 frames. Predictions are offline and can use frames after an occlusion.

### Optional OpenSim geometry baseline

Supply the licensed `2392_2024_model.osim` file via `P7_OSIM_PATH` or the command-line argument `--osim-path`. It is automatically discovered from the usual sibling `Project/Data_v3/04_ code_and_model_data` location when present. The implemented method uses same-body rigid transformations and fallbacks; it is **not** a replacement for a full OpenSim Inverse Kinematics pipeline.

## Data and model availability / reproducibility

This repository distributes **project source code only**. Raw `.trc/.c3d` recordings, participant-level CSV/XLSX metadata, original `.osim` files, checkpoints (`.pt`), cached arrays, and per-subject outputs are excluded until redistribution rights and privacy are checked. Existing checkpoints must be generated locally or separately shared with permission. Notebooks in the repository have had execution outputs removed to avoid embedding filesystem paths and participant-specific traces; they are **not a claim of fresh reruns**. Reproducibility also depends on matching the original preprocessing settings and frozen validation masks. See source cells for configuration.

## Notes

- `SAITS-inspired` denotes a compact attention model, **not** a full faithful implementation of the original SAITS paper.
- The `.osim` marker positions are anatomical references; reported OpenSim rigid errors must not be described as the dataset author's published algorithm performance.
- Python linear and native R imputeTS Spline are **statistical baselines**, not deep-learning models.
- No commercial or clinical use is implied. Check the original dataset/software licenses before publishing its data or models.
