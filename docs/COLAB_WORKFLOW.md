# AeroTwin — Google Colab Workflow & Local Handoff Guide

> **Branch:** `SAHIL`  
> **Compute Environment:** Google Colab Free (T4 GPU when available, automatic CPU fallback)  
> **Physics Scope:** 2D Transient Heat Conduction PINN

---

## 1. Initial Colab Setup & GPU Selection

1. Open [Google Colab](https://colab.research.google.com/) and upload or open `notebooks/01_AeroTwin_Environment_Setup.ipynb` directly from GitHub (`DhryXpert/AeroTwin-Physics_Informed_Neural_Networks`, branch `SAHIL`).
2. **Select GPU (if available):** In Colab's top menu, click **Runtime → Change runtime type → T4 GPU → Save**.
   - *Note:* Colab Free does not guarantee GPU availability at all times. Every AeroTwin notebook automatically falls back to CPU (`compute_device()`) with conservative defaults.
3. Run Notebook 01 cells top-to-bottom. It keeps Colab's preinstalled PyTorch version, sets `DDE_BACKEND=pytorch`, clones/checks out the `SAHIL` branch, and installs only missing lightweight packages.

---

## 2. Storage Modes A, B, and C

AeroTwin's `StorageManager` (`scientific-ml/src/aerotwin/storage/storage_manager.py`) supports three persistence modes with automatic fallback:

| Mode | Trigger Condition | Storage Root |
| :--- | :--- | :--- |
| **Mode A (Drive Mount)** | `drive.mount("/content/drive")` succeeds | `/content/drive/MyDrive/AeroTwin/` |
| **Mode B (Drive API)** | Legitimate Google Drive API credentials exist | Drive folder `AeroTwin` + local staging cache |
| **Mode C (Local + ZIP)** | Drive Mount and Drive API are unavailable | `/content/AeroTwin_Artifacts/` |

### Directory Structure (Identical in Mode A & Mode C)
```text
AeroTwin/ (or AeroTwin_Artifacts/)
├── datasets/       (raw/, processed/, synthetic/)
├── checkpoints/    (latest/, best/, archived/)
├── experiments/    (registry_index.json, *_backup.zip)
├── logs/           (training_history.csv)
├── plots/          (heatmaps, loss curves)
├── validation/     (validation_metrics.json)
└── exports/        (model/, metadata/, inference_samples/)
```

---

## 3. Authentication & Mode C ZIP Backup / Restore

- **Explicit Drive Mount:** In Notebook 01, set `ATTEMPT_DRIVE_MOUNT = True` only when you want to trigger the Google Drive OAuth prompt.
- **If Drive Authentication Fails:** Do not re-run `drive.mount` in a loop. Leave `ATTEMPT_DRIVE_MOUNT = False` and continue in **Mode C**.
- **Manual Download (End of Session):**
  1. Run Notebook 07 (`07_AeroTwin_Model_Export.ipynb`), which calls `storage.create_zip_backup()` and `storage.download_in_colab(zip_path)`.
  2. Save the downloaded `*_backup.zip` to your computer.
  3. Manually upload the ZIP to `MyDrive/AeroTwin/` in Google Drive via your browser if desired.
- **Restoring a ZIP in a New Colab Session:**
  Upload the ZIP file to `/content/` in Colab's file sidebar, then run:
  ```python
  from aerotwin.storage import StorageManager
  storage = StorageManager()
  restored = storage.restore_zip_backup("/content/pinn_2d_heat_colab_backup.zip")
  print(f"Restored {len(restored)} files.")
  ```

---

## 4. Notebook Execution Order

1. `01_AeroTwin_Environment_Setup.ipynb` — Hardware, branch `SAHIL`, DeepXDE backend, storage diagnostics.
2. `02_AeroTwin_Heat_Equation_Baseline.ipynb` — 2D analytical solution, explicit FDM stability ($\frac{\alpha \Delta t}{\Delta x^2} \le \frac{1}{4}$), baseline metrics.
3. `03_AeroTwin_PINN_Architecture.ipynb` — `HeatPINN2D`, normalization, autodiff derivatives & unit test.
4. `04_AeroTwin_PINN_Training.ipynb` — Collocation/IC/BC/sensor losses, periodic checkpointing, `resume_training()` verification.
5. `05_AeroTwin_Model_Validation.ipynb` — Analytical vs. FDM vs. PINN error metrics and heatmaps.
6. `06_AeroTwin_Inverse_Discovery.ipynb` — Trainable conductivity $\hat{k}$ discovery and identifiability analysis.
7. `07_AeroTwin_Model_Export.ipynb` — Export 7 inference files, create ZIP backup, and test `AeroTwinInferenceEngine`.

---

## 5. Checkpoint Recovery & Local FastAPI Handoff

Every checkpoint saved via `save_checkpoint()` includes `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `epoch`, `best_loss`, `history`, `seed`, `model_config`, `training_config`, `physics_params`, and `normalization`, and restores across CPU/GPU using `map_location=DEVICE`.

To serve an exported bundle (`exports/model/`) locally with FastAPI:
```python
from aerotwin.inference import create_inference_app
app = create_inference_app("./artifacts/AeroTwin_Artifacts/exports/model")
```
Run with `uvicorn`, then point the React + Three.js frontend (`frontend/`) to `/api/v1/inference/predict`.
