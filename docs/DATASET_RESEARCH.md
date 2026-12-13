# AeroTwin — Dataset Research & Sourcing Strategy

> **Project:** AeroTwin (Physics-Informed Neural Network Digital Twin)  
> **Scope:** Public Dataset Survey across Hugging Face, Kaggle, NASA Open Data, Zenodo, UCI, and SciML Repositories  
> **Verification Policy:** All dataset names, URLs, formats, and licenses below were verified via live web search during the planning phase. Unconfirmed sizes or metadata are explicitly marked as *Verify at source* rather than guessed.

---

## 1. Taxonomy of Data Needs for AeroTwin

Because no single public open-access dataset provides continuous 2D/3D internal turbine blade transient conduction fields paired with sparse thermocouples and ground-truth material conductivity $k$, AeroTwin separates datasets by physical category:

1. **Experimental Turbine Cascade & Aero-Thermal Data:** Real wind-tunnel/rig measurements on turbine vanes/blades (highest realism, sparse/surface measurements).
2. **Engine / Turbine Sensor Time-Series:** Real or simulated multi-sensor temporal logs for sensor monitoring & anomaly/drift pipelines.
3. **CFD / PDE Simulation Benchmarks:** High-resolution numerical PDE grids for SciML model benchmarking.
4. **Synthetic / Numerical Baseline Data (Generated In-House):** Exact 2D transient heat conduction fields produced by AeroTwin's own verified SciPy/NumPy FDM solver (crucial for Scenario 1–3 ground-truth $L_2$ and inverse $\hat{k}$ validation).

---

## 2. Candidate Public Datasets Evaluated

### 2.1 Experimental Turbine Blade / Cascade Heat-Transfer Datasets

#### 1. LS 94 - Film Cooled High Pressure Turbine Cascade - Test Case Database
- **Source Platform:** Zenodo (von Karman Institute for Fluid Dynamics)
- **Original Source URL:** `https://zenodo.org/records/18932994` (DOI: `https://doi.org/10.5281/zenodo.18932994`)
- **Data Category:** **Real Experimental Data**
- **Download Method:** Direct download via Zenodo web page or Zenodo REST API / `zenodo_get`.
- **File Format:** Experimental test-case archive (structured ASCII/CSV measurement tables and geometry coordinates; exact file extensions verify at Zenodo record).
- **Available Variables:** Blade/vane exact geometrical coordinates, aerodynamic pressure/flow measurements, heat-transfer measurement results (with and without film cooling), inlet turbulence characterization, coolant feeding circuit parameters.
- **Dataset Size:** Verify at Zenodo record (`18932994`).
- **License:** Open-access experimental database hosted on Zenodo (verify exact CC/open license badge on record page before redistribution).
- **Relevance to AeroTwin:** **Very High.** Provides authentic high-pressure turbine airfoil geometry and surface heat-transfer boundary data to parameterize realistic AeroTwin blade cross-sections and Robin/flux BCs.
- **Limitations:** Surface/cascade aerodynamic & convective heat-transfer measurements rather than internal solid transient 2D conduction time-series; requires pairing with solid conduction solver for internal $T(x, y, t)$ ground truth.

#### 2. SPLEEN - High Speed Turbine Cascade – Test Case Database
- **Source Platform:** Zenodo (von Karman Institute for Fluid Dynamics)
- **Original Source URL:** Search Zenodo for `"SPLEEN - High Speed Turbine Cascade"` (von Karman Institute repository).
- **Data Category:** **Real Experimental Data**
- **Download Method:** Zenodo web download / API.
- **File Format:** Experimental measurement tables & documentation (verify exact format on Zenodo).
- **Available Variables:** Pressure, temperature, flow angles, Mach numbers, and unsteady aerodynamic behavior across low-pressure turbine cascade operating conditions.
- **Dataset Size:** Verify at source.
- **License:** Open access on Zenodo (verify exact record license).
- **Relevance to AeroTwin:** **Medium.** Useful for boundary gas temperature/pressure context on low-pressure turbine blades.
- **Limitations:** Focused on unsteady aerodynamics in low-pressure turbine cascades rather than solid blade heat conduction.

---

### 2.2 PDE & Scientific ML Simulation Datasets

#### 3. PDEBench (DaRUS / GitHub)
- **Source Platform:** DaRUS (University of Stuttgart) & GitHub (`pdebench/PDEBench`)
- **Original Source URL:** `https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/darus-2986` (`https://doi.org/10.18419/darus-2986`) and `https://github.com/pdebench/PDEBench`
- **Data Category:** **Numerical / PDE Simulation Data**
- **Download Method:** Python `pyDaRUS` (`Dataset.from_dataverse_doi('doi:10.18419/darus-2986')`) or selective HDF5 file download from DaRUS.
- **File Format:** HDF5 (`.h5`), array convention `[batch, t, x_1, ..., x_d, v]`.
- **Available Variables:** Time-dependent spatial fields for diffusion-reaction, diffusion-sorption, Darcy flow, Burgers', advection, and compressible Navier-Stokes equations.
- **Dataset Size:** Modular per-PDE HDF5 files (e.g., individual subsets ~7.7–8.2 GB; full collection tens to ~100 GB; selective download supported).
- **License:** **CC BY 4.0** (datasets) / **MIT License** (solver and baseline code).
- **Relevance to AeroTwin:** **High (Benchmarking).** Ideal standardized benchmark for validating AeroTwin's DeepXDE/PyTorch training loop, PDE residual logging, and diffusion-style operator accuracy before moving to custom blade geometries.
- **Limitations:** Canonical rectangular/periodic domains rather than aerospace turbine blade geometries.

#### 4. `nick-leland/heat1d-pde-dataset`
- **Source Platform:** Hugging Face Datasets
- **Original Source URL:** `https://huggingface.co/datasets/nick-leland/heat1d-pde-dataset`
- **Data Category:** **Numerical / Finite-Difference Simulation Data**
- **Download Method:** `datasets.load_dataset("nick-leland/heat1d-pde-dataset")` or `huggingface_hub` CLI.
- **File Format:** HDF5 (`.h5`).
- **Available Variables:** Finite-difference thermal states, initial/final temperature distributions, environmental temperatures, thermal diffusivity ($\alpha$), cooling coefficients, elapsed time.
- **Dataset Size:** ~51 GB (full dataset; streaming/partial subset recommended for local dev).
- **License:** Verify license metadata on the Hugging Face dataset card.
- **Relevance to AeroTwin:** **Medium-High.** Directly models the heat equation with diffusivity $\alpha$ and cooling coefficients—useful for rapid prototyping of inverse $\alpha$ / $k$ estimation pipelines.
- **Limitations:** 1D spatial domain only; 51 GB full size requires streaming or subsetting for local laptops.

#### 5. AirfRANS
- **Source Platform:** GitHub (`Extrality/airfrans_lib`, `Extrality/AirfRANS`)
- **Original Source URL:** `https://github.com/Extrality/airfrans_lib`
- **Data Category:** **CFD-Generated Data** (2D incompressible RANS simulations)
- **Download Method:** `pip install airfrans` and Python loader API.
- **File Format:** Python/PyTorch-Geometric-compatible simulation arrays via `airfrans` package.
- **Available Variables:** 2D airfoil geometry coordinates, velocity fields, pressure, turbulent viscosity around subsonic airfoils.
- **Dataset Size:** Verify via `airfrans` download (multi-GB).
- **License:** **ODbL-1.0** (dataset) / **MIT License** (library code).
- **Relevance to AeroTwin:** **Medium.** Useful reference for 2D airfoil geometry handling and external aerodynamic boundary profiles, and relevant to future 3D/2D Navier-Stokes extensions.
- **Limitations:** Incompressible isothermal RANS aerodynamics—does not include solid blade heat conduction or temperature fields.

#### 6. The Well (Polymathic AI)
- **Source Platform:** GitHub (`PolymathicAI/the_well`) / Polymathic AI
- **Original Source URL:** `https://github.com/PolymathicAI/the_well`
- **Data Category:** **Numerical Simulation Data**
- **Download Method:** `the_well` Python package / streaming HDF5 loaders.
- **File Format:** Self-documenting HDF5 (`.h5`).
- **Available Variables:** Diverse spatiotemporal physical simulations on uniform grids.
- **Dataset Size:** ~15 TB total across all subsets (selective subset download required).
- **License:** Open scientific research terms (verify per-subset license in repo).
- **Relevance to AeroTwin:** **Low-Medium.** Overkill in scale for MVP, better suited for post-MVP foundation-model scaling.
- **Limitations:** Very large storage footprint; mostly general physics rather than turbine solid conduction.

---

### 2.3 Turbine & Engine Temperature Sensor Time-Series Datasets

#### 7. NASA C-MAPSS Turbofan Engine Degradation Simulation (`FD001`–`FD004`)
- **Source Platform:** NASA Open Data Portal / NASA Ames Prognostics Center of Excellence (PCoE), widely mirrored on Kaggle
- **Original Source URL:** `https://data.nasa.gov` (search `C-MAPSS` / `Turbofan Engine Degradation Simulation Data Set`)
- **Data Category:** **Simulator-Generated Time-Series Sensor Data** (thermodynamic cycle simulation, not 2D spatial PDE fields)
- **Download Method:** Direct download (`CMAPSSData.zip`) from NASA Open Data / Kaggle CLI.
- **File Format:** Space-separated plain text (`.txt`, no headers; 26 columns).
- **Available Variables:** Engine unit ID, flight cycle, 3 operational settings (altitude, Mach, throttle resolver angle), and 21 sensor measurements including total temperatures at fan inlet, LPC outlet, HPC outlet, and LPT outlet (`T2`, `T24`, `T30`, `T50`), pressures, and speeds.
- **Dataset Size:** Compact (~12 MB compressed archive; verify exact byte size on download).
- **License:** U.S. Government / NASA Open Data public release (no license restrictions; citation of Saxena et al., 2008 requested).
- **Relevance to AeroTwin:** **High (for Sensor Monitoring UI & Time-Series Pipeline).** Compact, clean, aerospace-authentic turbine temperature sensor time series for testing AeroTwin's Sensor Monitoring view, ingestion schema, and drift/anomaly logic.
- **Limitations:** 0D/1D station-level thermodynamic cycle sensors (no 2D/3D spatial $(x, y)$ blade coordinates).

#### 8. Gas Turbine CO and NOx Emission Data Set (UCI ID: 551)
- **Source Platform:** UCI Machine Learning Repository (mirrored on Kaggle)
- **Original Source URL:** `https://archive.ics.uci.edu/dataset/551/gas+turbine+co+and+nox+emission+data+set`
- **Data Category:** **Real Experimental / Industrial Sensor Data**
- **Download Method:** `pip install ucimlrepo` (`fetch_ucirepo(id=551)`) or direct CSV/ZIP download.
- **File Format:** CSV.
- **Available Variables:** 36,733 hourly-aggregated instances of 11 sensor measurements from an industrial gas turbine: Ambient Temperature (AT), Ambient Pressure (AP), Ambient Humidity (AH), AFDP, GTEP, **Turbine Inlet Temperature (TIT)**, **Turbine After Temperature (TAT)**, CDP, TEY, CO, and NOx.
- **Dataset Size:** Small CSV (~few MB; 36,733 rows).
- **License:** **CC BY 4.0**.
- **Relevance to AeroTwin:** **Medium-High.** Provides real industrial Turbine Inlet/After Temperatures (TIT/TAT) to supply realistic gas-path boundary temperature $T_{\infty,\text{gas}}(t)$ profiles in Scenario 1 & 2.
- **Limitations:** Single-point plant-level telemetry; lacks spatial blade coordinates $(x, y)$.

#### 9. Condition Based Maintenance of Naval Propulsion Plants (UCI ID: 316)
- **Source Platform:** UCI Machine Learning Repository
- **Original Source URL:** `https://archive.ics.uci.edu/dataset/316/condition+based+maintenance+of+naval+propulsion+plants`
- **Data Category:** **Numerical Simulator Sensor Data** (CODLAG gas turbine plant)
- **Download Method:** Direct download / `ucimlrepo` (`id=316`).
- **File Format:** Space-separated `.txt` / CSV.
- **Available Variables:** 16–26 attributes including Gas Turbine shaft torque, HP Turbine exit temperature ($T_{48}$), compressor temperatures/pressures, fuel flow, and turbine/compressor decay coefficients ($k_{Mt}, k_{Mc}$).
- **Dataset Size:** Compact (~few MB).
- **License:** Verify on UCI repository page.
- **Relevance to AeroTwin:** **Medium.** Useful secondary time-series dataset with turbine decay state labels.
- **Limitations:** System-level thermodynamic variables only; no spatial blade temperature field.

#### 10. Kaggle Gas Turbine & Turboshaft Datasets
- **Examples:** *Gas Turbine Engine Fault Detection Dataset* (`CC0: Public Domain`), *Helicopter Turboshaft Detection Dataset* (`CC0: Public Domain`).
- **Source Platform:** Kaggle (`https://www.kaggle.com/datasets`)
- **Data Category:** **Simulated / Telemetry Tabular Sensor Data**
- **Download Method:** `kaggle datasets download` CLI.
- **File Format:** CSV.
- **Available Variables:** Turbine Inlet Temperature ($^\circ\text{C}$), Exhaust Gas Temperature ($^\circ\text{C}$), Oil Temperature ($^\circ\text{C}$), RPM, torque, fault tags.
- **License:** `CC0: Public Domain` (for the two noted fault-detection datasets; verify individual dataset pages).
- **Relevance to AeroTwin:** **Low-Medium.** Helpful only for lightweight tabular sensor UI tests; less authoritative than NASA C-MAPSS or VKI LS-94.

---

## 3. Material Thermal Property References (For Constants & Priors)

Public tabular downloads for high-temperature aerospace alloys (e.g., Inconel 718, CMSX-4, Thermal Barrier Coatings) are typically distributed as handbook/literature curves rather than large ML datasets:
- **Recommended MVP Practice:** Store a versioned, curated JSON/CSV material library in `datasets/materials/` derived from open engineering standards/NIST/NASA technical reports (e.g., nominal Inconel 718: $\rho \approx 8190\text{ kg/m}^3$, $c_p \approx 435\text{ J/(kg}\cdot\text{K)}$, $k \approx 11.4\text{ W/(m}\cdot\text{K)}$ at room temperature, clearly cited with source reference when added).

---

## 4. Final Dataset Recommendations for AeroTwin

Because AeroTwin requires **both** spatial 2D heat-transfer ground truth (for PDE/PINN validation) and **realistic aerospace boundary/sensor context**, we recommend the following pairing:

### Primary Dataset Strategy: **VKI LS 94 Turbine Cascade Database (Experimental Geometry & Heat Transfer) + In-House Verified 2D FDM Heat Solver**
- **Primary External Dataset:** **LS 94 - Film Cooled High Pressure Turbine Cascade** (`https://zenodo.org/records/18932994`)
- **Why Primary:**
  1. It is genuine, peer-reviewed aerospace experimental data on an actual high-pressure turbine airfoil (`LS-94`), providing exact blade coordinates and real surface heat-transfer measurements.
  2. Combining the real `LS-94` airfoil cross-section geometry and experimental convective heat-transfer distributions with AeroTwin's deterministic 2D Finite Difference / Finite Element baseline solver produces **physically grounded, reproducible 2D transient internal conduction datasets** $T(x, y, t)$ with known ground-truth $k$ for Scenarios 1, 2, and 3.

### Fallback / Parallel Benchmark Dataset: **NASA C-MAPSS (`FD001`) + PDEBench Diffusion Subset**
- **Fallback Pair:**
  1. **PDEBench (DaRUS `doi:10.18419/darus-2986`, `CC BY 4.0`)** — specifically the 2D diffusion-reaction / heat-like HDF5 subset for rapid, zero-geometry-setup verification of PINN training convergence and `L2` error calculation.
  2. **NASA C-MAPSS (`FD001`)** — compact (~12 MB), reliable, non-gated aerospace turbine temperature time-series for exercising the `Dataset Explorer` and `Sensor Monitoring` ingestion workflows if Zenodo record parsing requires additional preprocessing.
