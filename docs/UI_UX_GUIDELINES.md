# AeroTwin — UI/UX Design Guidelines

> **Project:** AeroTwin (Physics-Informed Neural Network Digital Twin)  
> **Design Direction:** High-Precision Aerospace Engineering SaaS Dashboard  
> **Status:** Design Specification (Planning Phase)

---

## 1. Design Philosophy

AeroTwin's interface is engineered for aerospace thermal analysts, simulation engineers, and scientific ML researchers. It prioritizes **visual clarity, quantitative legibility, calm contrast, and engineering trust**.

### Strictly Avoid
- Generic dark-mode neon "AI dashboard" tropes.
- Excessive multi-stop gradients or glowing borders.
- Heavy glassmorphism (`backdrop-blur` overlays that reduce text contrast over scientific plots).
- Neon accents (cyan, magenta, electric purple).
- Unnecessary decorative animations (pulsing orbs, floating particles, gratuitous transitions).

### Core Aesthetic Principles
- **Warm Technical Paper + Precision Forest Accents:** A warm cream canvas (`#F7F6EF`) paired with crisp white cards (`#FFFFFF`), muted sage borders (`#DEE4D9`), and authoritative forest/primary greens (`#173D2D`, `#245C43`) creates a calm, glare-free analytical workspace suitable for long simulation sessions.
- **Data-First Hierarchy:** Every view leads with operational status, physical units ($\text{K}$ / $^\circ\text{C}$, $\text{W/(m}\cdot\text{K)}$, $\text{s}$), and residual/error metrics.
- **Purposeful Motion Only:** Transitions are limited to crisp $150\text{ms}$ hover/focus states and smooth 3D camera or time-series playback updates.

---

## 2. Color Palette & Design Tokens

### 2.1 Core Theme Tokens

| Token Name | Hex Value | Usage |
| :--- | :--- | :--- |
| `--bg-primary` | `#F7F6EF` | Main application canvas / page background (warm cream) |
| `--bg-secondary` | `#EFEEE4` | Sidebar surface, table header bands, secondary wells, input tracks |
| `--surface-card` | `#FFFFFF` | Primary cards, modals, inspector panels, chart containers |
| `--brand-primary` | `#245C43` | Primary buttons, active navigation indicators, primary data series |
| `--brand-forest` | `#173D2D` | High-emphasis headers, active button hover, dark badge anchors |
| `--brand-sage` | `#A8BCA5` | Secondary chart lines, subtle active tags, slider tracks |
| `--brand-soft` | `#E4EDE2` | Active sidebar pill background, success/nominal badge fills, callout tint |
| `--accent-lime` | `#B7CF83` | Highlight markers, secondary positive deltas, active progress fill |
| `--text-main` | `#202C25` | Headings, KPI figures, primary body copy, axis labels |
| `--text-muted` | `#788379` | Captions, metadata timestamps, secondary table columns, axis ticks |
| `--border-subtle` | `#DEE4D9` | 1px card borders, table dividers, panel separators |

### 2.2 Semantic & Scientific Colormap Tokens
While UI chrome strictly adheres to the cream/green system, **physical temperature fields** require perceptually uniform scientific colormaps so engineers do not misread thermal gradients:
- **Status Semantics (UI Badges):**
  - *Converged / Nominal:* Text `#173D2D`, Fill `#E4EDE2`, Border `#A8BCA5`
  - *Training / Running:* Text `#245C43`, Fill `#E4EDE2`, Border `#B7CF83`
  - *Warning / High Residual:* Text `#7A4B12`, Fill `#FDF3E3`, Border `#E7C896`
  - *Failed / Critical Over-Temp:* Text `#8B2626`, Fill `#FBEAEA`, Border `#E2B3B3`
- **Thermal Field Colormaps (2D/3D Plots):** Default to `Inferno` or `Cividis`/`Thermal` inside plot viewports with an explicit colorbar legend in Kelvin ($\text{K}$) or Celsius ($^\circ\text{C}$), isolated cleanly inside `#FFFFFF` plot frames.

---

## 3. Typography & Spacing

### 3.1 Typography
- **Primary UI Font:** `'Inter', -apple-system, BlinkMacSystemFont, sans-serif` — clean, neutral, legible at dense table sizes.
- **Technical / Numeric Font:** `'JetBrains Mono', 'IBM Plex Mono', monospace` with `font-variant-numeric: tabular-nums` for all KPI values, temperatures, loss values ($1.42 \times 10^{-4}$), coordinates, and timestamps.

| Scale | Size / Line Height | Weight | Usage |
| :--- | :--- | :--- | :--- |
| Page Title | `22px / 28px` | `600` | Top header view title (`#202C25`) |
| Section Title | `16px / 22px` | `600` | Card & panel headers |
| KPI Figure | `28px / 34px` | `600` | Monospace tabular numeric readouts |
| Body / Table | `14px / 20px` | `400` / `500` | Controls, descriptions, data rows |
| Micro / Metadata | `12px / 16px` | `500` | Units, axis labels, badges (`#788379`) |

### 3.2 Spacing & Elevation
- **Base Grid:** `4px` base unit (`8px`, `12px`, `16px`, `24px`, `32px`).
- **Card Padding:** `20px` (`p-5`) for KPI and chart cards; `16px` (`p-4`) for compact inspector panels.
- **Card Radius & Border:** `10px` (`rounded-[10px]`), `1px solid #DEE4D9`, minimal flat elevation (`box-shadow: 0 1px 2px rgba(32, 44, 37, 0.04)`). No heavy drop shadows.

---

## 4. Application Shell & Navigation Architecture

### 4.1 Global Shell Layout
1. **Left Sidebar (`248px` fixed on desktop, collapsible to `64px` icon rail or drawer on tablet/mobile):**
   - Surface `#EFEEE4` with right border `1px solid #DEE4D9`.
   - Brand header: `AeroTwin` wordmark + subtle geometric airfoil emblem in `#173D2D`.
   - Grouped navigation links (active item uses `#E4EDE2` background, `#173D2D` semibold text, and a `3px` left accent bar in `#245C43`):
     - *Workspace:* Overview Dashboard, Digital Twin Studio, Simulation Workspace
     - *SciML & Data:* PINN Model Laboratory, Dataset Explorer, Sensor Monitoring
     - *Analysis:* Analytics & Benchmarking, Model Training History
     - *System:* Settings
2. **Top Navigation Bar (`56px` height, `#FFFFFF` surface, `1px solid #DEE4D9` bottom border):**
   - **Project Selector Dropdown:** Switch active project (e.g., `HP-Turbine-Stage1-2D`) with instant workspace scoping.
   - **Global Status Pill:** Active backend/training indicator (e.g., `Idle` or `Training Run #14 · Epoch 4,200/10,000`).
   - **Quick Actions:** `+ New Simulation` primary CTA (`#245C43` fill, `#FFFFFF` text) and Unit Toggle (`K` / `°C`).

---

## 5. Required Application Views (9 Pages)

### 5.1 Overview Dashboard
- **Purpose:** Single-glance engineering health and recent activity summary for the active project.
- **Required Modules:**
  - **Temperature KPI Cards (4-column grid):** Peak Blade Temperature ($T_{\max}$), Mean Temperature ($T_{\text{mean}}$), Max Thermal Gradient ($|\nabla T|_{\max}$), and Predicted vs. Baseline Relative $L_2$ Error.
  - **Simulation & Model Training Status Strip:** Active run progress bar (`#245C43` on `#EFEEE4`), current optimizer phase (`Adam` / `L-BFGS`), and elapsed time.
  - **Physics Residual Indicators:** Compact cards showing $\mathcal{L}_{\text{PDE}}$, $\mathcal{L}_{\text{BC}}$, $\mathcal{L}_{\text{IC}}$, and $\mathcal{L}_{\text{data}}$ with trend badges.
  - **Interactive Turbine Preview + Distribution Chart:** Split 7/5 layout featuring a live interactive 3D/2D turbine thermal preview on the left and a Temperature Distribution / Radial Profile chart on the right.
  - **Recent Simulation History Table:** Last 5–8 simulations and training runs with status, $T_{\max}$, error metric, and one-click `Open in Studio`.

### 5.2 Digital Twin Studio
- **Purpose:** Primary 3D/2D spatial-temporal inspection environment.
- **Layout:** Full-height workspace with collapsible left layer panel (geometry opacity, wireframe, sensor pins, cross-section slice plane) and right telemetry inspector.
- **Interactive Turbine Visualization:** Three.js / React Three Fiber canvas on a neutral `#EFEEE4` or subtle `#F7F6EF` studio backdrop, supporting orbit/pan/zoom, hover temperature probe tooltips, and synced **Time-Series Playback Bar** at the bottom (Play/Pause, frame step, scrubber $t_0 \rightarrow t_{\max}$, speed `0.5x` / `1x` / `2x`).

### 5.3 Simulation Workspace
- **Purpose:** Form-driven engineering setup for defining boundary conditions, material properties, domain geometry, and launching either a numerical baseline or PINN simulation.
- **Features:** Geometry preview canvas highlighting active boundary edges (leading edge, trailing edge, pressure side, suction side, cooling channels), validated numeric inputs with units, and preset scenario templates (Transient Heating, Sparse Sensor Assimilation, Inverse $k$ Discovery).

### 5.4 PINN Model Laboratory
- **Purpose:** SciML configuration and live training diagnostics.
- **Features:** Architecture builder (MLP / Fourier-Feature MLP, layer widths, activation `tanh`/`sin`/`gelu`), collocation sampling controls, loss weight sliders ($\lambda_{\text{pde}}, \lambda_{\text{bc}}, \lambda_{\text{ic}}, \lambda_{\text{data}}$), inverse parameter toggle (enable trainable $\hat{k}$), and live multi-series log-scale loss chart + $\hat{k}$ convergence plot.

### 5.5 Dataset Explorer
- **Purpose:** Manage, upload, inspect, and validate thermal and sensor datasets.
- **Features:** Upload dropzone (`.csv`, `.parquet`, `.npz`), dataset provenance tags (`Experimental`, `CFD-Generated`, `Synthetic`), schema validation checklist, summary statistics cards, and scatter/histogram preview of coordinate and temperature coverage.

### 5.6 Sensor Monitoring
- **Purpose:** Inspect physical/virtual thermocouple and pyrometer streams mapped onto the blade.
- **Features:** Spatial sensor layout diagram, time-series overlay comparing measured $T_{\text{sensor}}(t)$ vs. PINN $\hat{T}(\mathbf{x}_s, t)$, residual error band chart, and anomaly/drift threshold indicators.

### 5.7 Analytics & Benchmarking
- **Purpose:** Rigorous scientific comparison across models and against numerical baselines.
- **Features:** Multi-run comparison selector, error distribution heatmap ($|\hat{T} - T_{\text{ref}}|$), parity scatter plot ($\hat{T}$ vs. $T_{\text{ref}}$), bar charts of Relative $L_2$, RMSE, $L_\infty$, and inference latency speedup vs. FDM/FEM baseline.

### 5.8 Model Training History
- **Purpose:** Auditable registry of all historical training runs, checkpoints, and hyperparameters.
- **Features:** Filterable/sortable table (model type, scenario, status, epochs, final PDE loss, inverse $\hat{k}$, checkpoint size), run detail drawer with full hyperparameter JSON diff, and checkpoint download/activation actions.

### 5.9 Settings
- **Purpose:** Workspace, compute, and system configuration.
- **Features:** Default temperature units (`K` / `°C`), compute device status (`CPU` / `CUDA`), database & artifact storage diagnostics (read-only path/connection health), API base URL / polling interval, and user profile/role display.

---

## 6. Chart Styling & Component Standards

### 6.1 Chart Styling Rules (Recharts & Plotly)
- **Canvas & Gridlines:** Pure `#FFFFFF` chart card background; subtle horizontal dashed gridlines in `#DEE4D9`; zero heavy outer chart borders.
- **Series Palette:**
  1. Primary Model / PINN Prediction: `#245C43` (solid, `2px`)
  2. Numerical Baseline / Ground Truth: `#202C25` (dashed `4 4`, `1.75px`)
  3. Sensor Observations: `#173D2D` scatter markers with `#B7CF83` fill
  4. Secondary / Previous Run: `#A8BCA5` (`1.5px`)
  5. Loss Components (log-scale): `#245C43` (Total), `#173D2D` (PDE), `#6B8E78` (BC/IC), `#B7CF83` (Data)
- **Tooltips:** Crisp `#FFFFFF` background, `1px solid #DEE4D9`, monospace tabular numbers, explicit units.

### 6.2 Reusable Core Components
- `KpiMetricCard`: Label (`12px` muted), large monospace value, unit badge, and optional delta pill (`#E4EDE2` / `#173D2D`).
- `ResidualIndicatorPill`: Compact indicator displaying residual exponent (e.g., `PDE 3.4e-5`) with nominal/warning threshold styling.
- `TimePlaybackControl`: Accessible slider + transport buttons with keyboard support (`Space` play/pause, `←`/`→` step).
- `DataTable`: Sticky `#EFEEE4` header, `44px` comfortable row height, `#F7F6EF` hover state, monospace numeric columns.

---

## 7. Responsive Behavior & Accessibility

- **Desktop (`>= 1280px`):** Full expanded sidebar (`248px`), 4-column KPI grids, side-by-side 3D studio + inspector panels.
- **Laptop / Small Desktop (`1024px – 1279px`):** Collapsible icon sidebar (`64px`), 2x2 KPI grids, tabbed inspector drawers in Digital Twin Studio.
- **Tablet / Mobile (`< 1024px`):** Slide-over navigation drawer, single-column stacked cards, horizontal scroll wrapper on wide benchmark tables, touch-friendly playback controls (`44px` minimum hit targets).
- **Contrast & Accessibility:** All text/background combinations (`#202C25` on `#F7F6EF` / `#FFFFFF`, `#FFFFFF` on `#245C43`) maintain WCAG AA ($\ge 4.5:1$) contrast ratios; interactive controls include visible `#245C43` focus rings.
