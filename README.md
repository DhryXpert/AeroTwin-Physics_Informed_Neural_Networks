# AeroTwin — Physics-Informed Neural Networks (PINNs)

A 4-week Scientific ML & Digital Twin project predicting transient 3D temperature $T(x, y, z, t)$ across a turbine blade, recovering unknown thermal conductivity $k$ from sparse sensor readings, and visualizing heat propagation in React + Three.js + Plotly.

> **Scope Note:** Models 3D transient heat conduction with convective/cooled boundary conditions (matching the weekly rubric in `Docs/PROJECT-1-2.pdf`); Navier-Stokes coupling is a stretch goal.

## Quick Start

1. **Colab Training:** Open `notebooks/00_colab_bootstrap.ipynb` on a Colab GPU runtime (`DDE_BACKEND=pytorch`).
2. **Local Frontend:**
   ```bash
   cd web
   npm install
   npm run dev
   ```
