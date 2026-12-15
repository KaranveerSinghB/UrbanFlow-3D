# UrbanFlow-3D: Reduced-Order Urban Microclimate & Inverse Design Workbench

**A fast, physics-constrained 3D Eulerian-Lagrangian reduced-order model (ROM) for urban boundary layer aerodynamics, porous vegetated canopy physics, ensemble uncertainty quantification, hybrid ML residual closure, and inverse urban resilience optimization.**

---

## Overview

High-fidelity Computational Fluid Dynamics (Large Eddy Simulation / RANS) requires hours to days on HPC clusters to resolve urban airflows, making it impractical for interactive urban design, real-time emergency dispersion modeling, or multi-scenario climate adaptation. 

**UrbanFlow-3D** bridges this speed-versus-accuracy gap by coupling a **3D mass-consistent diagnostic wind solver** (executing in ~15–40 ms per solve) with **Lagrangian stochastic dispersion**, **3D porous canopy drag/evapotranspiration**, **Latin-Hypercube Uncertainty Quantification (UQ)**, **Leave-One-Station-Out (LOSO) cross-validated Ridge-RBF residual closure**, and **submodular / Pareto inverse optimization**.

### Key Research Capabilities
1. **3D Mass-Consistent Eulerian ABL Solver & Urban Heat Island (UHI) Coupling**
   - Initializes with the logarithmic Atmospheric Boundary Layer (ABL) profile and applies Röckle/QUIC-URB empirical stagnation, rooftop shear, and cavity/street-canyon wake parameterizations.
   - Enforces $\nabla \cdot \mathbf{u} = 0$ via iterative Gauss-Seidel Successive Over-Relaxation (SOR) projection with real-time RMS divergence telemetry.
   - Models solar insolation, surface albedo, and vertical buoyant plumes ($\Delta T$).
2. **3D Porous Vegetated Canopy Physics**
   - Parameterizes urban tree corridors as 3D porous media defined by Leaf Area Density $a(z)$ and drag coefficient $C_d$, coupling a semi-implicit quadratic momentum sink $-\frac{1}{2} C_d a(z) \vert{}\mathbf{u}\vert{}\mathbf{u}$, canopy turbulence production, and localized evaporative cooling.
3. **Wind-Tunnel Benchmark Validation & Hybrid Physics+ML Closure**
   - Evaluates solver predictions against **CEDVAL A1-1** (isolated building) and **CEDVAL B1-1** (3×3 building array) wind-tunnel datasets using Chang & Hanna (2004) acceptance criteria (`FAC2`, `FB`, `RMSE`, `NMSE`, Pearson `R`).
   - Trains an in-browser Ridge-regularized Radial Basis Function (RBF) residual closure $\Delta u(x/H, z/H)$ evaluated strictly via **5-fold Leave-One-Station-Out (LOSO) Cross-Validation** and **cross-geometry transfer** ($A1\text{-}1 \rightarrow B1\text{-}1$).
4. **Ensemble Uncertainty Quantification (UQ) & 24-Hour Diurnal Forcing**
   - Runs a 36-member Latin-Hypercube Monte Carlo ensemble perturbing $U_{\text{ref}}$, wind direction, roughness length $z_0$, and albedo to compute 95% confidence bounds and Tornado sensitivity rankings.
   - Fetches live 24-hour meteorological data via Open-Meteo using GeoJSON WGS84 centroids to map **Lawson Pedestrian Wind Comfort** and thermal stress hours.
5. **Inverse Urban Design & Submodular Sensor Optimization**
   - **Mitigation Optimizer & Pareto Frontier:** Places budgeted 3D porous canopies via physics-in-the-loop greedy search and sweeps trade-off weights $\alpha$ to map the **Pedestrian Cooling ($-\Delta T$) vs. Ventilation Penalty ($-\Delta \vert{}U\vert{}$)** Pareto frontier.
   - **Optimal Air-Quality Sensor Network:** Sweeps an 8-direction wind rose to construct downwind plume-stagnation risk maps and selects optimal $(x, y, z)$ sensor coordinates via greedy submodular maximization.

---

## System Architecture

```text
+-----------------------------------------------------------------------------+
|                        INPUTS & BOUNDARY CONDITIONS                         |
|  * Real OSM GeoJSON Footprints (WGS84 -> Local Cartesian m) & Building H    |
|  * Built-in Wind-Tunnel Benchmarks (CEDVAL A1-1 / B1-1) & MIT/Kendall Sq.   |
|  * Live 24-Hr Open-Meteo Forcing (U_ref, Wind Dir, T_air, Solar Flux)       |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|                3D EULERIAN-LAGRANGIAN REDUCED-ORDER SOLVER                  |
|  1. Empirical ABL + Rockle/QUIC-URB Wake Initialization                     |
|  2. 3D Porous Canopy Drag & Evaporative Cooling Coupling (LAD, Cd)          |
|  3. Hybrid Ridge-RBF Residual Closure Injection (LOSO Cross-Validated)      |
|  4. Gauss-Seidel SOR Mass-Conservation Projection (div(u) -> 0)             |
|  5. Lagrangian Langevin Stochastic Particle Dispersion (3,500 particles)    |
+--------------------------------------+--------------------------------------+
                                       |
            +--------------------------+--------------------------+
            |                          |                          |
            v                          v                          v
+-----------------------+  +-----------------------+  +-----------------------+
|  VERIFICATION & UQ    |  |   INVERSE DESIGN      |  |  PUBLICATION EXPORTS  |
| * Physics Invariants  |  | * Canopy Mitigation & |  | * Validation CSV      |
| * Grid Convergence    |  |   Cooling/Vent Pareto |  | * LaTeX booktabs      |
| * 36-Run LHS UQ &     |  | * 8-Wind-Rose Sensor  |  | * 3D PNG Snapshots    |
|   Tornado Sensitivity |  |   Submodular Network  |  | * Repro JSON Manifest |
+-----------------------+  +-----------------------+  +-----------------------+
```

---

## Governing Equations

1. **Inflow Atmospheric Boundary Layer (ABL):**
   $$U(z) = \frac{u_*}{\kappa} \ln\left(\frac{z + z_0}{z_0}\right), \quad u_* = \frac{\kappa U_{\text{ref}}}{\ln\left((z_{\text{ref}} + z_0)/z_0\right)}$$

2. **Porous Canopy Momentum Sink & Mass Conservation:**
   $$\mathbf{f}_{\text{canopy}} = -\frac{1}{2} C_d a(z) \vert{}\mathbf{u}\vert{}\mathbf{u}, \qquad \nabla \cdot \mathbf{u} = 0 \implies \nabla^2 \phi = \frac{1}{\Delta t} \nabla \cdot \mathbf{u}^*, \quad \mathbf{u}^{n+1} = \mathbf{u}^* - \Delta t \nabla \phi$$

3. **Hybrid Physics + ML Residual Closure:**
   $$\mathbf{u}_{\text{hybrid}}(\mathbf{x}) = \mathbf{u}_{\text{ROM}}(\mathbf{x}) + \hat{r}_{\text{RBF}}\!\left(\frac{x - x_b}{H}, \frac{z}{H}\right)$$
   where $\hat{r}_{\text{RBF}}$ is regularized via Ridge regression ($\lambda I$) and evaluated via Leave-One-Station-Out cross-validation to prevent spatial data leakage.

4. **Lagrangian Stochastic Dispersion:**
   $$d\mathbf{X}_p = \left(\mathbf{u}(\mathbf{X}_p) + w_b \hat{\mathbf{k}}\right) dt + \sqrt{2 K_t} \, d\mathbf{W}_t$$

---

## Validation & Verification Summary

Built-in automated verification and validation suites confirm physical consistency and benchmark performance against the University of Hamburg **CEDVAL** wind-tunnel dataset (Chang & Hanna 2004 criteria: $\text{FAC2} > 0.50$, $\vert{}\text{FB}\vert{} < 0.30$):

| Verification / Validation Test | Target Criterion | Status |
| :--- | :--- | :--- |
| **Mass Conservation Invariant** | $\text{RMS}(\nabla \cdot \mathbf{u}) < 0.05\text{ s}^{-1}$ | Verified |
| **Empty-Domain Log-Law Exactness** | $\text{RMSE} < 0.02\text{ m/s}$ vs. analytical $U(z)$ | Verified |
| **Rotational Invariance ($0^\circ$ vs. $90^\circ$)** | Symmetric centerline velocity error $< 1\%$ | Verified |
| **Porous Canopy Drag Monotonicity** | Downwind wake velocity strictly decreases with LAD | Verified |
| **CEDVAL A1-1 Wind-Tunnel Validation** | $\text{FAC2} > 0.50$, $\vert{}\text{FB}\vert{} < 0.30$ | Passed |

---

## Repository Structure

```text
.
├── index.html                  # Self-contained WebGL / Three.js + Solver Workbench
├── benchmarks/                 # Sample OSM GeoJSONs, validation CSVs, & JSON manifests
├── paper/                      # LaTeX technical report source & compiled PDF
└── README.md                   # Project documentation
```

---


### Reproducing Paper Results
1. Select a domain preset (**CEDVAL A1-1**, **CEDVAL B1-1**, **MIT / Kendall Square**, or upload a custom `.geojson` file).
2. Navigate to **Val / ML** to run the wind-tunnel benchmark comparison, 5-fold **LOSO Cross-Validation**, and **A1→B1 Cross-Geometry Transfer**.
3. Navigate to **UQ / Sens** to execute the 36-member Latin-Hypercube ensemble and generate 95% confidence bounds.
4. Navigate to **Optimize** to run the **Mitigation Canopy Optimizer**, generate the **Cooling vs. Ventilation Pareto Frontier**, or compute the **8-Wind-Rose Optimal Sensor Network**.
5. Navigate to **Verify** to run the **Automated Physics Verification Suite**, execute the **Grid-Convergence Study**, and export the **Validation CSV**, **LaTeX `booktabs` table**, **3D PNG Snapshot**, and **Reproducibility JSON Manifest**.

---

## References
- Chang, J. C., & Hanna, S. R. (2004). *Air quality model performance evaluation*. Meteorology and Atmospheric Physics, 87(1–3), 167–196.
- Leitl, B., & Schatzmann, M. (2010). *CEDVAL at Hamburg University: Wind tunnel dataset for validation of microscale dispersion models*.
- Pardyjak, E. R., & Brown, M. J. (2003). *QUIC-URB v. 1.1: Theory and User's Guide*. Los Alamos National Laboratory, LA-UR-07-3181.
- Röckle, R. (1990). *Bestimmung der Strömungsverhältnisse im Bereich komplexer Bebauungsstrukturen*. Ph.D. Thesis, TU Darmstadt.
