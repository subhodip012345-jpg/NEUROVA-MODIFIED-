# Neurova — Before vs. After ML & Planetary Collision Physics/Animation Audit

> **Scope & Read-Only Data Integrity**:
> - **Repository State**: Original commit `2ab6eff` (`Initial project upload`); **zero commits pushed/created**.
> - **Primary Dataset ([data/collisions.csv](file:///c:/Users/ASUS/Downloads/doomsday%20hackathon/Neurova/data/collisions.csv))**: Completely unmodified (`40,000` rows, SHA-256 `5E1D538C20E07A71F716919FCD38BF76798218EDFF717154BBFBC7BF194F2352`).
> - **Physics Engine ([src/physics.py](file:///c:/Users/ASUS/Downloads/doomsday%20hackathon/Neurova/src/physics.py))**: Completely unmodified (`src/audit_compare.py` documents literature gaps without altering data labels or physical solver equations).
> - **Reproducible Suite**: Run `.\.venv\Scripts\python.exe src\audit_compare.py` and `.\.venv\Scripts\python.exe -m pytest -v`.

---

## Executive Summary

| Benchmark Dimension | Before (`HEAD` Baseline) | After (Upgraded Hierarchical) | Ground Truth / Ceiling | Net Impact |
|---|---|---|---|---|
| **Architecture** | `Gradient Boosting (tuned)` (`HistGradientBoostingClassifier` + unconditional `HistGradientBoostingRegressor`) | `Hierarchical Regime-Conditional (HGB+MLP)` + Conformal P10/P90 + Physical L1 Reconciliation | Monte Carlo Bayes (2,048 draws) & Nominal Physics | Regime-specialized routing + calibrated UQ |
| **Held-Out Accuracy (`n = 8,000`)** | `92.28%` | **`92.43%`** | `92.48%` (2048-MC Bayes) / `92.36%` (Nominal) | **`+0.15 pts`** (95% BS CI `[-0.12, +0.42]`, McNemar `67` vs `55`, `p = 0.3193`; closes ~75% of remaining Bayes gap) |
| **Agreement w/ Deterministic Bayes Argmax** | `98.44%` (`98.23%` Macro Prec) | **`99.49%`** (**`99.48%`** Macro Prec) | `100.00%` | **`+1.05 pts`** accuracy / **`+1.25 pts`** macro precision |
| **Macro Precision / Macro F1 (`8,000` test)** | `91.16%` / `91.38%` | **`91.36%`** / **`91.51%`** | `91.38%` / `91.56%` (Bayes) | **`+0.20 pts`** Precision / **`+0.13 pts`** F1 |
| **Log-Loss / 10-bin ECE / Brier Score** | `0.1778` / `0.0064` / `0.1097` | **`0.1717`** / **`0.0040`** / **`0.1063`** | `0.1704` / `0.0031` / `0.1054` | **Statistically significant** Log-Loss `-0.0060` (95% CI `[-0.0087, -0.0034]`); **-37.5% ECE** |
| **Remnant Mass $R^2$ / MAE** | `0.9823` / `2.74 pts` | `0.9816` / **`2.52 pts`** | `0.9836` / `2.53 pts` | **Statistically significant** MAE **`-0.22 pts`** (95% CI `[-0.253, -0.183]`) matching Bayes ceiling |
| **80% Interval Coverage (`[P10, P90]`)** | `None` (no UQ) | **`80.69%`** (`81.40%` in HR trans, width `8.36 pts`) | `80.00%` nominal target | Split-conformal empirical coverage within `+0.69 pts` of target |
| **Non-HR Physical Contradictions (`40k` / `8k`)** | `995` (**`2.49%`**) / `196` (`2.45%`) | **`0` (`0.00%`)** / **`0` (`0.00%`)** | `0` (`0.00%`) | Eliminated all class vs remnant threshold contradictions |
| **UI Preset 05 (`Icy dwarf-planet`)** | `Perfect Merger` (`49.22%`) — **WRONG** | **`Hit-and-Run` (`57.46%`)** — **CORRECT** | `Hit-and-Run` (`58.55%` Bayes) | Fixes high-visibility Preset failure near `v/v_esc = 1.43` |
| **Knife-Edge Grazing Probe (`b = b_crit ± 0.002`)** | `94.29%` acc / `94.30%` prec / `3.71 pts` MAE | **`98.57%`** acc / **`98.56%`** prec / **`2.26 pts`** MAE | Bayes Optimal (512-MC) | **`+4.29 pts`** boundary accuracy, **`-1.45 pts`** MAE |

---

## 1. Held-Out Test Split Evaluation (`n = 8,000`, Stratified Seed `42`)

### 1.1 Per-Class Precision, Recall, F1 & One-vs-Rest Accuracy

| Outcome Class | Support | Before Prec (%) | After Prec (%) | Δ Prec (95% BS CI) | Before Rec (%) | After Rec (%) | Before F1 (%) | After F1 (%) | Before OvR Acc (%) | After OvR Acc (%) | Bayes OvR Acc (%) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Perfect Merger** | `1,221` | `79.80%` | **`80.55%`** | **`+0.75 pts`** `[-0.14, +1.67]` | `84.44%` | `83.78%` | `82.05%` | **`82.14%`** | `94.36%` | **`94.44%`** | `94.43%` |
| **Partial Erosion** | `2,621` | `90.83%` | `90.59%` | `-0.24 pts` `[-0.72, +0.22]` | `89.16%` | **`89.62%`** | `89.99%` | **`90.10%`** | `93.50%` | **`93.55%`** | `93.59%` |
| **Catastrophic Disruption** | `1,901` | `96.09%` | **`96.45%`** | **`+0.35 pts`** `[-0.05, +0.78]` | `95.69%` | `95.69%` | `95.89%` | **`96.07%`** | `98.05%` | **`98.14%`** | `98.20%` |
| **Hit-and-Run** | `2,257` | `97.90%` | `97.87%` | `-0.03 pts` `[-0.29, +0.22]` | `97.25%` | **`97.61%`** | `97.58%` | **`97.74%`** | `98.64%` | **`98.73%`** | `98.74%` |
| **Macro Average** | `8,000` | `91.16%` | **`91.36%`** | **`+0.21 pts`** | `91.64%` | **`91.67%`** | `91.38%` | **`91.51%`** (`[-0.17, +0.44]`) | — | — | `91.56%` F1 |
| **Weighted Average** | `8,000` | `92.39%` | **`92.50%`** | **`+0.11 pts`** | `92.28%` | **`92.43%`** | `92.32%` | **`92.46%`** | **`92.28%` Acc** | **`92.43%` Acc** | `92.48%` Acc |

### 1.2 Side-by-Side `4 × 4` Confusion Matrices (`n = 8,000`)

**Before (`HEAD: Gradient Boosting (tuned)`)**:

| True \ Predicted | Perfect Merger | Partial Erosion | Catastrophic Disruption | Hit-and-Run |
|---|---:|---:|---:|---:|
| **Perfect Merger (1,221)** | **`1,031`** (`84.4%`) | `152` | `0` | `38` |
| **Partial Erosion (2,621)** | `203` | **`2,337`** (`89.2%`) | `73` | `8` |
| **Catastrophic Disruption (1,901)** | `0` | `81` | **`1,819`** (`95.7%`) | `1` |
| **Hit-and-Run (2,257)** | `58` | `3` | `1` | **`2,195`** (`97.3%`) |

**After (`Hierarchical Regime-Conditional (HGB+MLP)`)**:

| True \ Predicted | Perfect Merger | Partial Erosion | Catastrophic Disruption | Hit-and-Run |
|---|---:|---:|---:|---:|
| **Perfect Merger (1,221)** | **`1,023`** (`83.8%`) | `158` | `0` | `40` |
| **Partial Erosion (2,621)** | `197` | **`2,349`** (`89.6%`) | `67` | `8` |
| **Catastrophic Disruption (1,901)** | `0` | `82` | **`1,819`** (`95.7%`) | **`0`** |
| **Hit-and-Run (2,257)** | **`50`** | `4` | **`0`** | **`2,203`** (`97.6%`) |

*Key confusion shift*: `Hit-and-Run → Perfect Merger` false mergers dropped **`58 → 50`**, `Partial Erosion → Catastrophic Disruption` errors dropped **`73 → 67`**, and cross-boundary `Catastrophic ↔ Hit-and-Run` leaks went from `1 + 1 = 2` to **`0 + 0 = 0`**.

---

## 2. All 5 UI Presets vs. 20,000-MC Bayes & Nominal Physics

| Preset | Regime Inputs (`M_t, γ, ρ_t, ρ_p, v, θ`) | Nominal Physics | 20k-MC Bayes Argmax (Prob) | Before Prediction (Prob / Remnant) | After Prediction (Prob / Remnant / `[P10, P90]`) | Verdict |
|---|---|---|---|---|---|---|
| **Preset 01**: Moon-forming giant impact | `0.9 M_E, 0.12, 5200, 4500, 10 km/s, 45°` | `Perfect Merger` (`98.33%`) | `Perfect Merger` (`88.87%`, mean `97.75%`) | `Perfect Merger` (`92.79%`, `97.42%`) | **`Perfect Merger`** (`89.51%`, **`98.36%`**, `[95.16%, 100.00%]`) | Both correct (graze-and-merge at `v/v_esc = 1.09`) |
| **Preset 02**: Gentle accretion | `1.0 M_E, 0.05, 3500, 3500, 12 km/s, 30°` | `Perfect Merger` (`96.16%`) | `Perfect Merger` (`66.71%`, mean `96.04%`) | `Perfect Merger` (`59.63%`, `95.82%`) | **`Perfect Merger`** (`71.27%`, `95.76%`, `[93.16%, 99.34%]`) | After calibration matches `66.7%` true uncertainty |
| **Preset 03**: Grazing hit-and-run | `0.8 M_E, 0.30, 5000, 5000, 14 km/s, 58°` | `Hit-and-Run` (`76.56%`) | `Hit-and-Run` (`84.65%`, mean `79.92%`) | `Hit-and-Run` (`86.90%`, `80.02%`) | **`Hit-and-Run`** (`86.43%`, **`76.32%`**, `[76.23%, 97.84%]`) | Both match; bimodal Bayes mean covered inside `[P10, P90]` |
| **Preset 04**: Head-on catastrophe | `0.5 M_E, 0.80, 3000, 3000, 30 km/s, 5°` | `Catastrophic Disruption` (`4.81%`) | `Catastrophic Disruption` (`100.0%`, mean `4.98%`) | `Catastrophic Disruption` (`99.98%`, `5.20%`) | **`Catastrophic Disruption`** (`99.99%`, **`4.96%`**, `[2.16%, 10.09%]`) | After remnant error only `0.02 pts` vs Bayes mean |
| **Preset 05**: Icy dwarf-planet impact | `0.0022 M_E, 0.12, 1900, 1700, 1.5 km/s, 45°` | `Hit-and-Run` (`88.34%`) | `Hit-and-Run` (`58.55%`, mean `92.17%`) | **`Perfect Merger` (`49.22%`, `93.25%`) — WRONG** | **`Hit-and-Run`** (`57.46%`, **`88.64%`**, `[88.41%, 99.59%]`) — **FIXED** | Critical Preset bug eliminated |

---

## 3. Scenario Slice & Out-of-Distribution Matrix

### 3.1 Held-Out Test Split Physical Slices (`n = 8,000`)

| Scenario Slice | `n` | Before Acc (%) | After Acc (%) | Δ Acc | Bayes Ceiling (%) | Before W-Prec / F1 (%) | After W-Prec / F1 (%) | Before MAE → After MAE (pts) | After 80% Cov |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| **Head-On (`θ ≤ 15°`)** | `1,874` | `91.94%` | **`92.26%`** | **`+0.32`** | `92.16%` | `92.01%` / `89.77%` | **`92.30%`** / **`90.21%`** | `3.20 → 3.17` | `79.40%` |
| **Sub-Critical Oblique (`b ≤ b_crit, θ > 15°`)** | `3,485` | `90.44%` | **`90.47%`** | `+0.03` | `90.62%` | `90.56%` / `66.84%` | `90.53%` / `66.78%` | `3.33 → 3.29` | `79.94%` |
| **Grazing Sub-HR (`b > b_crit, v/v_esc < 1.15`)** | `168` | `89.29%` | `88.69%` | `-0.60` | `88.69%` | `88.07%` / `38.83%` | `87.60%` / `35.24%` | `1.76 →` **`1.29`** | `86.31%` |
| **HR Transition Zone (`1.15 ≤ v/v_esc ≤ 1.65`)** | `414` | `72.71%` | **`73.91%`** | **`+1.21`** | `74.15%` | `72.50%` / `61.88%` | **`73.53%`** / **`64.66%`** | `5.44 →` **`4.17`** | **`81.40%`** |
| **Grazing Normal HR (`v/v_esc > 1.65, Q/Q* ≤ 1.8`)** | `1,960` | `99.85%` | **`99.90%`** | `+0.05` | `99.90%` | `99.80%` / `33.31%` | **`99.80%`** / **`33.32%`** | `0.88 →` **`0.42`** | `82.14%` |
| **Grazing Hyper-Energetic (`b > b_crit, Q/Q* > 1.8`)** | `99` | `100.00%` | `100.00%` | `0.00` | `100.00%` | `100.00%` / `100.00%` | `100.00%` / `100.00%` | `0.54 →` **`0.13`** | `89.90%` |
| **Equal-Mass (`γ ≥ 0.80`)** | `370` | `95.14%` | **`95.41%`** | **`+0.27`** | `95.95%` | `95.41%` / `92.77%` | **`95.95%`** / `91.72%` | `3.52 →` **`2.70`** | `77.57%` |
| **Small Impactor (`γ ≤ 0.05`)** | `2,763` | `89.21%` | **`89.50%`** | **`+0.29`** | `89.61%` | `89.40%` / `90.06%` | **`89.61%`** / **`90.33%`** | `2.47 →` **`2.37`** | `83.35%` |
| **Dwarf Bodies (`M_t < 0.01 M_E`)** | `2,123` | `92.56%` | `92.32%` | `-0.24` | `92.18%` | `92.69%` / `91.44%` | `92.46%` / `91.19%` | `2.65 →` **`2.40`** | `79.84%` |
| **Terrestrial (`0.1 ≤ M_t ≤ 2.0 M_E`)** | `2,884` | `91.71%` | `91.68%` | `-0.03` | `91.96%` | `91.82%` / `90.99%` | `91.76%` / `90.92%` | `2.81 →` **`2.61`** | `80.65%` |
| **Super-Earths (`2.0 < M_t ≤ 5.0 M_E`)** | `817` | `93.02%` | **`94.00%`** | **`+0.98`** | `94.00%` | `93.20%` / `92.46%` | **`94.12%`** / **`93.39%`** | `2.77 →` **`2.48`** | `80.78%` |
| **Low-Energy Boundary (`Q/Q* < 0.085`)** | `2,508` | `90.27%` | **`90.43%`** | **`+0.16`** | `90.47%` | `91.43%` / `62.65%` | `85.34%`* / `61.93%` | `1.59 →` **`1.22`** | `86.40%` |
| **Mixed Composition (`|ρ_t - ρ_p| ≥ 1500`)** | `4,708` | `92.20%` | **`92.44%`** | **`+0.23`** | `92.50%` | `92.29%` / `91.25%` | **`92.49%`** / **`91.49%`** | `2.79 →` **`2.55`** | `80.69%` |

*\*Note on `Low-Energy Boundary (Q/Q* < 0.085)`*: Weighted-F1 (`87.66% → 87.69%`), Accuracy (`90.27% → 90.43%`), and Remnant MAE (`1.59 → 1.22 pts`) all improved. Weighted-Precision drops mechanically (`91.43% → 85.34%`) only because After predicts `0` rows as `Partial Erosion` inside the `rem ≥ 0.95` zone (preventing class/remnant contradictions), yielding `0.0` precision via `zero_division=0` against ~8% stochastic noise flips (`727` CSV rows where noise pushed `frac < 0.95`). Similarly, in `Grazing Sub-HR`, After matches the exact Bayes Optimal ceiling (`88.69%`), whereas Before accidentally matched 1 single noisy label flip (`1 / 168`).

### 3.2 Out-of-Distribution & Knife-Edge Boundary Stress Probes (512-MC Bayes Truth)

| Stress Probe | `N` | Before Acc vs Bayes (%) | After Acc vs Bayes (%) | Δ Acc | Before → After W-Prec (%) | Before → After MAE (pts) | Before → After Contradictions | After `[P10, P90]` Captures Bayes Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Knife-Edge `b = b_crit ± 0.002`** | `280` | `94.29%` | **`98.57%`** | **`+4.29`** | `94.30% →` **`98.56%`** | `3.71 →` **`2.26`** | `3.21% →` **`0.00%`** | `98.57%` |
| **Untrained Density Gaps `(2000,2500)` & `(4500,5000)`** | `600` | `98.67%` | **`99.50%`** | **`+0.83`** | `98.75% →` **`99.51%`** | `0.81 → 0.82` | `2.50% →` **`0.00%`** | `93.83%` |
| **OOD Super-Earths (`5.0–10.0 M_earth`)** | `500` | `99.00%` | **`99.80%`** | **`+0.80`** | `99.20% →` **`99.80%`** | `0.94 →` **`0.89`** | `2.40% →` **`0.00%`** | `94.40%` |
| **OOD Hypervelocity (`10 < v/v_esc ≤ 197`, ≤ 150 km/s)** | `500` | `100.00%` | `100.00%` | `0.00` | `100.00% → 100.00%` | `0.81 →` **`0.28`** | `0.00% → 0.00%` | `92.00%` |

---

## 4. Operational Trade-Offs

| Resource Metric | Before (`HEAD`) | After (Upgraded) | Practical Impact |
|---|---:|---:|---|
| **Serialized Bundle Size** | `659.8 KB` (`675,624` B) | `8,694.0 KB` (`8,902,615` B) | `13.2×` larger due to regime-split regressors, 7 conformal quantile models, & HGB+MLP HR classifier |
| **Cold Load Time** | `201.8 ms` | `1,098.3 ms` | One-time startup penalty (~1.1s at Waitress WSGI launch) |
| **Single Prediction Latency** | `16.6 ms` | `129.7 ms` | Sub-150ms interactive slider latency |
| **1,408-pt Phase-Space Grid Latency** | `92.8 ms` | `884.2 ms` | Still `<1s` for interactive phase-space heatmap updates |

---

## 5. Scenario-by-Scenario Collision Physics Audit (`src/physics.py` & `src/data_generator.py`)

### 5.1 Verified Analytic Physics Foundation (Matching Textbook / Leinhardt & Stewart 2012)
1. **Mass-Volume Radius (`body_radius`)**: $R = \left(\frac{3M}{4\pi\rho}\right)^{1/3}$ strictly preserves $\frac{4}{3}\pi R^3 \rho \equiv M$ (`rel < 1e-12`).
2. **Mutual Surface Escape Velocity (`collision_quantities`)**: $v_{\text{esc}} = \sqrt{2 G (M_t + M_p) / (R_t + R_p)}$.
3. **Grazing Criterion & Interacting Spherical Cap**: $b = \sin\theta$, $b_{\text{crit}} = R_t / (R_t + R_p)$, spherical cap overlap $\alpha = (3 R_p \ell^2 - \ell^3)/(4 R_p^3)$ for $\ell = (R_t + R_p)(1-b) < 2 R_p$ clamped to $[10^{-6}, 1.0]$, and reduced interacting mass $\mu_\alpha = \alpha M_p M_t / (\alpha M_p + M_t)$.
4. **Universal Disruption Scaling (`q_star`, `remnant_fraction`)**: Velocity-independent gravitational binding scaling $Q^*_{RD} = c^* \frac{4}{5}\pi \rho_1 G R_{c1}^2 (\mu/\mu_\alpha)^{2 - 1.5\bar{\mu}}$ with $\bar{\mu}=0.36$, quadratic specific impact energy $Q_R \propto v^2$, and continuous piecewise remnant decay `1 - 0.5q` → `0.5 - 0.4(q-1)/0.8` → `0.1(q/1.8)^(-1.5)`.

### 5.2 Five Documented Astrophysical Discrepancies (Preserved Intentionally to Protect `data/collisions.csv`)

1. **Constant Hit-and-Run Velocity Threshold (`HR_VELOCITY_NOMINAL = 1.4`) vs. Genda et al. (2012)**:
   - `src/physics.py:23` uses a constant boundary $v / v_{\text{esc}} > 1.4$ whenever $b > b_{\text{crit}}$, invariant to mass ratio $\gamma$ and impact angle $\theta$.
   - In SPH simulations by **Genda, Kokubo & Ida (2012, ApJ 744, 137)**, the critical velocity $v_{\text{cr}}/v_{\text{esc}}$ depends strongly on normalized mass asymmetry $\Gamma = (M_t - M_p)/(M_t + M_p)$ and impact angle factor $\Theta = 1 - \sin\theta$ (`(2.43, -0.0408, 1.86, 1.08, 2.5)` fit coefficients), rising sharply toward shallow grazing angles ($\theta \approx 35^\circ$–$45^\circ$) and falling closer to `~1.04–1.10` near tangential grazing ($\theta \to 90^\circ$).
2. **Super-Catastrophic Hit-and-Run Erosion Clamp (`552 / 11,287` = `4.89%` of HR rows)**:
   - `src/physics.py:103` sets `hr_frac = target_mass_fraction * (1 - 0.25 * min(q_ratio, 1.0))`.
   - Across `data/collisions.csv`, **`552` `Hit-and-Run` rows (`4.89%`)** have $Q_R/Q^*_{RD} > 1.8$ (reaching up to **`10.59×`** disruption threshold!). Because `q_ratio` is clamped at `1.0`, every hypervelocity grazing impact is guaranteed **$\ge 75\%$ target retention** (`min total remnant = 0.3751`), whereas real **Leinhardt & Stewart (2012, ApJ 745, 79)** SPH impacts classify high-$Q_R$ grazing encounters as erosive/super-catastrophic rather than intact hit-and-run.
3. **Uncompressed Constant-Density Super-Earth Radii (`body_radius`)**:
   - Scaling $R \propto M^{1/3}$ ignores self-gravity core/mantle compression (`Valencia et al. 2006 / Zeng et al. 2016` $R \propto M^{0.27}$ rocky scaling). At bulk density `5,514 kg/m³`:
     - **`1.0 M_earth`**: `R = 1.000 R_E` (`6,370.7 km`), `v_esc(γ=0.1) = 9.70 km/s` (`0.0%` delta).
     - **`5.0 M_earth`**: `R = 1.710 R_E` vs `1.544 R_E` (**`+10.73%` radius overestimate**), lowering `v_esc` from `~17.45 km/s` to `16.58 km/s`.
     - **`10.0 M_earth` (UI OOD limit)**: `R = 2.154 R_E` vs `1.862 R_E` (**`+15.70%` radius overestimate**), lowering `v_esc` from `~22.47 km/s` to `20.89 km/s`.
4. **Simplified Interior & Thermal Physics**:
   - Uses fixed `C_STAR_NOMINAL = 1.9` (`c_star ~ 1.9 * lognormal(0, 0.15)`), omits projectile remnant survivability tracking, core/mantle iron-silicate differentiation, shock vaporization mass loss at `> 50 km/s`, and pre-impact planetary spin angular momentum.
5. **Disjoint Training Density Bands & Synthetic Circularity**:
   - `data/collisions.csv` has **`0` rows** in both `(2000, 2500)` and `(4500, 5000) kg/m³` (`0 / 40,000` for both target and projectile), while engineered features pass exact deterministic `collision_quantities` equations (`v/v_esc`, `b/b_crit`, `log10(Q_R/Q*_RD)`) into an ML surrogate trained on perturbed outputs of the same formula—meaning ML learns the inverse boundary smoothing of the generator rather than new empirical SPH hydrodynamics.

---

## 6. Frontend Animation Kinematics & Visual Parity Audit ([static/app.js](file:///c:/Users/ASUS/Downloads/doomsday%20hackathon/Neurova/static/app.js))

Executed directly against `static/app.js` helper functions (`PRESETS`, `resampleByPhysicalTime`, `findConicBoundaryPhi`, `computeRemnantRadiusPx`, `computeOrbitPoints`) in Node v22.16.0:

| Scenario / Check | Mathematical Law / Geometry Verified | Observed Verification Result |
|---|---|---|
| **Keplerian Approach Hyperbola** (`computeOrbitPoints`) | Exact dimensionless two-body orbit $p_{\text{norm}} = 2 u^2 \sin^2\theta$, $e = \sqrt{1 + 4(u^2-1)u^2\sin^2\theta}$ | Matches gravitational energy + angular momentum hyperbola exactly |
| **Grazing Hit-and-Run Exit** (`324`-case sweep) | Periapsis anchored at contact ($\phi = \theta$, $r = R_t + R_p$), $u_{\text{out}} = \max(1.12, u(0.55 + 0.45\sin\theta))$, $e_{\text{out}} = 2 u_{\text{out}}^2 - 1$ | **`324 / 324` cases**: `0` dips, `0` body overlaps, `0` non-finite clips, min separation ratio `1.0000` |
| **3D Mixed-Density Remnant Conservation** | `computeRemnantRadiusPx` scales `M_lr/M_tot` using $\rho_t, \rho_p, \gamma$ rather than geometric $R_t^3 + R_p^3$ alone | For `Rt=40, ρ_t=7800, ρ_p=800, γ=0.5`: `R_rem(1.0) = 72.1765 px` (`≡ (Rt³+Rp³)^(1/3)`), `R_rem(0.5) = 36.3424 px` (density-weighted cube ratio `0.12766`) |
| **All 5 UI Presets Geometry** | Contact tangency & coordinate finiteness across approach (`96` pts) & exit (`64` pts) | All `5 / 5` presets: `contactSepRatio = 1.000000`, `allFinite = true` |
| **Extreme Boundaries (`0°`, `90°`, `150 km/s`)** | Head-on radial fallback (`sin θ < 1e-3`), tangential asymptotic root finder, hypervelocity asymptotes | `headOnMaxY = 0`, `tangentialFinite = true`, `hyperFinite = true` |

---

## 7. Automated Test Verification Status

- [tests/test_physics_scenarios.py](file:///c:/Users/ASUS/Downloads/doomsday%20hackathon/Neurova/tests/test_physics_scenarios.py): **`11 / 11` passed** (`body_radius` identity, `0°`/`90°` bounds, $Q_R \propto v^2$ velocity monotonicity, piecewise remnant continuity at `q = 0.10 / 1.0 / 1.8 / 3.0`, all `5` UI presets nominal + After model parity, `0` non-HR contradictions across `100` stress samples up to `10 M_E`, `9000 kg/m³`, `150 km/s`, and documented physics discrepancy invariants).
- `node --check static/app.js`: **`exit 0` (`syntax OK`)**.
