# Design System: Neurova — Dark Scientific Editorial

**System ID:** `NV-DS-01`
**Application:** Neurova Planetary Collision Predictor
**Source Tokens:** [`static/tokens.css`](static/tokens.css)
**Live Reference:** `/design-system`

---

## 1. Visual Theme & Atmosphere

Neurova follows a **Dark Scientific Editorial** design language inspired by archival planetary observatory plates, mission telemetry logs, and precision astrodynamics instrumentation.

- **Mood:** Analytical, austere, high-legibility, observational.
- **Surface Philosophy:** Deep obsidian-slate backdrops (`#0A100F`) paired with muted evergreen instrument panels (`#16251E`). Contrast is achieved through luminance separation and crisp `1px` structural hairline borders rather than drop shadows, glassmorphism, or rounded floating cards.
- **Illumination Restraint:** Phosphor sage-green (`#9DBD87`) signals active orbital tracks, verified model metrics, and primary controls with restrained intensity—never diffuse neon bloom. Warning amber (`#D3A16B`) is reserved strictly for physical boundary alerts, extrapolation notices, and energetic thresholds.
- **Motion Discipline:** Subtle transitions (`120ms–180ms` cubic-bezier) on state shifts and bar updates only. Zero idle loops, pulsing indicators, or decorative animations; respects `prefers-reduced-motion`.

---

## 2. Color Palette & Functional Roles

| Descriptive Name | Hex / Value | CSS Token | Functional Role |
| :--- | :--- | :--- | :--- |
| **Abyssal Obsidian Slate** | `#0A100F` | `--bg-primary` | Primary viewport canvas, recessed telemetry wells, canvas plot background. |
| **Observatory Slate Green** | `#16251E` | `--bg-panel` | Instrument panels, control decks, table headers, analytical containers. |
| **Deep Recessed Field** | `#101A16` | `--bg-recessed` | Numeric inputs, stat cells, secondary chart wells inside panels. |
| **Tactical Hover Surface** | `#1D3027` | `--bg-hover` | Hover and active row states on buttons, presets, and telemetry items. |
| **Radar Phosphor Green** | `#9DBD87` | `--accent-radar` | Active orbital trajectories, primary CTA fills, confirmed readouts, focus edges. |
| **Muted Radar Tint** | `rgba(157, 189, 135, 0.12)` | `--accent-radar-dim` | Active preset highlights, subtle reticle bands, selected row tint. |
| **Telemetry Warning Amber** | `#D3A16B` | `--accent-amber` | Extrapolation notices, velocity clamping alerts, critical thresholds (`Q/Q*`, `b_crit`). |
| **Muted Amber Tint** | `rgba(211, 161, 107, 0.12)` | `--accent-amber-dim` | Warning banner backgrounds and amber border fills. |
| **Mineral Bone White** | `#E4EAE5` | `--text-primary` | Display headings, primary tabular values, high-contrast prose. |
| **Editorial Fog Sage** | `#A4B3A8` | `--text-secondary` | Explanatory body paragraphs, method notes, descriptions. |
| **Instrument Label Gray-Sage** | `#7E9184` | `--text-muted` | Small uppercase labels, coordinate axes, UTC timestamps, mission IDs. |
| **Structural Hairline** | `rgba(157, 189, 135, 0.18)` | `--border-hairline` | `1px` panel frames, internal grid dividers, axis lines. |
| **Active Frame Edge** | `rgba(157, 189, 135, 0.48)` | `--border-active` | Focused inputs, active preset selectors, interactive plot borders. |
| **Grazing Trajectory Slate** | `#7CA3B0` | `--status-grazing` | Hit-and-Run regime indicator and grazing flyby vectors. |
| **Disruption Terracotta** | `#C97A63` | `--status-critical` | Catastrophic Disruption regime indicator and validation errors. |

---

## 3. Typography Rules

Typography enforces strict separation between **editorial voice**, **prose**, and **instrument telemetry**:

- **Headings (`Chakra Petch`, weights 500–700):**
  - Used for page title (`h1`), section titles (`h2`), and verdict display callouts.
  - Chamfered aerospace geometry (`0.01em` tracking on `h1`), squared authority matching `0px` panel edges and the Doomsday theme.
- **Technical Information (`Azeret Mono`, weights 400–600):**
  - Mandatory for all numerical outputs, slider inputs, coordinate readouts, UTC timestamps, mission IDs, model metrics, axis ticks, and micro-labels.
  - Uses `font-variant-numeric: tabular-nums` so OCR-inspired digits align vertically during real-time scrubbing.
  - Micro-labels are uppercase (`10px–11px`), letter-spaced (`0.08em–0.12em`).
- **Body Text (`Exo 2`, weights 400–600):**
  - Used for scientific explanations, outcome descriptions, warning copy, and method notes.
  - Body size `14px–15px` with `1.62` line-height and `65ch` maximum measure for crisp astrodynamics reading.

---

## 4. Component Stylings & Visual Rules

- **Geometry & Framing:** Sharp, squared-off corners (`border-radius: 0px` for panels and grids; maximum `2px` on form controls). Every major region uses `1px solid var(--border-hairline)` instead of large rounded cards (`14px+`) or frosted blur effects.
- **Telemetry Headers:** Each panel opens with a `1px`-bordered metadata strip displaying an index code (e.g., `SYS.01 // SIMULATOR`), uppercase subsystem label, and right-aligned coordinate/mission readout in `Azeret Mono`.
- **Orbital Visualizations (Real Physics, No Decorative SVG):**
  - Decorative planet illustrations are prohibited.
  - The encounter canvas renders an exact two-body Keplerian hyperbolic/parabolic approach curve from `v / v_esc`, impact parameter `b = sin(theta)`, and scaled spherical radii `r_t`, `r_p` (`km`), overlaid with the critical grazing envelope `b_crit = r_t / (r_t + r_p)`, approach asymptote, incoming velocity vector, and an optional user-triggered approach scrub slider (no idle loop).
- **Buttons & Controls:**
  - Primary actions (`--accent-radar` fill with `--bg-primary` dark ink text) feature crisp uppercase monospace labels and immediate `140ms` brightness/border feedback.
  - Preset chips are flat `1px`-bordered rectangular tabs with monospace index prefixes (`01`–`05`).
- **Alerts & Thresholds:**
  - Out-of-distribution warnings and physical velocity clamps render in `--accent-amber` with `1px` `--border-amber` rules and `--accent-amber-dim` fill.
  - Validation errors render in `--status-critical`.

---

## 5. Layout Principles & Telemetry Grammar

- **Grid Architecture:** Centered `1220px` observatory workspace with consistent `16px` / `24px` spacing rhythm and hairline internal `1px` cell dividers (`background: var(--border-hairline); gap: 1px;`).
- **Header Masthead:** Compact mission bar with live UTC epoch clock, deterministic mission ID (`NV-<hash>` derived from current simulation parameters), model version tag, and route navigation (`/` Simulator · `/design-system` System Spec).
- **Evaluation Charts Parity:** Static Matplotlib figures in `static/plots/` share exact `--bg-primary` (`#0A100F`), `--bg-panel` (`#16251E`), `--accent-radar` (`#9DBD87`), and `--accent-amber` (`#D3A16B`) tokens with thin spines and monospace labels.
