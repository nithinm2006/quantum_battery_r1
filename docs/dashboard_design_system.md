---
name: Quantum RL Telemetry
colors:
  surface: '#0f131d'
  surface-dim: '#0f131d'
  surface-bright: '#353944'
  surface-container-lowest: '#0a0e18'
  surface-container-low: '#171b26'
  surface-container: '#1c1f2a'
  surface-container-high: '#262a35'
  surface-container-highest: '#313540'
  on-surface: '#dfe2f1'
  on-surface-variant: '#bcc9cd'
  inverse-surface: '#dfe2f1'
  inverse-on-surface: '#2c303b'
  outline: '#869397'
  outline-variant: '#3d494c'
  surface-tint: '#4cd7f6'
  primary: '#4cd7f6'
  on-primary: '#003640'
  primary-container: '#06b6d4'
  on-primary-container: '#00424f'
  inverse-primary: '#00687a'
  secondary: '#d0bcff'
  on-secondary: '#3c0091'
  secondary-container: '#571bc1'
  on-secondary-container: '#c4abff'
  tertiary: '#4edea3'
  on-tertiary: '#003824'
  tertiary-container: '#1bbd85'
  on-tertiary-container: '#00452e'
  error: '#ffb4ab'
  on-error: '#690005'
  error-container: '#93000a'
  on-error-container: '#ffdad6'
  primary-fixed: '#acedff'
  primary-fixed-dim: '#4cd7f6'
  on-primary-fixed: '#001f26'
  on-primary-fixed-variant: '#004e5c'
  secondary-fixed: '#e9ddff'
  secondary-fixed-dim: '#d0bcff'
  on-secondary-fixed: '#23005c'
  on-secondary-fixed-variant: '#5516be'
  tertiary-fixed: '#6ffbbe'
  tertiary-fixed-dim: '#4edea3'
  on-tertiary-fixed: '#002113'
  on-tertiary-fixed-variant: '#005236'
  background: '#0f131d'
  on-background: '#dfe2f1'
  surface-variant: '#313540'
typography:
  headline-xl:
    fontFamily: Geist
    fontSize: 36px
    fontWeight: '600'
    lineHeight: 44px
    letterSpacing: -0.02em
  headline-xl-mobile:
    fontFamily: Geist
    fontSize: 28px
    fontWeight: '600'
    lineHeight: 36px
    letterSpacing: -0.01em
  headline-lg:
    fontFamily: Geist
    fontSize: 28px
    fontWeight: '600'
    lineHeight: 36px
    letterSpacing: -0.02em
  headline-lg-mobile:
    fontFamily: Geist
    fontSize: 22px
    fontWeight: '600'
    lineHeight: 28px
    letterSpacing: -0.01em
  headline-md:
    fontFamily: Geist
    fontSize: 20px
    fontWeight: '500'
    lineHeight: 26px
    letterSpacing: -0.01em
  headline-sm:
    fontFamily: Geist
    fontSize: 16px
    fontWeight: '500'
    lineHeight: 22px
  body-lg:
    fontFamily: Inter
    fontSize: 16px
    fontWeight: '400'
    lineHeight: 24px
  body-md:
    fontFamily: Inter
    fontSize: 14px
    fontWeight: '400'
    lineHeight: 20px
  body-sm:
    fontFamily: Inter
    fontSize: 12px
    fontWeight: '400'
    lineHeight: 16px
  label-lg:
    fontFamily: Geist
    fontSize: 14px
    fontWeight: '500'
    lineHeight: 18px
    letterSpacing: 0.01em
  label-md:
    fontFamily: Geist
    fontSize: 12px
    fontWeight: '500'
    lineHeight: 16px
    letterSpacing: 0.02em
  label-sm:
    fontFamily: Geist
    fontSize: 10px
    fontWeight: '600'
    lineHeight: 14px
    letterSpacing: 0.06em
  code-md:
    fontFamily: Geist
    fontSize: 13px
    fontWeight: '400'
    lineHeight: 18px
rounded:
  sm: 0.125rem
  DEFAULT: 0.25rem
  md: 0.375rem
  lg: 0.5rem
  xl: 0.75rem
  full: 9999px
spacing:
  gutter: 1rem
  gutter-mobile: 0.75rem
  gutter-desktop: 1.5rem
  margin: 1rem
  margin-mobile: 1rem
  margin-tablet: 1.5rem
  margin-desktop: 2rem
  space-xs: 0.25rem
  space-sm: 0.5rem
  space-md: 0.75rem
  space-lg: 1.25rem
  space-xl: 2rem
---

## Brand & Style

This design system serves energy-tech operators, quantum physicists, and reinforcement learning research teams monitoring high-stakes experimental power cells. The interface balances high-density technical rigor with immediate diagnostic readability. 

The aesthetic is precision-driven Dark Analytical Engineering:
- **Tone:** Authoritative, clinical, high-frequency, and mathematically rigorous.
- **Visual Stance:** Ultra-low ambient light with focused, high-contrast luminescence. Electric cyan acts as the primary analytical focal point, balanced against quantum violet policy signatures.
- **Information Density:** High utility, strict alignment, zero decorative clutter. Every indicator, graph axis, and data badge represents live physical or algorithmic telemetry.

## Colors

The palette establishes high chromatic discipline across computational models and sensor outputs.

### Foundations & Surfaces
- **Canvas Base:** `#0B0F19` (Deep Void Navy) establishes the base view.
- **Surface Level 1:** `#0F172A` (Slate Navy) for primary navigation, background canvases, and workspace panels.
- **Surface Level 2:** `#111827` / `#1A2234` for metric cards, telemetry grids, and inspector drawers.
- **Surface Level 3 / Active:** `#1E293B` for hovering states, elevated headers, and modal dialogs.
- **Borders & Dividers:** `rgba(255, 255, 255, 0.08)` or `#334155` for structural grid demarcation.

### Primary Accents & Telemetry
- **Primary Electric Cyan (`#06B6D4`, Highlights: `#22D3EE`):** Primary interaction paths, standard execution state, network throughput, and default analytical focal points.
- **Quantum Violet (`#8B5CF6`, Light: `#A855F7`):** Coherence tracking, quantum state fidelity, superposition vectors, and Quantum Agent trajectories.
- **Scientific Teal (`#14B8A6`):** Secondary metrics, thermal distribution, and hardware sync confirmation.

### Fixed Agent Policy Roles
- **Quantum Policy Agent:** `#8B5CF6` (Violet)
- **Classical Neural Policy Agent:** `#06B6D4` (Electric Cyan)
- **Q-Learning Benchmark Agent:** `#F97316` (Amber-Orange)
- **Rule-Based Static Policy:** `#10B981` (Emerald Green)

### Telemetry Signals
- **Nominal / Optimization Achieved:** `#10B981`
- **Thermal / Convergence Warning:** `#F59E0B`
- **Quantum Decoherence / Critical Fault:** `#F43F5E`

## Typography

The typographic hierarchy prioritizes structural clarity and analytical scanning under continuous monitoring conditions.

- **Headlines (Geist):** Clean, geometric, and modern. Tight letter-spacing prevents visual drift when displaying complex titles and multi-tier operational headers.
- **Body & Continuous Text (Inter):** High legibility at low contrast, neutral tall x-height, rendering cleanly across technical logs and parameter summaries.
- **Telemetry & Labels (Geist):** All mathematical values, convergence coordinates, tensor dimensions, and status pills adopt tabular figures and structured tracking for alignment stability during real-time data streaming.

## Layout & Spacing

This design system uses a flexible 12-column grid engineered for multi-chart telemetry, parameter tuning, and real-time tensor visualization.

- **Grid Architecture:** 12 columns on desktop (`>= 1280px`), 8 columns on tablet (`768px - 1279px`), and 4 columns on mobile (`< 768px`).
- **Density:** Compact default rhythm designed to fit high information density above the fold on industrial 1440p and 4K laboratory displays.
- **Gutter Hierarchy:** Dense metric zones use tight `0.75rem` spacing to maintain context, while chart layouts and high-level split-views span standard `1.5rem` desktop gutters.
- **Canvas Edge Margins:** `2rem` standard desktop canvas boundary, reducing to `1rem` on mobile field devices.

## Elevation & Depth

Visual hierarchy is achieved through precise tonal staging and luminescence rather than heavy drop shadows.

- **Surface Layering:**
  - Base: Deep Void Canvas (`#0B0F19`)
  - Sub-panels & Inactive Blocks: `#0F172A`
  - Active Cards & Workspaces: `#1A2234`
  - Overlays & Popovers: `#1E293B`
- **Structural Outlines:** Every card, chart container, and panel utilizes a crisp 1px border (`#334155` or `rgba(255, 255, 255, 0.08)`).
- **Luminescence & Glow:** Ambient drop shadows are replaced by localized chromatic glows indicating hardware or convergence states:
  - Cyan Focus / Active: `0 0 16px rgba(6, 182, 212, 0.2)`
  - Quantum Coherence Alert: `0 0 16px rgba(139, 92, 246, 0.25)`
  - Critical Limit Warning: `0 0 14px rgba(244, 63, 94, 0.3)`

## Shapes

The design system adheres to a technical, semi-sharp roundedness profile (`roundedness: 1`):

- **Standard Elements (Buttons, Inputs, Metric Cells):** `0.25rem` (4px). Provides an engineered, calibrated feel without sharp industrial harshness.
- **Containers & Graph Cards:** `rounded-lg` (`0.5rem` / 8px). Encapsulates complex telemetry views with discrete corner definition.
- **Modal Dialogs & Contextual Flyouts:** `rounded-xl` (`0.75rem` / 12px). Distinct separation from base panels.
- **Status Indicator Nodes:** Full circular radius (`9999px`) restricted strictly to live ping dots and policy identity markers.

## Components

### Buttons
- **Primary Action (Execute / Train):** Solid `#06B6D4` background, dark `#0B0F19` text, `0.25rem` radius, bold geometric label. On hover: `#22D3EE` with a subtle `rgba(6, 182, 212, 0.25)` outer glow.
- **Secondary Action (Inspect / Step):** Surface `#1E293B` with border `rgba(255, 255, 255, 0.12)`, text `#F8FAFC`. Hover brings border to `#06B6D4`.
- **Policy Selectors:** Buttons dedicated to policy models feature a 2px left border keyed to the designated model color (e.g., `#8B5CF6` for Quantum Policy).

### Status Badges & Chips
- Monospaced numeric rendering with compact padding (`space-xs` vertical, `space-sm` horizontal).
- Tinted background at 12% opacity matched to the exact telemetry color (e.g., `#10B981` text over `rgba(16, 185, 129, 0.12)` fill).
- Includes a live 6px circular pulsing dot for real-time hardware polling.

### Telemetry Cards
- Surface: `#1A2234` with `1px` border of `rgba(255, 255, 255, 0.08)`.
- Header: Displays parameter label in uppercase (`label-sm`), current value in tabular figures (`headline-md`), and delta percent indicator.
- Footer: Micro-sparkline or mini step-plot pinned to the card bottom edge.

### Inputs & Sliders (Hyperparameter Controls)
- **Input Fields:** Background `#0F172A`, border `#334155`, text `#F8FAFC`. Focus ring changes border to `#06B6D4` with `0 0 0 1px #06B6D4`.
- **Range Sliders (Learning Rate, Decoherence Rate):** Track height 4px in `#1E293B`, filled portion `#06B6D4`, thumb 12px rounded square (`0.25rem`) with active cyan glow.

### Checkboxes & Toggle Controls
- Custom square box (`0.25rem` radius), border `#334155`.
- Selected state fills with primary agent color (or cyan) with a high-contrast white checkmark icon.

### Agent Legend Key
- Dedicated visual legend component grouping the 4 baseline models (Quantum Policy, Classical Neural, Q-Learning, Rule-Based) alongside their assigned chromatic tokens, allowing rapid line identification across reward graphs and episodic loss overlays.