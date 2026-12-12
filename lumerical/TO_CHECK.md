# Things to check: RSRR, the ~50 THz floor mode, and three-SRR coupling

Started 2026-12-11. The cell for everything below is Px = Py = 2.3 µm, a 1 µm Si floor on gold, 2.9 µm Si walls, E along y, Au_Olmon_IR gold, 10–50 THz.

## What we know so far

- **The ~49.6 THz peak belongs to the cell, not the RSRR.** It's a guided TE wave in the 1 µm Si floor, set by Px. In the Si, Ey ∝ cos(2πx/Px), with nodes at ±Px/4. The index it needs, λ/Px = 2.63, is close to a simple slab model's 2.55. The RSRR and PSRR period sweeps give the same frequencies: 49.6/47.2/45.0/43.0 THz and 49.8/47.4/45.2/43.2 THz at Px = 2.3/2.5/2.7/2.9 µm.
- **The RSRR only taps that mode when it's close to the floor.** That happens when its bottom arm is within about 0.2–0.3 µm of the floor (height ≥ 2.48 µm). Its currents there form a mirror-symmetric mode with four half-waves around the ring, not the LC loop mode.
- **The RSRR's own modes are real but weakly driven with E along y.** They shift with width: 34.4 → 25.2 THz (A 0.10 → 0.37), 42.8 → 37.2 THz, and 49.6 → 43.2 THz (this one mixes with the floor mode). The best 25–30 THz cell in the height/width grid is 2.66 × 2.11 µm, at A = 0.39.
- **The original LSRR + PSRR model ran only 20–40 THz** (`Double SRR (vsrr, psrr)/2srr_corrAbs_meshes.lsf`), so the floor mode was outside its band. At 31 THz the floor mode is about 18 THz away and plays no part in that coupling.

## 1. Runs ready to go

- [ ] **Empty cell**: `Empty cell (no SRR)/empty_cell_fields.lsf`, then `python plot_empty_cell.py`. No SRRs, otherwise identical to the RSRR fields run.
  - How much of the RSRR cell's A = 0.86 at 49.6 THz is there without the RSRR?
  - Does A keep rising at 50 THz? If so, the bare cell's peak is above the band (see 2b).
  - Does the |Ey|(x) panel look the same as in the RSRR run?
- [ ] **RSRR thickness/gap**: `Single SRR (correct Absorp)/RSRR/Abs vs Freq., RSRR thickness and gap/rsrr_tg_sweep.lsf`. It now uses the wide 2.48 × 2.11 µm RSRR.
  - The reference run (t = 0.05, g = 0.088 µm) should reproduce the height/width cell: A ≈ 0.37 near 27 THz and about 0.69 at 49.2 THz.
  - Does thicker gold raise the 25–30 THz band above about 0.4, or broaden it? Expect it to shift up in frequency, as the LSRR's did.
  - The `.fsp` and logs in that folder from 20:40 are from a run stopped at 3%. The new run overwrites them.

## 2. Open questions about the cell

- [ ] a. How the 0.86 at 49.6 THz splits between the RSRR and the gold floor (the empty cell answers this).
- [ ] b. Whether the floor mode extends above 50 THz. Au_Olmon_IR has no data above 50 THz, so going higher means a new gold import (the raw Olmon file is in `materials/`) and re-running the LSRR and PSRR as well.
- [ ] c. The sharp line at about 42.8 THz. It appears in every RSRR cell (A ≈ 0.14 in the fields run) and doesn't move with RSRR size, so it's probably another cell mode. Look at the fields at 42.8 THz to identify it.
- [ ] d. Si floor thickness as a knob. A thicker floor raises n_eff, which moves the floor mode down at fixed Px. The slab model says that at 31 THz the current floor would need Px ≈ 6 µm.

## 3. Making the RSRR's own 25–30 THz band stronger or wider (goal: beyond about 0.4)

- [ ] Thickness and gap (sweep above).
- [ ] Arm width (`rsrr_arm_w`), which hasn't been swept. It changes loss and inductance.
- [ ] Vertical position of the RSRR (it's centred at z = 0 now). Lower priority: at 27 THz the gold mirror's standing wave (Ey is zero at the gold, with its first maximum about λ/4 higher) probably already puts z = 0 near a maximum. The weak band at z = 0 in the fields run is at 49.6 THz and doesn't carry over. Moving the RSRR mainly changes its distance to the floor.
- [ ] Height above 2.48 µm brings the bottom arm within 0.12 µm of the floor and mixes it with the floor mode (2.66 × 2.11 gave A = 0.39).
- [ ] Diagnostic only, not for the paper: one run with `pol_angle = 0` (E across the RSRR gap). It shows the band's intrinsic strength and width when driven directly. That tells us whether the band is weak because the drive is weak or because it's lossy.

## 4. Coupling the three SRRs

- [ ] Tune the RSRR's own mode near the LSRR/PSRR band (about 31 THz). The width data gives 31.2 THz at w ≈ 1.68 µm (h = 2.48, A = 0.24). Then any extra RSRR response in the three-SRR model comes through coupling.
- [ ] Update `Triple SRR (lsrr, rsrr, psrr)/3srr_corrAbs_meshes.lsf`. Its RSRR is still 1.25 µm wide with 0.20 µm arms, and its source, monitors and run are commented out.
- [ ] Alternative: use the floor mode as a shared channel by tuning Px or the floor thickness onto the SRR band (see 2d). At 50 THz, the floor's Ey peaks where the PSRR sits and at the cell edges (the LSRR's wall).

## 5. Housekeeping

- [ ] `rsrr_size_sweep.lsf` still has `resume_sweep = 1`. Set it back to 0 before reusing the script.
- [ ] The RSRR height/width plots are named `lsrr_f_vs_height.png` and `lsrr_f_vs_width.png`. Rename them to `rsrr_…`.
- [ ] Move the `*_p*.log` files in the RSRR folders to `archive/` (per the cleanup rules).
