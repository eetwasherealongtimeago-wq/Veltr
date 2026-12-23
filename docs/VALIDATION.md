# Veltr validation record

Every simulation type in Veltr carries a status that is shown next to its results:

| Status | Meaning |
|---|---|
| **Validated** | Compared against an analytic solution, published measurements or an independent solver, within the tolerance and conditions listed below. Each comparison is an automated test, so a regression fails the test suite. |
| **Verified estimate** | A reduced-order model (correlation, ROM) whose implementation is checked against its own analytic limit. The model has wider uncertainty than a field solver, and that uncertainty is stated with the result. |
| **Experimental** | Runs and produces useful flow pictures or trends, but at least one benchmark fails. Numbers from it are labelled experimental in reports and must not be used for design decisions. |

Validation covers the stated conditions only. No Veltr result is a safety certification: physical testing and
qualified review remain necessary for anything safety-relevant.

Run the benchmarks with `python -m pytest -m slow` (long) or `python -m pytest -m "not slow"` (quick checks).

---

## Aerodynamics

### OpenFOAM, steady RANS (simpleFoam, k-ω SST): **validated**

| Case | Reference | Result | Test |
|---|---|---|---|
| Ahmed body, 25° slant, Re 2.8 × 10⁶ | Cd 0.285 (Ahmed, Ramm & Faltin 1984, SAE 840300) | Cd 0.262 at the Preview preset (111k cells), −8%; Cd 0.245 at the Standard preset (391k cells), −14% | example project `ahmed-body`, `test_a_rans_setup_runs_through_the_app` |
| Plane Couette flow | Exact wall shear | Wall forces exact to round-off, with and without wall functions | `tests/test_cfd_openfoam.py` |

Steady RANS with wall functions (median y+ 330 on the Standard mesh) under-predicts this body's drag; the Preview
value is closer by cancelling errors, not because its mesh is better. Every run starts with 150 iterations (a fifth
of shorter runs) of first-order convection before the second-order schemes: from the potential-flow start, the
second-order scheme diverged where tyres meet a moving road (`test_rans_runs_start_with_first_order_convection`).
On the Ahmed body the start phase moved Cd by 1.3 %, within the run's own drift over its averaging window.

### Vortex-lattice method: **validated** for attached flow
Lift slope against lifting-surface reference values, elliptic-wing span efficiency, high-aspect-ratio limit,
cambered zero-lift angle and ground-effect trend (`tests/test_aero_vlm.py`). The VLM is inviscid and does not predict
drag from separation or stall.

### Lattice Boltzmann (D3Q19, regularised BGK + Smagorinsky): **experimental**

The LBM is the transient, multi-body solver (drafting, dirty air, moving objects). It gives useful flow
structures and wakes. Its absolute forces on ground vehicles do not pass validation yet.

**Sphere, Re = 100, free stream** (Schiller–Naumann Cd = 1.092, slip walls, 3% blockage):

| Cells per diameter | Staircase walls | Interpolated walls |
|---|---|---|
| 10 | 1.363 (+25%) | 1.240 (+14%) |
| 16 | 1.244 (+14%) | 1.174 (+7.6%) |

Part of the remaining excess is blockage. Tests: `test_sphere_re100_drag`, `test_sphere_re100_drag_interpolated_walls`.

**Sharp-edged cube, free stream, 20 cells per edge**: Cd 0.95 against about 1.05 for a cube face-on at high Reynolds
number. Edges fix the separation here, so this case checks the core scheme without depending on the near-wall
treatment.

**Ahmed body, 25° slant, moving ground, 40 m/s (Re 2.8 × 10⁶)**, reference Cd 0.285:

| Cells per body length | No wall treatment | Wall function | Wall function + interpolated walls |
|---|---|---|---|
| 32 | 0.86 | 0.57 | 0.51 |
| 48 | 1.16 | 0.55 | 0.475 |
| 64 | 1.06 | — | 0.431 (+51%) |

Without a wall treatment the flow separates just behind the nose (roof velocity reverses), the underbody gap flow
reverses, and Cd is about four times too high. The equilibrium wall function (Werner–Wengle, slip-velocity form)
keeps the flow attached. Interpolated bounce-back (Bouzidi et al. 2001) places walls at the mesh surface instead of a
voxel staircase. Both are on by default in the app.

Drag breakdown at 64 cells per length (momentum exchange per streamwise slab, gauge pressure), compared with the
values in the 1984 measurements:

| Region | LBM | Measured |
|---|---|---|
| Forebody (front face and nose radius) | 0.25 | ≈ 0.02 |
| Skin friction | 0.01 | ≈ 0.03 |
| Slant | 0.05 | ≈ 0.12 |
| Base | 0.12 | ≈ 0.09 |

Most of the remaining error is forebody pressure drag. The stagnation pressure on the front face is captured, but the
suction around the 100 mm nose radius is not, and this does not improve between 48 and 64 cells per length. The
far-field pressure was checked and shows no spurious streamwise gradient, and the free-air case gives the same
forebody error (0.19), so the cause is not the ground gap. Likely causes still under investigation: the
stability floor on the wall-node relaxation time (τ ≥ 0.52, which makes the first fluid layer very viscous on a nose
only 3–6 cells in radius) and the absence of local grid refinement.

**Gauge forces.** Momentum exchange subtracts the uniform reference state, so forces are relative to the free-stream
pressure. Before this was done, bodies touching the ground (wheels) carried the absolute lattice pressure on their
unbalanced contact area, a spurious down-force of the order of Cl ≈ −20 on a car. Regression test:
`test_body_touching_ground_has_no_reference_pressure_force`.

**Wheels on the road.** Where a tyre meets the road, the wedge between them narrows below one cell, and a fluid node
there has walls on opposite sides. The wall function needs a wall direction; there the summed link directions cancel,
and a slip along whatever direction was left drove the Concept GT example's LBM setup unstable within 50 steps (one
wheel on a moving road at 33 m/s: at step 350). Nodes whose wall links do not point to one side get plain bounce-back
instead. Regression test: `test_a_wheel_on_a_moving_road_with_the_wall_model_stays_stable`; the sphere and wall-model
tests above are unchanged.

**Underbody resolution.** Runs report how many cells resolve the gap between the underbody and the ground
(`underbody_gap_cells`) and warn below 6 cells. On a uniform grid a road car needs several hundred cells per length
to reach that, beyond a laptop's memory, so car underbody forces from the LBM should be treated as qualitative.

**Use:** wakes, drafting and dirty-air trends, relative comparisons between nearby configurations. Use OpenFOAM for
drag, downforce and balance numbers.

### Flow display (arrows, streamlines, particles, contours)

These draw the stored solver field without changing it. They are only as accurate as the run behind them.

| What is shown | How it is computed | Check |
|---|---|---|
| Arrows on a slice | Trilinear velocity at evenly spaced points, rotated from the solver grid into the body frame | `test_plane_arrows_rotate_into_the_body_frame_and_skip_solids`: linear field on a grid yawed 30°, exact to 1e-5; no value is taken from cells touching a solid |
| Arrows round the body | Fluid grid nodes within 0.3 body lengths of the surface or in the wake, kept where the velocity differs from the free stream by at least 4% of U | `test_volume_arrows_show_only_the_disturbed_air`, and the server route in `test_server_flow_arrows_and_streamline_density` |
| Live arrows and plane while an LBM run computes | Instantaneous lattice velocity every 1.5 s, before time averaging | `test_live_data_while_running`: arrows equal the lattice values rotated into the body frame, lie outside the body and near it or behind it |
| Streamlines | 4th-order Runge–Kutta on the trilinear field, half-cell steps, stopped at solids and at the domain edge | `test_fieldgrid_streamlines_follow_uniform_flow` |
| Particles | Move along the streamlines in proportion to the local speed. The panel states how much slower than real they are shown | Same streamlines |
| Contour lines | Marching triangles on the values the colour map shows, on the surface mesh and on the slice | `frontend/scripts/check-viz.mjs`: isolines of linear fields land exactly on their level; cells with missing values are skipped |

Limitations:

- Arrows and contours resolve no finer than the solver grid. On a coarse LBM run the surface pressure is a voxel
  staircase, so its contour lines are jagged. That is the data, not a drawing error.
- Live pictures are not time-averaged. They show the unsteady flow at that step, so they differ from the final result.
- Arrows and streamlines show the mean velocity of a RANS run. They do not show turbulent fluctuations.

---

## Structures

| Simulation | Benchmark | Tolerance | Test |
|---|---|---|---|
| Static stress (tet10) | Cantilever tip deflection vs Timoshenko beam; bending stress at mid-span; reaction balance | 1% (reaction 1e-6) | `test_cantilever_tip_deflection` |
| Static stress | Sharp inside corner of an L-bracket: flagged; stress half the wall away vs beam theory M/Z + F/A in the upright leg; fixed 10 mm reading on two meshes; peak at the corner rises with refinement; 4 mm fillet not flagged | 3 %, 2 %, 1 % | `tests/test_sharp_corner.py` |
| Static stress | Remote force 0.2 m beyond a cantilever's tip vs end load plus end moment (Timoshenko + ML²/2EI); offset to the side vs Saint-Venant torsion; at the face centre identical to a plain force | 1 %, 10 %, 1e-9 | `test_a_force_off_the_end_adds_its_moment`, `test_a_force_beside_the_part_twists_it` |
| Static stress | Cross-check against CalculiX on the same mesh and loads (skipped when CalculiX is absent) | see test | `test_cross_check_calculix` |
| Modal | First two cantilever bending modes vs Euler–Bernoulli | 1% | `test_cantilever_modes` |
| Buckling | Fixed-free Euler column | 1% | `test_euler_buckling` |
| Thermal stress | Unconstrained expansion: zero stress, exact elongation | < 1 kPa, 1e-6 | `test_free_thermal_expansion_is_stress_free` |
| Frame (beam elements) | Cantilever deflection and column buckling | see test | `test_frame_cantilever_and_buckling` |
| Tube frame | Clamped tube under an end load vs PL³/3EI, and exactly the Timoshenko value (bending plus shear); root stress Mc/I; reaction balance | 1% (Timoshenko 1e-6) | `test_cantilever_tube_matches_PL3_over_3EI` |
| Tube frame | Pinned tube column: Euler load per tube and global eigen-buckling | exact per tube, 1% global | `test_pinned_column_buckles_at_the_euler_load` |
| Tube frame | Torsion test on an H frame: twist = atan(TL/GJ + 4δ/track), spine's share of the stored energy | 1e-4, 1e-3 | `test_torsion_test_matches_the_closed_form` |
| Meshing imported parts | Tessellated (STL, or CAD imported as triangles) parts are sized like their CAD: a flat L-bracket gets the CAD mesh's element count (Gmsh's own curvature sizing on Gmsh's own surfaces gave 123 times as many); a plate with a hole gets 12 elements round the hole and the element size elsewhere, and its peak stress is within 5 % of Peterson's K<sub>t</sub> on about 3,000 elements; thin walls get elements no larger than four times their thickness by default: a 200 × 100 × 1 mm cantilever sheet is within 0.25 % of the mesh with elements no larger than the wall (tip deflection and peak stress) on a seventh of the unknowns, where without the rule the peak stress is 1.9 % low; a 25.4 × 1.6 mm tube T-joint at the automatic size is within 2.5 % of the converged tip deflection, with and without the wall rule | 10 %, 5 %, 0.4 %, 2.5 % | `tests/test_mesh_sizing.py` |
| Meshing imported parts | A round bar tessellated as CAD exports it (full-length strips) meshes with surface edges at the element size (Gmsh alone left edges 28 times longer, or never finished), and bends as Timoshenko beam theory says; three separate tessellated parts each get their own volume | 3 %, region volumes 4 % | `tests/test_mesh_patches.py` |
| Part weight | Sealed hollow steel tube (40 × 2 mm, 300 mm, 2 mm end caps) from STEP and from STL vs its hand-calculated weight (0.596 kg); the tet mesh's volume vs the walls' volume | 0.2 % STEP, 1 % STL and mesh | `test_sealed_tube_weighs_its_walls`, `test_the_volume_mesh_is_hollow` |
| Composites | Quasi-isotropic laminate in-plane stiffness | see test | `test_laminate_quasi_isotropic` |
| Fatigue | Rainflow counting (ASTM E1049 example), Miner's rule at constant amplitude | exact | `test_rainflow_astm_example`, `test_miner_constant_amplitude` |

Example project `beam`: tip deflection 0.383 mm against 0.381 mm by hand calculation (bending plus shear).

Every static solve (solid and tube frame) is checked before its result is kept: the relative residual |K u − f| / |f|
must be at most 1e-6, an iterative solve must reach its own tolerance (1e-9) within its iteration limit, and the
support reactions must balance the applied loads within 1 % in force and in moment. A residual between 1e-6 and 1e-3
is accepted only when it is rounding error, shown by a backward error |K u − f| / (|K| |u| + |f|) of at most 1e-14:
thin sheets make the stiffness equations so ill-conditioned that their exact answer, rounded to double precision,
leaves more than 1e-6 (a 400 × 200 × 1.5 mm sheet: 7e-6, backward error 5e-16; a step of iterative refinement
changes the answer by less than 1e-5 of itself, and its deflection lies between beam and plate theory). A part free
to move leaves a backward error just as small but a residual of about 2, and is still refused. A solve that fails a check fails
the run with the reason; the passed checks are shown with the result (`tests/test_solver_safety.py`).

The automatic solver choice changes speed, not answers: multigrid and the direct solver agree to within 1e-8 of the
largest displacement on blocks, round bars, sheets and a tube joint of 15,000 to 208,000 unknowns, and either answer
must pass the same checks. Above 20,000 unknowns multigrid is used, except on walls meshed one element thick (at least
90 % of the elements' corner nodes on the surface), which are factorised while the direct solver's memory estimate is
at most 25 % of the RAM; when multigrid does not converge, the direct solver is tried if its estimate is at most 60 %
of the RAM
(`tests/test_solver_speed.py`, with the timings). The direct solver orders the stiffness matrix as a symmetric one
(minimum degree, pivoting on the diagonal); its answers leave the same residual as SuperLU's default ordering and
agree with it to rounding (1e-9 of the largest displacement on a block, 1e-7 on a thin sheet, whose equations are
ill-conditioned).

Tube frames are beam models: joints are rigid, every tube is a round tube of constant section, and local effects at
the welds (joint flexibility, stress concentration, local wall buckling) are not modelled. The per-tube buckling
factor is the Euler load of the tube as a pinned column (times the effective-length factor you set) over its
compression; the frame buckling load factor comes from the eigenvalue solve of the whole frame. A tube's share of the
twist is its share of the strain energy stored in the torsion test, which is also, to first order, the percentage gain
in torsional stiffness per percent of extra stiffness in that tube.

## Heat transfer

| Benchmark | Tolerance | Test |
|---|---|---|
| Fin with adiabatic tip vs analytic | < 0.1 K | `test_fin_with_adiabatic_tip` |
| Lumped-capacitance transient vs exponential | < 0.05 K | `test_lumped_capacitance_transient` |
| Radiation equilibrium with internal generation | 0.2% | `test_radiation_equilibrium_with_generation` |
| Copper cube cooling by radiation and convection (nonlinear transient) vs ODE | mean 0.5 K, probe 1.5 K | `test_transient_radiative_cooling_matches_ode` |
| Multigrid (above 8,000 nodes in a transient, 20,000 steady) vs the direct solver, same radiating transient | 0.01 K (measured 1e-8 K) | `test_large_models_use_multigrid_with_the_same_answer` |

## Vehicle

| Model | Benchmark | Test |
|---|---|---|
| Lap simulation | Steady skidpad vs √(μgR), with and without downforce (exact); braking at ideal bias reaches μg; straight-line acceleration vs ODE | `tests/test_vehicle.py` |
| Tyre model | Symmetry, cornering stiffness, load sensitivity, combined slip; reading `.tir` files | `tests/test_vehicle.py` |
| Suspension kinematics | Planar SLA vs analytic four-bar (1e-7°); parallelogram linkage (camber 0, motion ratio 0.5); left/right mirror symmetry | `tests/test_vehicle.py` |
| Cornering, steady state | Understeer gradient vs the linear bicycle model m/L·(b/C<sub>αf</sub> − a/C<sub>αr</sub>) within 3%; limit speed vs the axle-capacity lateral limit within 1%; zero tyre force at the banked neutral speed √(gR tan φ); a wet road scales the limit speed by √μ | `tests/test_scenarios.py` |
| Hills and slopes | Traction-limited climb vs μa/(L − μh) (rear drive), μb/(L + μh) (front drive), μ (all-wheel drive); parking-brake hold uphill and downhill vs the same closed forms; stopping distance V²/(2μg) at ideal brake bias; descent brake power m g sin θ V | `tests/test_scenarios.py` |
| Ride (quarter car) | Natural frequencies vs eigenvalues (exact); ISO 2631-1 Wk weighting vs the standard's table within 2%; ISO 8608 road PSD; spectral vs time-domain RMS within 7%; lift-off model equals the linear one while the tyre stays loaded | `tests/test_scenarios.py` |
| Brake and radiator cooling (**verified estimate**) | Implementation vs analytic exponential decay within 0.2%. The convection correlations themselves carry about ±25% | `test_brake_disc_cooling_analytic`, `test_effectiveness_limits_and_radiator_balance` |

The road-scenario models are quasi-static (hills), steady-state (cornering) or linear quarter-car (ride). They check the
implementation against closed-form physics; they are not correlated with vehicle tests. Road-surface grip factors are
typical published ranges, not measurements: real grip depends on the tyre, temperature, water depth and speed.

## Driving simulator and automated drivers (**experimental**)

The proving ground drives the vehicle model in the time domain: longitudinal, lateral and yaw motion in the road
plane, heave, roll and pitch of the sprung mass, four unsprung masses on their springs, dampers, anti-roll bars and
tyre springs, each wheel's spin, the engine inertia with a friction clutch, gears and differentials, combined-slip
tyres with temperature, aerodynamic forces with wind, and brakes with ABS and traction control. What the model leaves
out (camber change, steering compliance, anti-dive and anti-squat geometry, and others) is listed at the top of
`veltr/vehicle/dynamics.py` and with every result. A person at the wheel and the automated drivers use the same
model, the same time step and the same road.

| Check | Benchmark | Test |
|---|---|---|
| Tyre forces in the time-domain kernel | Equal to the reference tyre model within 1e-6 N over slip, load and camber | `test_tyre_kernel_matches_reference` |
| Static wheel loads | Sum equals the weight within 1%; front share equals the set weight distribution within 1 point | `test_static_loads` |
| Straight-line braking | Mean deceleration within 15% of the quasi-steady value on the same road | `test_straight_line_braking_close_to_quasi_steady` |
| Steady cornering limit (skidpad) | The best transient lap is between 85% and 103% of the quasi-steady limit lap | `test_skidpad_lateral_limit_below_quasi_steady` |
| Time-step convergence | Halving the time step changes the distance covered and the end speed of a 4 s run by less than 0.3% | `test_time_step_convergence` |
| Weather | Grip falls in the order dry, wet, snow, ice | `test_weather_lowers_grip` |
| Racing line | Stays inside the road edges with a smooth curvature | `test_racing_line_stays_on_the_road_and_is_smooth` |
| Optimal driver | Laps between 97% and 125% of the quasi-steady lap time | `test_optimal_driver_lap_is_slower_than_quasi_steady_but_close` |
| Skill levels | Reaction time, scatter and target grip are ordered from beginner to optimal; a professional is faster than a beginner | `test_skill_table_is_ordered`, `test_skills_rank_and_adaptation_report` |
| Adaptation report | On synthetic lap times the settled lap, the driving time and the distance to it are exact | `test_adaptation_on_synthetic_laps` |
| Line holding on a narrow road | The optimal driver gets through the first 4 km of the Nordschleife without an incident, within 1.5 m RMS of its line (95 % within 3 m) | `test_optimal_driver_holds_its_line_through_the_first_kilometres`: **fails on the measured track** (see the Nordschleife section) |
| Crests | Over an 80 m-radius crest the driver's speed plan keeps at least a quarter of the tyre load; the load gained in a dip is not counted on | `test_speed_plan_slows_for_a_crest` |
| Wheel input and force feedback | Calibration with a virtual SDL wheel; steering angle and pedal mapping; force level, clipping, damping and soft lock | `tests/test_drive.py` |
| Road display | Banked road strips, the ghost car, lap timing and gamepad mapping | `frontend/scripts/check-proving.mjs` (`npm test`) |

What is calculated and what is an approximation:

- **Calculated by the vehicle model:** speeds, lap and corner times, accelerations, tyre slip and temperatures, wheel
  loads, steering torque and every telemetry channel. They are as good as the vehicle data (mass, tyres, suspension,
  aero, powertrain) that go in.
- **A model of a driver (approximation):** how an automated driver reacts, how consistent it is, how much grip it uses
  and how it learns the car. The skill levels are parameter sets chosen to span the range from a novice to an
  optimal driver; they are not fitted to measured people. "Time to get used to the car" is the lap after which the
  driver's lap times stop improving beyond their own scatter; it is calculated from the simulated laps, but the
  learning it measures is this model's learning.
- **Judgement:** the scores (drivability, stability, predictability, difficulty, mistake recovery, overall) combine
  calculated measures by stated rules; each score shows its rule. Findings say which measure crossed which threshold.
  Suggested changes are checked by driving the changed car once more; a check shows the direction of a change on that
  track, not a guaranteed gain.
- **Force feedback** is the model's steering torque (aligning moment and caster trail) at the wheel. Power steering,
  column friction and compliance are represented only by the user's settings.

The transient model has not been correlated with measured vehicle data. Its results are engineering estimates for
comparing designs and setups, not a safety certification.

### The Nordschleife track

The built-in Nordschleife (`veltr/vehicle/tracks/`, built by `tools/build_nordschleife.py` with the survey methods in
`tools/nordschleife_survey.py`) is measured from the state survey of Rhineland-Palatinate: the 0.2 m aerial photos
(DOP20, 2023) and the 1 m lidar terrain model (DGM1, 2025), ©GeoBasis-DE / LVermGeoRP, Data licence Germany –
attribution – 2.0. Each survey tile is checked against the SHA-256 in the survey's download list. The layout starts
from OpenStreetMap. Checks against published figures and against the survey (`tests/test_tracks.py`):

| Check | Benchmark | Result |
|---|---|---|
| Lap length | 20.832 km (published) | 20.772 km, −0.3 % |
| Centreline | The middle of the road between the measured edges | The mapped OpenStreetMap line was 0.75 m off on average, at most 4.2 m; moved onto the middle |
| Direction | Clockwise | Clockwise |
| Width | About 8 to 12 m | 8.9 m typically, 7.6 to 12.0 m (5–95 %), 6.5 m at the narrowest; both edges seen on 70 % of the lap, one on 23 % |
| Kerbs | Red-and-white kerbs in the photos | 128 kerbs, 4.7 km on the left and 3.9 km on the right; in two random samples of 24 on the final data, 43 of 48 were clearly kerbs and 5 could not be confirmed (deep shade, a junction) |
| Elevation range | About 300 m (published) | 293 m; lowest point at Breidscheid, highest by T13 |
| Steepest climb and descent | About 17 % and 11 % (published) | 14.9 % and 13.4 % over 50 m |
| Crests | Cars go light at Pflanzgarten and Sprunghügel | The sharpest crests are Sprunghügel (R 347 m), Pflanzgarten (357 m) and Mini-Karussell (380 m) |
| Banking | The Karussell is banked | Up to 10° at the Karussell; half the lap within 2° |
| Bank cross-check | A planar crossfall | The lidar across the road fits a plane to 4–10 mm rms (spot checks), e.g. 14–15 % at Aremberg's exit |

- **Measured:** the road edges every metre (painted edge lines, grass and soil beside the road, kerb paint, followed
  along the lap by dynamic programming). The kerbs (their 4 m block repeat in brightness and redness, at the edge,
  red in sunlight). The height (median of the lidar within 2 m of the centreline) and the crossfall (a plane across
  the road).
- **Placed, not seen:** where an edge is hidden (deep tree shade, overpasses) it is placed from the other edge and
  the width measured either side, or interpolated where both are hidden. Those stretches are listed in the file
  under `estimated`. Over the five bridges the height is interpolated (a bare-earth model has no decks). A kerb
  whose red cannot be seen gets the typical width (1.0 m).
- **Assumed:** the kerbs' height profile (25 mm, ribbed) and the road's roughness. The ground around the track in
  the 3D view is for display; beyond the survey tiles it comes from the 30 m Copernicus model.

With the coupe template the optimal driver, from a standing start, lapped in 9:24.6 and 9:26.1, but went off once
on each lap. On the first it ran wide through Schwedenkreuz and left the road before Aremberg; on the second it went
off at Breidscheid. So `test_optimal_driver_holds_its_line_through_the_first_kilometres` fails on the measured
track. The track data does not explain it. The off at Schwedenkreuz stays with the banking, the kerbs or the extra
height detail removed. On the 0.3.0 approximation the same driver also ran 3.8 m wide of its line there, wheels on
the grass, and recovered. It is the driver's line holding near the limit, and it remains open. For comparison, the
quasi-steady lap is 9:27.5 on the centreline and 8:22.4 on the driver's racing line. That figure is the limit at
every point at once, which no transient driver reaches.

## Sound

The physical vehicle sound model checks its pipe acoustics against closed-form results (pipe resonances within 1.5%,
expansion-chamber transmission loss within 0.1 dB, quarter-wave notch within 0.4%), its firing intervals against the
crank layouts, cylinder and manifold pressures against typical engine ranges, and the direction of every design effect
(mufflers, resonators, crank type, throttle, gear cut, cabin, Doppler). Its sound levels are model estimates for
comparing designs, not noise-test results. Method, full table and limitations: [SOUND_MODEL.md](SOUND_MODEL.md);
checks: `frontend/scripts/check-synth.mjs` (`npm test`).
