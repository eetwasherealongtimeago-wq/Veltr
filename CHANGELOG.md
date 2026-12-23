# Changelog

## [Unreleased]

- **Tube frames.** A new simulation type for space-frame chassis: joints, round tubes (outside diameter, wall,
  material), fixed joints, and forces and moments at joints. Results per tube: stress and safety factor, movement,
  axial force, Euler buckling factor, the frame's buckling load factor, and in a torsion test the frame's torsional
  stiffness and each tube's share of the twist, all coloured on the tubes in 3D and listed in a sortable table.
  Joints and tubes import from and export to CSV. Claude can build, import, export and read frames through three new
  MCP tools (set_tube_frame, import_frame_csv, export_frame_csv). New example project: Tube-frame chassis.

- **Straight-line performance runs 6 times faster, same results.** The run found the tyres' traction limit afresh at
  each of its 12,000 time steps; it now reads it from a table every 0.25 m/s (matching to within the limit's own
  1e-4 m/s² tolerance), and works out every gear's force at once. The Concept GT run: 5.8 s to 1.0 s, every
  metric unchanged.
- **Direct solves 2 to 3 times faster, with up to half the memory.** The direct solver ordered the stiffness matrix
  as an unsymmetric one (SuperLU's default); it is now ordered as the symmetric matrix it is. A 71,000-unknown block
  factorises in 24 s instead of 49 s, a 94,000-unknown sheet in 6.5 s instead of 18 s with half the memory, and the
  answers are as accurate (they agree to rounding). Static, modal, buckling and heat-transfer solves all use it.
- **Heat-transfer transients 2 to 5 times faster on larger models.** A transient factorises its matrix again for
  every new time-step size, about 20 times a run, so above 8,000 nodes it now uses multigrid (was 40,000; a steady
  run, which factorises once, switches at 20,000). The brake-disc example runs in 16 s instead of 30 s, a 26,000-node
  disc in 16 s instead of 54 s, a 55,000-node one in 44 s instead of 230 s, with the same temperatures to 1e-7 K.
  The run estimate for heat transfer has its own cost model (it used the structural one: 14 s for the 30 s
  brake-disc run).
- **Faster structural solves: the solver is chosen by the part's shape.** Bulky parts above 20,000 unknowns (was
  150,000) now use multigrid, about 5 times faster with a third of the memory (a 124,000-unknown block: 17.5 s and
  1 GB instead of 85 s and 2.9 GB). Walls meshed one element thick (sheets, thin tubes) keep the direct solver while
  it needs at most a quarter of the RAM (about 360,000 unknowns on 16 GB): there it is about 3 times faster (a
  141,000-unknown tube joint: 12 s instead of 43 s) and multigrid sometimes does not converge at all (a coarse
  300 x 150 x 3 mm sheet). If multigrid does not converge, the direct solver now takes over when memory allows, and
  the run notes say so. Answers are unchanged: the two solvers agree to within 1e-8. The run estimate uses the same
  choice and the new measurements.
- **Fix: thin sheet-metal parts were refused with "did not satisfy the equations".** A thin sheet's stiffness
  equations are so ill-conditioned that even its exact answer, rounded to double precision, leaves a relative residual
  above the 1e-6 limit (a 400 x 200 x 1.5 mm sheet: 7e-6), so every solver's answer was refused. A residual up to 1e-3
  is now accepted when the rest is rounding, which the backward error shows (at most 1e-14); the results check shows
  both. Parts free to move are still refused.
- **Fix: studies with more than one part failed to mesh, and round parts meshed wrongly or not at all.** A
  structural or thermal study uses every visible part unless you pick some; with two or more imported parts Gmsh
  merged them into one volume and made no elements. Imported round parts (shafts, pins, tubes, hubs: CAD exports a
  cylinder as strips running its full length) got surface meshes with edges 20 to 40 times the element size, so
  their results were wrong, and at some sizes the mesher never finished. Each part's surface is now split into its
  faces and into pieces Gmsh can remesh before meshing: every part gets its own volume, edges stay at the element
  size, and a 40 mm round bar bends within 3 % of beam theory. The faces you pick for loads and supports are the
  same as before.
- **Fix: LBM runs of cars with wheels on the road became unstable.** The Concept GT example's LBM setup stopped
  with "LBM became unstable" within its first minute. In the wedge where a tyre meets the road, the wall function
  slipped the air along a direction that does not exist there (walls on both sides); those few cells now use plain
  walls, and the run completes.
- **Faster meshes of imported parts, as accurate.** Parts imported as triangles (STL, and STEP/IGES as Veltr reads
  them) were meshed far too finely: Gmsh read curvature from the triangles and refined almost everywhere towards the
  minimum size (a flat bracket got 218,809 elements where its CAD gets 1,779; a plate with a hole 189,751 for
  2,950). Veltr now sizes them itself, like CAD: 12 elements round curved surfaces, the element size on flat ones,
  and, new, elements no larger than four times a thin wall's thickness, which on cantilever sheets 1 to 4 mm thick is
  within 0.6 % (deflection and peak stress) of elements no larger than the wall, on a half to a tenth of the unknowns
  (a 400 x 200 x 1.5 mm sheet: 8 s instead of 4.5 minutes). Flat and bulky parts mesh and solve many times faster. The
  thin-wall rule is a mesh setting (Elements per thin-wall thickness: 0.25; 1 for elements no larger than the wall;
  0 = off).
  Meshes made by earlier versions are remade on the next run.
- **LBM run-time estimates from this computer's own speed.** The estimate assumed 25 million cell updates per second
  on any computer; a 4-core PC does 12 to 15, so the drafting example's two-car run (about 3.6 h there) was estimated
  at 1.7 h. It now assumes 3.5 per core until an LBM run has been timed on the computer, then uses the measured speed
  (for the same number of threads), and says which it used.
- **Fix: an LBM run stopped before averaging showed its numbers as results.** A run ended by its time limit (or
  cancelled) during the start-up transient reported the developing flow's forces with an uncertainty, drag as
  "converged" from a handful of samples, and a note about averages. It now gives those forces no uncertainty, says
  there was nothing to judge convergence on, and its note and a critical insight say the values are not results
  and how long the full run takes on this computer.
- **Fix: OpenFOAM (RANS) runs from the app failed.** They stopped at the first line of solver output (a logging call
  with the wrong arguments), and OpenFOAM refuses folders whose path has a space, as the example projects' do
  ("Concept GT.veltr"). Cases in such folders now run in a folder without spaces and are moved into the run when
  done; the run log gets each stage's start and its warnings and errors (every line stays in the case folder). The
  Ahmed body example's RANS setup now runs end to end: Cd 0.263 at the preview preset against the measured 0.285.
- **Fix: the Concept GT's RANS setup failed in meshing.** snappyHexMesh stopped with "Point ... is not inside the mesh
  or on a face or edge": the point that marks the fluid side lay exactly on a cell face, as it did for every domain
  length and cell size Veltr offers. It is now placed inside a cell, off the faces of refined cells too.
- **Fix: RANS runs of cars with wheels on the road diverged.** The Concept GT example's run finished with Cd 2.2: in
  the wedge where each tyre meets the moving road, both walls drag air into a gap that closes to nothing, and the
  second-order convection scheme blew up there from the first iterations (377,000 m/s by iteration 10), then
  everywhere. Runs now start with first-order convection for 150 iterations (a fifth of shorter runs) and switch to
  the case's second-order schemes, as is usual for automated meshes. The Concept GT now gives Cd 0.29 and 590 N of
  downforce at 120 km/h. The Ahmed body, which converged before, is unchanged within its run-to-run spread (Cd
  0.245, was 0.242), and both runs are 10 to 20 % faster. Runs set to first order, and runs resuming from a result,
  have no start phase.
- **Fix: the RANS setup's accuracy note.** It said Cd 0.273 (−4 %) for the Ahmed body at the Standard preset, a
  result the current code does not reproduce. It now gives what this version measures: Cd 0.262 at Preview (−8 %)
  and 0.245 at Standard (−14 %) against the measured 0.285, in the setup panel, the example's note and
  docs/VALIDATION.md.
- **Fix: RANS run estimates.** Every OpenFOAM estimate showed 0 cells, no memory and 60 s (the cell count was read
  under the wrong name). Estimates now count the mesh and are calibrated on measured runs: the Ahmed body example
  7.2 minutes (measured 7.0), the Concept GT 7.7 minutes (measured 7.7) on 4 cores.
- **Fix: the Wings editor now changes the wing analysis.** Wing (vortex lattice) runs used the old "Wing elements"
  setting and ignored the Wings section, so edits there, and wing variables in an optimisation study, had no effect.
  Runs now use the Wings list; setups made before it keep working from the old setting, and a setup with no wings is
  reported before the run starts.
- **Fix: list settings are no longer overwritten.** Settings that hold a list or an object (local mesh refinements,
  torsion probe, fatigue) showed as "[object Object]", and clicking into one and away saved that text over the real
  value. They are now edited as JSON, text that does not parse is not saved (with the reason shown), and the solver
  service rejects such text from any client.

- **Sharp corners.** When the peak stress sits on a sharp inside corner, where linear elasticity has no finite
  stress, the results now say it may be a mesh effect and report the stress a short distance away: half the wall
  thickness there, or two element sizes if that is further. It appears as a warning at the top of the run's results
  (with "Show the corner" to mark it in the viewport), a "von Mises near the sharp corner" result, the
  stress-concentration insight, a run note in reports and in Claude's get_run. The peak and safety factor
  are reported as before. Checked on an L-bracket: the corner's peak climbs from 75.8 to 83.7 MPa as the mesh is
  refined, while the reading stays within 1 % and matches beam theory (58.0 MPa) within 3 %. A 4 mm fillet is not
  flagged.
- **Missing material.** A part without a material (or with an unknown one) is now reported beside the Run button
  as soon as the setup is opened, and the run refuses to start, naming the part and where to fix it. Before,
  the run started, meshed the part and only then failed. The estimate (and Claude's estimate_run) lists the same
  problems.
- **Remote force.** The load menu now offers a remote force: a force acting at a point, which can lie off the part
  (a bolt or wheel centre), carried by the picked faces as the same force plus its moment. The point is typed in
  mm or picked by clicking the part, and a marker shows it in the viewport. Checked against beam theory: 1 kN acting
  0.2 m beyond a cantilever's tip deflects it as an end load plus a 200 N·m end moment, within 1 %.
- **Hollow parts.** Sealed hollow parts now keep their inner cavity, from STEP and STL. Before, a sealed tube's
  cavity surface became a separate solid part, and the import turned every closed surface outward. A 40 × 2 mm
  steel tube weighed 5.3 kg instead of 0.596 kg (8.9×), and the outer surface alone meshed as a solid rod. A
  surface inside a closed part is now a cavity when the file winds it inward, as CAD exporters write a void. In a
  STEP solid, every inner surface is a cavity. A part sitting inside a closed body, wound like the body, stays a
  separate part. The tube now weighs 0.5956 kg from STEP and 0.5935 kg from STL (its flat facets), and its volume
  mesh fills only the walls. The import notes say when a cavity was kept.
- **Run estimate.** Structural and thermal runs now predict their element count from a surface mesh of the parts.
  That is the first step of the run's own meshing, so thin walls are counted correctly. A 25.4 × 1.6 mm tube T-joint
  is now estimated at 48,800 elements and 99 s; its mesh has 48,520 elements and the run took 91 s. The old rule
  said 1,000 elements and 5 s. The estimate is within 20 % on twelve test parts. Parts over 80,000 input triangles,
  or a part estimated while another mesh is being made, use a rougher rule that is within a factor of 2 on solid
  parts and plates; on thin curved walls such as tubes it can count half the elements the mesh gets. Time and
  memory follow the solver the run will use, and the panel names that solver and what the count is based on. Once a
  setup is meshed, the estimate shows the mesh's own count.
- **Fix: multigrid on thin walls.** On a thin-walled tube T-joint (25.4 × 1.6 mm, 290,000 unknowns), multigrid
  reached a residual of 1e-8 and then drifted back up, to 1e-4 by its 400th iteration. The last, drifted answer was
  returned without a warning. Rounding sets that floor, above the 1e-9 target. Solves now keep their best answer
  and stop once it stops improving. The tube joint solves in 86 s instead of 124 s, to a residual of 1e-8.
- **Speed on big meshes.** The app now really includes pyamg (multigrid). It was installed for the build but could
  not be imported in the app, because PyInstaller left out the package metadata pyamg reads at import. So structural
  models above 150,000 unknowns fell back to the slow Jacobi-CG solver. Measured on a cantilever (4 cores): 159,000
  unknowns in 14 s instead of 38 s; 416,000 unknowns in 39 s with 2.3 GB. The app's self-test now runs a multigrid
  solve, so a package without it fails its build. Without pyamg (from source), the run notes say which solver was
  used. Every solve now reports progress: iterations and residual for iterative solvers, time spent for direct ones.
  A long iterative solve can be cancelled.
- **Solver safety.** A structural solve that did not finish now fails with a message saying so, instead of showing
  its numbers as a result. This covers an iterative solve that stops at its iteration limit (the Jacobi-CG fallback
  used to ignore it), and any solve whose answer does not satisfy the equations, such as a part the supports do not
  hold in every direction. Every static, thermal-stress, buckling and tube-frame result now shows a Checks section:
  the equations' residual and that the support reactions balance the applied loads within 1 % (forces and moments).
  The checks are also in reports and in what Claude reads.
- **Fix: changed loads re-run.** Changing a setup's loads, supports, thermal conditions, analysed parts, reported
  object, probes or hardpoints now marks its earlier runs out of date, and the next run computes instead of reusing
  the stored result. Before, such a run could return the result of the old loads from the cache. Existing structural,
  thermal and kinematics runs show as out of date once after updating.

## [0.3.2]

Use Veltr from Claude.

- **MCP server:** `veltr-cli mcp` (or `veltr mcp` from source) lets Claude Desktop, Claude Code and other MCP clients
  use Veltr. It has 27 tools: open or create projects, import models, inspect them and set part roles and materials,
  create vehicles, setups and studies, estimate and run simulations, wait for runs, read results and charts, compare
  runs, and save HTML reports.
- **Settings → Claude:** adds Veltr to Claude Desktop in one click. The rest of Claude Desktop's config is kept, with
  a copy of the old file. The page also shows the command for Claude Code and the configuration for other clients.
- **Works in the open window:** when Veltr is open, Claude works in it, and each change and run shows as it happens.
  When it is closed, Claude starts Veltr's engine without a window.
- **Results stay real:** every number Claude gets comes from a solver run, with the solver, its validation status,
  fidelity note and assumptions. Claude is told to report only those numbers, with units, and that results are not a
  safety certification. Charts sent to Claude are thinned to 200 points, keeping each stretch's highest and lowest
  value, and each series' exact minimum and maximum is sent with them.
- **Tracks:** a track with surveyed edges reports its measured width range (Nordschleife 6.5 to 14.8 m, 8.9 m
  typical) instead of one width.
- **Self-test:** the installers' start-up check now also checks the MCP server and that `veltr-cli` is where
  Settings tells Claude to find it.
- **Releases:** a release can now go out without a package whose build GitHub never started. The **release-add**
  workflow then builds that package and adds it to the release; this was first needed for 0.3.1 on Apple Silicon.

## [0.3.1]

The Nordschleife, measured. Its width, kerbs, height and banking now come from the state survey of
Rhineland-Palatinate: 0.2 m aerial photos (2023) and a 1 m lidar terrain model (2025).

- **Width:** the road edges are measured every metre between the painted edge lines: 8.9 m typically, 7.6 to
  12.0 m (5–95 %), wider at hairpins such as Wehrseifen. The vehicle model, the automated drivers' racing line and
  the 3D view use the width at each point; a wheel past the edge is on the grass there.
- **Kerbs:** 128 real kerbs found by their red-and-white block pattern, 4.7 km on the left and 3.9 km on the right,
  typically 1.0 m wide. A wheel is on a kerb only where the track has one, and the 3D view draws them there.
- **Height and banking:** from the lidar instead of a 30 m satellite model. The range is 293 m (published 300 m), the
  steepest 50 m are 14.9 % up and 13.4 % down (the old profile gave 22.6 % up), and the crests at Pflanzgarten,
  Sprunghügel and Flugplatz are in it. The Karussell is banked up to 10°, and corners such as Aremberg have their
  measured crossfall.
- **Centreline:** moved onto the middle of the road; the mapped line was 0.75 m off on average and up to 4.2 m.
- **Not surveyed:** where an edge is hidden by deep tree shade or an overpass it is placed from the other edge (those
  stretches are listed in the track's notes). The five bridge decks are interpolated, and the kerbs' height profile
  and the road's roughness are Veltr's. Other tracks keep their constant width and rule-placed kerbs.
- **Known issue:** on the measured Nordschleife the optimal automated driver goes off once a lap with the coupe
  template (Schwedenkreuz–Aremberg, Breidscheid), with laps of about 9:25. It already ran wide at Schwedenkreuz on
  the 0.3.0 track and recovered there. Its line holding near the limit needs work.

Data: ©GeoBasis-DE / LVermGeoRP 2023 and 2025, Data licence Germany – attribution – 2.0; map data © OpenStreetMap
contributors, ODbL. How every number was measured: `veltr/vehicle/tracks/README.md`.

## [0.3.0]

The virtual proving ground: drive the car yourself, or have automated drivers test it, on the same vehicle physics.

- **Driving simulator** (Proving ground → Drive):
  - A time-domain vehicle model: body motion with heave, roll and pitch, four unsprung masses, combined-slip tyres
    with temperature, aero with wind, engine, clutch, gears, differentials, brakes, ABS and traction control. It uses
    the vehicle's own geometry, weight distribution, suspension, tyres, aero and powertrain.
  - A 3D view of the track with the car's imported model (steering, spinning wheels, body roll and pitch), five
    cameras, and a HUD with timing, delta to a reference lap or ghost car, tyre temperatures, pedals, steering,
    force feedback, gear, rpm and g-g.
  - Keyboard, controller, or a steering wheel with pedals and shifter (Thrustmaster T300RS and others): bind each
    control by moving it, set the wheel rotation (up to 1080° on a T300RS), and tune the force feedback. The force is
    the model's steering torque from the tyres' aligning moment and the caster trail.
  - Automatic, sequential or H-pattern gearbox, with an automatic or pedal clutch (the engine can stall).
- **Automated drivers:** beginner, intermediate, advanced, professional and optimal. They differ in reaction time,
  consistency, racing line, braking and throttle control, and make and recover from mistakes. Each learns the car lap
  by lap; the results report **how long each driver took to get used to the car** (laps, driving time, distance and
  lap time gained).
- **Automated tests:** repeated runs across tracks, weather (dry to ice, wind) and vehicles. They score drivability,
  stability, predictability, difficulty, mistake recovery and overall performance, each with its rule. Engineering
  findings name the corner and phase. Suggested changes (brake balance, anti-roll bars, differential, gearing, aero
  balance) are checked by driving the changed car again.
- **Telemetry and lap comparison:** every lap is saved with full telemetry. Compare up to four laps (yours or the
  automated drivers') for speed, time gained and lost, pedals, steering, lateral acceleration, sideslip and gear.
- **Nordschleife:** the Nürburgring Nordschleife as a built-in track, from its OpenStreetMap centreline (within 0.3 %
  of the published lap length), with its named sections shown while driving and in the results. Its elevation
  profile is approximate (a 30 m satellite surface model): the big climbs and descents are right, but short crests
  and compressions are not in it, and width, banking and kerbs are assumed. See the track's notes in the app.
- Every result says what is calculated by the vehicle model, what comes from the model of a driver, and what is a
  scoring judgement. The results are engineering estimates, not a safety certification.

Also in this release:

- The automated drivers steer along the direction the car is travelling, not where its nose points. At speed the
  two differ by the body's sideslip, which held them a metre or more wide of their line. On the narrow Nordschleife
  that was enough to put wheels on the grass.
- The automated drivers slow for crests, where the tyres lose load.
- Veltr stops on Ctrl+C and on a system shutdown again once a game controller or wheel has been looked for. The
  controller library had taken over those signals.

## [0.2.1]

Fixes for updating on Windows.

- Opening Veltr while an update was installing (from its shortcut or the taskbar) could stop with
  "No module named 'veltr'". The installer copied Veltr.exe first and its program files after it, so Veltr could start
  from a half-copied folder. It now copies Veltr.exe last.
- A small window shows that Veltr is updating and will open again by itself.
- If a new version doesn't start, the previous one is put back without the risk of ending up inside the failed copy's
  folder.
- The new version starts as a program of its own, without the old copy's launcher settings.

## [0.2.0]

- **Import:**
  - A car exported as one mesh (a single STL, an OBJ without groups) now comes in as its separate bodies.
  - 3MF component trees keep their transforms; glTF and GLB are read with their node tree; STEP surfaces outside
    solids become one part per connected surface body.
  - Structural and thermal meshing of STEP models works again.
- **Model workspace:**
  - *Find wheels* names the four wheels, attaches rims, discs and bolts to them, and makes the caliper a brake
    part.
  - Select parts in the viewport or outline, then isolate, rename, group, split, merge or delete them.
  - Every part edit is a revision that can be reverted, and re-importing a file replays the edits.
- **Vehicle components:**
  - Parts can be assigned as wheel, brake disc or caliper, engine, gearbox, differential, seat, fuel tank, battery,
    body panel and more, each with its own settings (torque curve, gear ratios, caliper pistons, tank fill).
  - Components build or update the vehicle's mass, centre of gravity, wheelbase, brakes and powertrain.
- **Vehicles workspace:**
  - Start a vehicle from a template and edit it with live characteristics (ride frequency, understeer gradient,
    roll gradient, power-to-mass, top speed).
  - Tracks and roads with grade and banking, shown in plan, elevation, banking and curvature charts.
- **Road scenarios:**
  - Cornering at the limit, with braking or throttle mid-corner.
  - Hill climbing, hill starts, parking-brake hold and long descents with brake temperatures.
  - Ride over ISO 8608 roads with ISO 2631 comfort, bumps and potholes.
  - Dry, wet, gravel, snow and ice surfaces for lap, performance and brake simulations.
- **Engine sound:**
  - Play back recorded engine loops, any number of them, placed by engine speed.
  - A physical sound model computed from the engine, exhaust, intake and drivetrain design (firing order, pipe
    lengths and diameters, mufflers and resonators, gear ratios, turbo). It runs in real time with lap and
    straight-line playback. Its method, checks and limits are in docs/SOUND_MODEL.md.
- **Flow display in Analytics:**
  - Velocity arrows round the body or on a slice, with adjustable density and scale.
  - Streamlines with a choice of rake density, and particles moving at the local air speed.
  - Contour lines of the surface field (pressure coefficient) and of the slice.
- **Live run view:** a lattice Boltzmann run shows its drag and lift coefficients, the averaging window's
  convergence and the flow round the body (arrows and an optional centre-plane slice) while it computes. OpenFOAM
  runs show their coefficients at each written solution.
- **Copy stats:** copy every value of a model, part, component, vehicle, run or the whole project to the clipboard as
  a table.
- Deleting anything asks first and lists what depends on it.

## [0.1.0]

First release.

- **CAD and geometry:** import of STEP and IGES (OpenCASCADE via Gmsh), STL, OBJ, PLY, OFF and 3MF. Repair, mass
  properties, sections, voxelisation and volume meshing.
- **Aerodynamics:**
  - OpenFOAM RANS: case generation, run and result reading. Validated on the Ahmed body.
  - Vortex-lattice method for wings, validated for attached flow.
  - Built-in lattice Boltzmann solver, experimental.
  - Multi-body scenes, ground effect and drafting.
- **Structural:** linear static, modal and buckling analysis with Veltr's FEM or CalculiX, frame analysis,
  composites (CLT) and fatigue.
- **Heat transfer:** steady and transient conduction, convection and radiation.
- **Vehicle:** Magic Formula tyres, suspension kinematics, powertrain, quasi-steady lap simulation, straight-line
  performance and brake temperatures.
- **Studies:** design of experiments, sensitivity, NSGA-II and Bayesian optimisation, comparisons, and HTML reports.
- **Workstation UI:** projects, model inspection, environment setup, simulation, analytics and design optimisation
  workspaces, with result fields, legends, probes and convergence plots.
- **Settings page:** general, compute, solvers, display, updates, storage and about.
- **Updater:** stable and beta channels, verified downloads, automatic rollback when a new version fails to start, and
  *Switch back* to the previous version.
- **Installers:**
  - Windows: per-user, no administrator rights.
  - macOS 12.3+: Apple Silicon and Intel, signed ad hoc on install.
  - One-line install, update and uninstall commands, plus build-from-source scripts.
- **Self-test:** `veltr --self-test` runs after every install and update.

The virtual proving ground (real-time driving) isn't in this release. The lap and straight-line simulations cover
vehicle performance for now.
