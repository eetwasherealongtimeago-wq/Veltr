# Changelog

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
