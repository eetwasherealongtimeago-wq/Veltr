# Changelog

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
