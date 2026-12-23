# Veltr

Veltr is a desktop workstation for engineering simulation, focused on automotive design and general mechanical
engineering. It imports CAD from Autodesk Fusion and other tools (STEP, IGES, STL, OBJ, PLY, OFF, 3MF), and runs:

- **Aerodynamics:** OpenFOAM RANS, a built-in lattice Boltzmann solver, and a vortex-lattice method.
- **Structural analysis:** stress, modes and buckling, with its own FEM solver or CalculiX.
- **Tube frames:** space-frame chassis from joints and tubes (or CSV): stress, movement, buckling and torsional
  stiffness per tube.
- **Heat transfer:** steady and transient.
- **Vehicle analyses:** tyres, suspension kinematics, powertrain, lap time and brake temperatures.
- **Studies:** optimisation and design comparison.

Everything runs locally, with no accounts and no paid services.

Every result carries a status: **validated**, **verified estimate** or **experimental**. The status is based on the
benchmarks in [docs/VALIDATION.md](docs/VALIDATION.md). Each comparison there is an automated test. Validation covers
the stated conditions only.

> **Veltr results are engineering estimates, not safety certification.** Anything safety-relevant still needs physical
> testing and qualified review.

## Install

**Windows 10/11 (x64).** Paste into PowerShell:

```powershell
irm https://github.com/eetwasherealongtimeago-wq/Veltr/releases/latest/download/install.ps1 | iex
```

**macOS 12.3 or later (Apple Silicon or Intel).** Paste into Terminal:

```sh
curl -fsSL https://github.com/eetwasherealongtimeago-wq/Veltr/releases/latest/download/install.sh | sh
```

Neither needs administrator rights, and neither changes a security setting. Each script:

1. Downloads the build for your computer from this project's GitHub releases, with the release's `SHA256SUMS.txt`.
   It stops if the checksum differs.
2. Installs for your user account only:
   - **Windows:** `%LOCALAPPDATA%\Programs\Veltr`, with a Start menu shortcut and an entry in
     *Settings → Apps*.
   - **macOS:** `~/Applications/Veltr.app`.

   On macOS the app is signed ad hoc on your Mac (Apple Silicon needs a signature to run anything). Files downloaded
   with `curl` aren't quarantined, so Gatekeeper stays on and there is no "Open Anyway" step.
3. Starts Veltr once in a hidden self-test before it reports success. The self-test covers the numerical libraries, a
   small structural solve checked against beam theory, the CAD kernel, the local server and the window toolkit. On
   macOS, if a reinstall fails this check, the previous copy is put back.

Options:

| | Windows (set before running) | macOS (after `sh -s --`) |
|---|---|---|
| A specific version | `$env:VELTR_VERSION = '0.1.0'` | `--version 0.1.0` |
| The newest beta | `$env:VELTR_CHANNEL = 'beta'` | `--beta` |
| Uninstall | `$env:VELTR_UNINSTALL = '1'` | `--uninstall` |
| …and delete settings, caches and logs | also `$env:VELTR_PURGE = '1'` | `--uninstall --purge` |

For example: `curl -fsSL …/install.sh | sh -s -- --beta`.

### If the install stops

- **"Windows protected your PC" or Smart App Control.** The Windows build isn't code-signed yet. SmartScreen offers
  *More info → Run anyway*. Smart App Control (Windows 11) blocks unsigned apps outright. It can only be turned off,
  not bypassed, so either use a PC where it is off, or build from source (below).
- **No window opens on Windows.** Veltr's window uses the Microsoft Edge WebView2 Runtime, which comes with Windows 11
  and current Windows 10. Without WebView2, Veltr opens in your web browser instead. Install the Evergreen runtime from
  Microsoft to get the app window.
- **Checksum mismatch.** The download was damaged or changed on the way. Nothing was installed, so run the command
  again.
- **The self-test failed.** The script prints the failing check. The full report and logs are in the data folder
  (below). Please include them when you report the problem.

## Updates

Open **Settings → Updates** (the sliders button at the top right, or Ctrl+,).

- **Checking.** Veltr checks GitHub for a new release about once a day. Turn that off there, or choose the **Beta**
  channel to get pre-releases.
- **Installing.** Veltr downloads the update, checks it against the release's `SHA256SUMS.txt`, then quits, installs
  it and starts again.
- **Automatic rollback.** If the new version doesn't report a successful start within 90 seconds, the previous version
  is put back. Veltr tells you so the next time it opens.
- **Switch back.** The version you updated from is kept, and *Switch back* returns to it.

Running the install command again also updates.

## Use Veltr with Claude

Claude Desktop and Claude Code can use Veltr through its MCP server (Model Context Protocol). With it, Claude can open
and create projects, import CAD and mesh files and set part roles, create vehicles and setups, estimate and run
simulations, read results and charts, compare runs, save HTML reports and run design studies. It uses the same solvers
you do.

- **Claude Desktop:** in Veltr, open **Settings → Claude** and choose *Add to Claude Desktop*, then quit Claude Desktop
  and open it again. Only Veltr's entry in Claude Desktop's config is changed, and a copy of the old file is kept.
- **Claude Code:** **Settings → Claude** shows a `claude mcp add ...` command for this computer. Run it once in a
  terminal.
- **Other MCP clients:** start `veltr-cli mcp` from the install folder; it talks over stdio. **Settings → Claude** shows
  the configuration to paste.

When the Veltr window is open, Claude works in it, and you see its projects, setups and runs appear as it goes. When
the window is closed, Claude starts Veltr without a window; runs started that way stop when Claude ends the
connection, so open Veltr for long runs. The window finds itself for this through `session.json` in the data folder:
its local port and session token, readable only by you, removed when it quits.

Every number Claude receives comes from a run of one of Veltr's solvers, together with the solver, its validation
status, fidelity note and assumptions. The server tells Claude to report only those numbers, with units, and to say
that results are not a safety certification. Your MCP client asks before Claude uses a tool unless you allow it, and
deleting or cancelling is marked as destructive.

## Uninstall

You can uninstall in any of these ways:

- In the app: **Settings → Storage and data → Uninstall**.
- From the command line: `veltr-cli --uninstall`. It is in the install folder; on macOS that is
  `Veltr.app/Contents/MacOS/`.
- With the install script options above.
- On Windows, from *Settings → Apps*.

Add `--purge` (or tick the box in the app) to also delete settings, caches and logs. Your projects are never deleted.

## Where things are

| | Windows | macOS |
|---|---|---|
| App | `%LOCALAPPDATA%\Programs\Veltr` | `~/Applications/Veltr.app` |
| Settings, logs, kept previous version | `%LOCALAPPDATA%\Veltr` | `~/Library/Application Support/Veltr` |
| Caches (results, compiled kernels) | `%LOCALAPPDATA%\Veltr\cache` | `~/Library/Caches/Veltr` |
| Projects (default) | `Documents\Veltr Projects` | `~/Documents/Veltr Projects` |

*Settings → Storage and data* lists these folders, with a button to open each one. Projects are folders you can
move, copy or back up. Veltr keeps automatic backups inside each project.

## External solvers

Veltr has its own solvers for every analysis type. Two external solvers add capabilities:

- **OpenFOAM (ESI, openfoam.com)** runs the RANS CFD setups.
  - **Windows:** install it in WSL2. In an Ubuntu WSL terminal: `sudo apt install openfoam2406-default`. Veltr finds
    it through `wsl`. If it lives elsewhere, set its `bashrc` in *Settings → Solvers*.
  - **macOS / Linux:** source OpenFOAM's `bashrc` before starting Veltr, or set its path in *Settings → Solvers*.
  - The Foundation fork (openfoam.org) uses a different case format and isn't supported.
- **CalculiX (`ccx`)** is an alternative structural solver, used to cross-check Veltr's own FEM. Veltr looks for it
  on `PATH`, in WSL, or at the path set in *Settings → Solvers*.

Gmsh (meshing and STEP/IGES via OpenCASCADE) is included in the app. *Settings → Solvers* shows what was found.

## Hardware

Veltr is developed for an 8-core or larger laptop/desktop CPU with 16 GB of RAM and a discrete GPU; the reference
machine is an i7-12800H with an RTX 3070 Ti (8 GB).

- **Solvers.** All of Veltr's own solvers run on the CPU and use every core. The lattice Boltzmann solver is
  JIT-compiled with numba. A GPU solver backend isn't available yet.
- **Viewport.** The 3D viewport uses the GPU through WebGL2.
- **Visual quality.** You set visual quality (*Settings → Display*) separately from simulation accuracy.
- **Accuracy presets.** Every simulation has *Preview*, *Standard*, *High fidelity* and *Custom* presets. The run
  estimate shows the expected time and memory before you start.

## Build from source

You don't need to wait for a release: these build the current source on your computer and install it with the
scripts above. You don't need Xcode, Visual Studio or administrator rights. Allow 5–15 minutes and about 3 GB of free
space.

```powershell
irm https://raw.githubusercontent.com/eetwasherealongtimeago-wq/Veltr/HEAD/scripts/build-install.ps1 | iex
```

```sh
curl -fsSL https://raw.githubusercontent.com/eetwasherealongtimeago-wq/Veltr/HEAD/scripts/build-install.sh | sh
```

Each script downloads [uv](https://github.com/astral-sh/uv) (checked against its published SHA-256), which provides
Python 3.12 for the build. The Windows script also fetches NSIS if `makensis` isn't installed, checked against a
pinned SHA-256. The build folder is deleted afterwards. Set `VELTR_REF` (Windows) or pass `--ref <branch|tag|commit>`
(macOS) to build something other than the default branch.

By hand, from a checkout:

```sh
python -m pip install ".[all]" pyinstaller certifi   # Python 3.11–3.13
python packaging/build.py --self-test                 # Windows also needs NSIS (makensis)
```

`dist/` then holds `Veltr-<version>-win-x64-setup.exe` or `Veltr-<version>-mac-<arch>.zip`. On macOS, builds meant
for other Macs should install wheels for macOS 12.3: set `MACOSX_DEPLOYMENT_TARGET=12.3` and use
`uv pip install --python-platform <arch>-apple-darwin`. `build.py` refuses to package a native file that needs a newer
macOS than that.

## Run from source (development)

```sh
python -m pip install -e ".[all,dev]"
python -m veltr                    # the app (native window, or --browser)
python -m veltr serve --open       # the local server only, in your browser
python -m veltr examples           # example projects: Concept GT, Ahmed body, drafting, beam, brake disc
python -m veltr run <project> <setup> --preset standard --report out.html   # headless run with a report
python -m pytest -m "not slow"     # quick tests; -m slow runs the validation benchmarks
```

The web UI lives in `frontend/` (React, TypeScript, Three.js). Use `npm run dev` there for a live-reloading UI
against `veltr serve`. `npm run build` writes `veltr/web/dist`, which is committed so the Python package works
without Node.js.

## Releasing

1. Raise the version in `pyproject.toml` and `veltr/__init__.py`, and add a section to `CHANGELOG.md`.
2. Push a tag `v<version>`, or run the **release** workflow from the Actions tab.
3. The workflow builds the Windows, Apple Silicon and Intel Mac packages. On each platform it installs the package
   with the install scripts, runs its self-test and uninstalls it again.
4. It then publishes the packages with `install.sh`, `install.ps1` and `SHA256SUMS.txt`. Versions with a hyphen
   (`0.2.0-beta.1`) are published as pre-releases, which the Beta update channel picks up.
5. A package that fails its build or self-test stops the release. A package whose build never ran (GitHub had no
   machine free for it) does not: the release goes out without it, its notes say so, and the **release-add**
   workflow starts on the new tag to build that package and add it, with its checksum. If that build cannot get a
   machine either, run **release-add** again from the Actions tab on the release's tag.
