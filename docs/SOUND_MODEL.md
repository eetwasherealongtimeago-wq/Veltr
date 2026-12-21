# Vehicle sound model

Veltr generates a vehicle's sound from its hardware rather than playing recordings. The cylinders are simulated
every sample. Their exhaust and intake pulses travel through the pipes as pressure waves. Gear whine, turbo and tyre
noise follow from the shaft speeds, tooth counts and blade passing. The result is then carried to a listener
(cabin, behind the car, roadside or engine bay).

Change a part and the sound changes for a physical reason. A longer tailpipe moves the pipe resonances. A
chambered muffler removes the bands its chambers reflect. A flat-plane crank evens out each bank's pulses. A
straight-cut gearbox whines at its mesh frequency. Nothing in the model scales the pitch or volume of a stored
sound.

The model is TypeScript in `frontend/src/sound/synth/`. It runs in an AudioWorklet on the browser's audio thread,
and the same code runs in Node for the automated checks (`npm test` runs `frontend/scripts/check-synth.mjs`). The
editable settings, their defaults and the values taken from the vehicle are in `veltr/vehicle/sound_design.py`.

## Method

### Pipes: digital waveguides (1-D plane waves)
Each pipe is a pair of fractional delay lines, one for each direction of travel (Smith). Its length in samples
comes from the local speed of sound, which is set by the gas temperature along the exhaust; the gas cools with
distance from the port.

- **Junctions** (area changes, branches, chambers) scatter waves by conservation of volume velocity. The junction
  pressure is p<sub>J</sub> = (2 Σ Y<sub>i</sub> p<sub>i</sub><sup>+</sup> + q) / Σ Y<sub>i</sub>, with
  admittance Y = A / (ρc).
- **Wall losses:** Kirchhoff viscous and thermal boundary-layer losses, ∝ √f / (radius). Packing in absorptive
  mufflers adds a further loss.
- **Flow losses at area changes:** pressure-loss coefficient ½ M (1 − σ)², where σ is the area ratio. This damps
  the resonances at higher flow, as in a running exhaust.
- **Open ends:** the Levine–Schwinger reflection, with end correction 0.6133 a and a one-pole low-pass for the
  frequency dependence, reduced by mean flow (factor (1 − M)/(1 + M)). An open end radiates as a monopole,
  p = ρ/(4πr) dU/dt.

What is built from these pieces:

- **Exhaust:** headers (log manifold, equal-length, tri-Y or unequal), turbine, downpipe, catalyst, bank crossover
  (Y, H or X pipe), resonator (straight-through, quarter-wave side branch or Helmholtz), muffler (none,
  straight-through absorptive, chambered reflective, turbo), optional bypass valve, and one or two tailpipes.
- **Intake:** individual throttle bodies, or plenum + throttle + duct + compressor + airbox, or an open cone.

### Cylinders: single-zone model, every sample
For each cylinder the model integrates:

- slider-crank volume;
- valve lift and flow area from the cam timing;
- compressible orifice flow through the valves, capped at choked flow;
- Wiebe heat release (a double Wiebe for diesel);
- residual-gas fraction, which rises at low manifold pressure;
- rpm-dependent wall heat loss.

The valve flow is solved implicitly against the pipe it opens into: the pipe acts as a Thevenin source
(open-circuit pressure plus wave impedance). This keeps the coupling stable at audio rates, and the pipe pressure
waves feed back into breathing (ram and scavenging effects).

Other engine-wide parts:

- **Firing order:** from the crank layout (`layouts.ts`). Inline engines fire evenly. A cross-plane V8 fires each
  bank at 90/180/270/180°; a flat-plane V8 fires each bank every 180°. Boxer, V6, V10, V12, rotary and others are
  also covered.
- **Manifold pressure:** a filling and emptying model. Compressible flow through the throttle (progressive pedal
  map, butterfly area 1 − cos θ, idle air leak) is balanced against the engine's breathing.
- **Exhaust temperature:** from a port heat-loss model, so idle runs cooler than full load (686 °C vs 798 °C in
  the checks below).

### Turbocharger and supercharger
- **Boost:** sets the compressor pressure ratio.
- **Shaft speed:** from compressor work, U₂ = √(c<sub>p</sub> T₁ (PR<sup>0.286</sup> − 1) / ψ) and
  N = U₂ / (π D₂), with ψ = 0.65. Wheel sizes are D₂ = 45, 58 or 72 mm.
- **Spool:** the shaft lags behind the boost asked for, according to its inertia.
- **Sound:** a whistle at shaft order and blade-pass order. Blow-off valve venting on lift-off and compressor
  surge are included.
- **Superchargers:** rotor lobe-pass whine.

### Drivetrain
- **Gear whine:** at the tooth-mesh frequency of each loaded gear pair. The source is transmission error (Mark).
  Straight-cut gears have a much larger first harmonic than helical gears.
  - Tooth counts come from the ratios: a layshaft box (longitudinal) or input/output pairs (transverse).
  - A direct-drive gear, ratio ≈ 1, loads no layshaft pair.
  - The final-drive pinion is on the output shaft.
  - Automatic: planetary sets. CVT: chain pin pass. EV: two-stage reduction.
- **Shifts:** shift time depends on the gearbox type; a clunk sounds on engagement.
- **Electric drive:** pole-pass orders and inverter switching tones at the PWM carrier frequency.

### Other sources
- **Engine block:** structural modes excited by combustion pressure rise and valve closing. Diesel combustion is
  markedly louder through the block.
- **Outlet flow noise:** broadband, Strouhal-scaled, rising steeply with gas velocity (Lighthill scaling).
- **Tyres:** road roar, tread-pattern noise and the tyre air-cavity mode, f ≈ c / (π D<sub>mean</sub>).
- **Wind:** level ∝ U³.

### Propagation to the listener
Each source group follows its own path to each ear:

- **Doppler shift:** a time-varying delay line.
- **Spreading:** 1/r.
- **Ground:** an image source for the ground reflection (asphalt or grass).
- **Air absorption:** a low-pass that falls with distance.
- **Body shadow:** diffraction round the body, computed from how much of the straight line from source to ear
  passes through the body.

Inside the cabin, each group passes through panels with a mass-law transmission loss (rising about 6 dB per
octave above a panel-dependent corner), plus a seal-leak path. The cabin's first standing waves (boom at c/2L) and
an early reflection are added after that.

**Meters:** the panel shows A-weighted levels (IEC 61672 weighting) at the listener, overall and per source
group.

### Response chart
The *Exhaust and intake response* chart is the system's transfer function: radiated pressure at 1 m per unit
volume velocity injected at the port, computed from an impulse through the same waveguide network. The firing
frequency and its harmonics are marked on it. A resonance that lines up with a strong firing harmonic is a booming
speed; a notch there means that harmonic is cancelled.

## Checks

`npm test` runs these on every build (`frontend/scripts/check-synth.mjs`). Values are from the current model.

| Check | Expected | Result |
|---|---|---|
| Closed–open pipe resonances | (2n − 1)c / 4(L + 0.61a), within 1.5% | errors 1.12–1.13% |
| Expansion-chamber transmission loss, area ratio 16 | 10 log(1 + ¼(m − 1/m)² sin² kL), within 1 dB | exact to 0.1 dB at 100, 200, 286, 400, 500 Hz |
| Quarter-wave side branch | notch at c/4L = 286.0 Hz | 285.0 Hz, 48 dB deep |
| Firing intervals | V8 cross-plane 90/180/180/270 per bank, flat-plane 180 | as expected |
| Petrol full load, 4000 rpm | peak cylinder pressure 40–95 bar, manifold ≈ 1 bar | 53 bar, 1.01 bar |
| Petrol idle manifold pressure | 0.2–0.5 bar | 0.36 bar |
| Turbodiesel full load, 2500 rpm | peak cylinder pressure 80–200 bar | 118 bar |
| Turbo, 1.0 bar boost asked | boost within 0.2 bar; whistle 1.2–4.5 kHz | 0.99 bar, 103 krpm, 1714 Hz |
| Turbo wheel size | smaller wheel spins faster for the same boost | 133 > 103 > 80 krpm |
| Muffler | chambered < straight-through < none | 71 / 83 / 94 dB(A) |
| Quarter-wave resonator tuned to 100 Hz | firing harmonic attenuated, the second not | −19.4 dB and −2.3 dB |
| V8 exhaust, true duals | cross-plane has strong odd orders, flat-plane does not | −19 dB vs −42 dB re firing order |
| Part throttle | exhaust quieter at low manifold pressure | 60 vs 68 dB(A) |
| Idle block noise | diesel louder than petrol | 24 vs 10 dB(A) |
| Cabin | quieter and darker than outside for the same source | 55 vs 72 dB(A); −58 vs −32 dB of 0.5–5.5 kHz re 20–500 Hz |
| Gear whine | straight-cut louder than helical; mesh frequency from tooth counts | 63 vs 40 dB(A); 789.5 Hz as predicted |
| Direct drive | no layshaft mesh in a 1.00 gear | none |
| Pass-by Doppler | frequency ratio (c + v)/(c − v) | 1.153 vs 1.153 |
| Stability | 24 random designs and controls stay finite | 0 failures |
| Speed | faster than real time | i4 ≈ 5×, V12 twin turbo ≈ 3× real time on one core of the test machine |

## Limitations

- **Plane waves only.** The pipes carry 1-D plane waves. Cross-modes in large mufflers and chambers (above about
  1.84 c / (π D), typically 1–2 kHz in a 200 mm muffler) are not modelled, so muffler behaviour at high frequency
  is approximate.
- **No convection by mean flow.** The mean flow damps waves at area changes and open ends, but does not convect
  them, and there is no nonlinear steepening of large pulses.
- **Simplified cylinders and manifold.** The cylinders are single-zone and the intake manifold is a quasi-steady
  filling volume. Knock, cycle-to-cycle combustion variation (beyond a small fixed per-cylinder trim) and detailed
  injector or valvetrain noise are not modelled.
- **Empirical structure and cabin.** Block, gearbox-housing and body transmission are modal or mass-law
  approximations with representative constants, not a structural model of your vehicle.
- **Levels are estimates.** Absolute levels are model estimates for comparing designs. They are not measurements,
  not a pass-by noise test (e.g. ECE R51) and not a certification of any kind. Relative changes between designs
  are more reliable than absolute dB values.
- **Inputs drive the result.** Pipe lengths and diameters default to typical values for the engine and the
  vehicle's size. Enter the real dimensions to hear your design.

## References

- J. O. Smith III, *Physical Audio Signal Processing*, W3K Publishing, 2010 (digital waveguides, scattering
  junctions, fractional delay).
- H. Levine, J. Schwinger, "On the radiation of sound from an unflanged circular pipe", *Physical Review* 73,
  383–406, 1948.
- D. H. Keefe, "Acoustical wave propagation in cylindrical ducts: transmission line parameter approximations for
  isothermal and nonisothermal boundary conditions", *J. Acoust. Soc. Am.* 75, 58–62, 1984.
- M. L. Munjal, *Acoustics of Ducts and Mufflers*, 2nd ed., Wiley, 2014 (expansion chambers, side-branch and
  Helmholtz resonators, flow effects).
- J. B. Heywood, *Internal Combustion Engine Fundamentals*, McGraw-Hill, 1988 (Wiebe heat release,
  filling-and-emptying models, residual gas, heat transfer).
- S. L. Dixon, C. A. Hall, *Fluid Mechanics and Thermodynamics of Turbomachinery*, 7th ed., Butterworth-Heinemann,
  2014 (compressor work and tip speed).
- W. D. Mark, "Analysis of the vibratory excitation of gear systems: basic theory", *J. Acoust. Soc. Am.* 63,
  1409–1430, 1978 (transmission error).
- M. J. Lighthill, "On sound generated aerodynamically. I. General theory", *Proc. R. Soc. Lond. A* 211,
  564–587, 1952.
- L. L. Beranek, I. L. Vér (eds.), *Noise and Vibration Control Engineering*, 2nd ed., Wiley, 2006 (mass law,
  panel transmission).
- ISO 9613-1:1993, *Attenuation of sound during propagation outdoors: calculation of the absorption of sound by the
  atmosphere*.
- IEC 61672-1:2013, *Sound level meters: specifications* (A-weighting).
- S. Baldan, H. Lachambre, S. Delle Monache, P. Boussard, "Physically informed car engine sound synthesis for
  virtual and augmented environments", IEEE VR workshop on Sonic Interactions for Virtual Environments, 2015.
