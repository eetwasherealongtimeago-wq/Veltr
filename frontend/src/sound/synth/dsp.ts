/** Small filters and helpers used by the sound model. All work sample by sample and keep their own state. */

export class Biquad {
  b0 = 1; b1 = 0; b2 = 0; a1 = 0; a2 = 0;
  private z1 = 0; private z2 = 0;
  static lowpass(fs: number, f: number, q = Math.SQRT1_2) { return new Biquad().setLowpass(fs, f, q); }
  static highpass(fs: number, f: number, q = Math.SQRT1_2) { return new Biquad().setHighpass(fs, f, q); }
  static bandpass(fs: number, f: number, q: number) { return new Biquad().setBandpass(fs, f, q); }
  static peak(fs: number, f: number, q: number, db: number) { return new Biquad().setPeak(fs, f, q, db); }
  private set(b0: number, b1: number, b2: number, a0: number, a1: number, a2: number) {
    this.b0 = b0 / a0; this.b1 = b1 / a0; this.b2 = b2 / a0; this.a1 = a1 / a0; this.a2 = a2 / a0;
    return this;
  }
  private w(fs: number, f: number) { return (2 * Math.PI * Math.min(Math.max(f, 1), 0.47 * fs)) / fs; }
  setLowpass(fs: number, f: number, q = Math.SQRT1_2) {
    const w = this.w(fs, f), c = Math.cos(w), al = Math.sin(w) / (2 * q);
    return this.set((1 - c) / 2, 1 - c, (1 - c) / 2, 1 + al, -2 * c, 1 - al);
  }
  setHighpass(fs: number, f: number, q = Math.SQRT1_2) {
    const w = this.w(fs, f), c = Math.cos(w), al = Math.sin(w) / (2 * q);
    return this.set((1 + c) / 2, -(1 + c), (1 + c) / 2, 1 + al, -2 * c, 1 - al);
  }
  /** Band-pass with 0 dB gain at the centre. */
  setBandpass(fs: number, f: number, q: number) {
    const w = this.w(fs, f), c = Math.cos(w), al = Math.sin(w) / (2 * q);
    return this.set(al, 0, -al, 1 + al, -2 * c, 1 - al);
  }
  setPeak(fs: number, f: number, q: number, db: number) {
    const A = Math.pow(10, db / 40), w = this.w(fs, f), c = Math.cos(w), al = Math.sin(w) / (2 * q);
    return this.set(1 + al * A, -2 * c, 1 - al * A, 1 + al / A, -2 * c, 1 - al / A);
  }
  run(x: number): number {
    const y = this.b0 * x + this.z1;
    this.z1 = this.b1 * x - this.a1 * y + this.z2;
    this.z2 = this.b2 * x - this.a2 * y;
    return y;
  }
  reset() { this.z1 = this.z2 = 0; }
}

/** One-pole low-pass (or, with ``hp``, the complementary high-pass). */
export class OnePole {
  a = 1; private s = 0;
  constructor(fs: number, f: number) { this.set(fs, f); }
  set(fs: number, f: number) { this.a = 1 - Math.exp((-2 * Math.PI * Math.min(f, 0.49 * fs)) / fs); return this; }
  run(x: number) { return (this.s += this.a * (x - this.s)); }
  hp(x: number) { return x - this.run(x); }
  get value() { return this.s; }
}

/** A first-order section from the bilinear transform: high-pass s/(s+w) or low-pass w/(s+w), pre-warped at the pole. */
class FirstOrder {
  private b0: number; private b1: number; private a1: number; private z = 0;
  constructor(fs: number, f: number, high: boolean) {
    const k = Math.tan((Math.PI * Math.min(f, 0.49 * fs)) / fs);
    const a0 = k + 1;
    this.a1 = (k - 1) / a0;
    if (high) { this.b0 = 1 / a0; this.b1 = -1 / a0; } else { this.b0 = k / a0; this.b1 = k / a0; }
  }
  run(x: number) { const y = this.b0 * x + this.z; this.z = this.b1 * x - this.a1 * y; return y; }
}

/** A-weighting (IEC 61672) by its poles, normalised to 0 dB at 1 kHz. */
export class AWeight {
  private s: FirstOrder[];
  private g = 1;
  constructor(fs: number) {
    const mk = () => [
      new FirstOrder(fs, 20.6, true), new FirstOrder(fs, 20.6, true), new FirstOrder(fs, 107.7, true),
      new FirstOrder(fs, 737.9, true), new FirstOrder(fs, 12194, false), new FirstOrder(fs, 12194, false),
    ];
    // normalise with a 1 kHz tone
    const probe = mk();
    let peak = 0;
    for (let i = 0; i < fs; i++) {
      let x = Math.sin((2 * Math.PI * 1000 * i) / fs);
      for (const f of probe) x = f.run(x);
      if (i > fs / 2) peak = Math.max(peak, Math.abs(x));
    }
    this.g = 1 / (peak || 1);
    this.s = mk();
  }
  run(x: number) { for (const f of this.s) x = f.run(x); return x * this.g; }
}

/** Mean square with exponential time weighting (``tau`` seconds), and its level in dB re 20 uPa. */
export class Meter {
  private a: number; ms = 0;
  constructor(fs: number, tau = 0.125) { this.a = 1 - Math.exp(-1 / (fs * tau)); }
  run(x: number) { this.ms += this.a * (x * x - this.ms); }
  get db() { return 10 * Math.log10(this.ms / 4e-10 + 1e-12); }
}

/** A fractional delay line (linear interpolation), length a power of two. */
export class Delay {
  buf: Float32Array; mask: number; w = 0;
  constructor(maxSamples: number) {
    let n = 16;
    while (n < maxSamples + 4) n <<= 1;
    this.buf = new Float32Array(n);
    this.mask = n - 1;
  }
  write(x: number) { this.buf[this.w & this.mask] = x; this.w++; }
  /** Value written ``d`` samples before the last write (d >= 0). */
  read(d: number) {
    const pos = this.w - 1 - d, i = Math.floor(pos), f = pos - i, m = this.mask;
    const a = this.buf[i & m], b = this.buf[(i + 1) & m];
    return a + (b - a) * f;
  }
}

/** A bank of resonant modes (band-pass filters summed with weights): a structure's response. */
export class Modes {
  private f: Biquad[]; private w: number[];
  constructor(fs: number, freqs: number[], q: number, weights?: number[]) {
    this.f = freqs.map((f) => Biquad.bandpass(fs, f, q));
    this.w = weights ?? freqs.map(() => 1);
  }
  run(x: number) { let y = 0; for (let i = 0; i < this.f.length; i++) y += this.w[i] * this.f[i].run(x); return y; }
}

export const clamp = (x: number, a: number, b: number) => (x < a ? a : x > b ? b : x);
export const dbToGain = (db: number) => Math.pow(10, db / 20);
