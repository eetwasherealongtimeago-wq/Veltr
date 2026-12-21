/**
 * Engine layouts: which cylinder fires at which crank angle, and which exhaust bank it belongs to.
 *
 * Angles are in degrees of the working cycle (720 for a four-stroke piston engine, 1080 of eccentric shaft for one
 * face of a Wankel rotor), measured from cylinder 1's firing top dead centre. The firing order and the crank
 * throws decide the spacing of the exhaust pulses in each bank: a cross-plane V8 fires each bank at uneven intervals
 * (the burble when each bank has its own exhaust), a flat-plane V8 at even ones.
 */
export interface Cyl { n: number; fire: number; bank: number }
export interface Layout {
  id: string;
  label: string;
  cylinders: number;
  banks: number;
  cycle: number; // degrees per working cycle of one chamber
  order: number[]; // firing order (cylinder numbers)
  cyl: Cyl[];
  rotary?: boolean;
  note: string;
}

function evenly(order: number[], cycle: number, bankOf: (n: number) => number): Cyl[] {
  const step = cycle / order.length;
  return order.map((n, i) => ({ n, fire: i * step, bank: bankOf(n) })).sort((a, b) => a.n - b.n);
}

function at(order: number[], angles: number[], bankOf: (n: number) => number): Cyl[] {
  return order.map((n, i) => ({ n, fire: angles[i], bank: bankOf(n) })).sort((a, b) => a.n - b.n);
}

const one = () => 0;

export const LAYOUTS: Layout[] = [
  { id: "i1", label: "Single cylinder", cylinders: 1, banks: 1, cycle: 720, order: [1], cyl: evenly([1], 720, one), note: "One pulse every two revolutions." },
  { id: "twin270", label: "Parallel twin, 270° crank", cylinders: 2, banks: 1, cycle: 720, order: [1, 2], cyl: at([1, 2], [0, 270], one),
    note: "Uneven 270°/450° firing, the V-twin-like beat." },
  { id: "vtwin45", label: "V-twin 45°", cylinders: 2, banks: 1, cycle: 720, order: [1, 2], cyl: at([1, 2], [0, 405], one),
    note: "Uneven 405°/315° firing on a shared crank pin." },
  { id: "i3", label: "Inline 3", cylinders: 3, banks: 1, cycle: 720, order: [1, 2, 3], cyl: evenly([1, 2, 3], 720, one), note: "Even 240° firing." },
  { id: "i4", label: "Inline 4", cylinders: 4, banks: 1, cycle: 720, order: [1, 3, 4, 2], cyl: evenly([1, 3, 4, 2], 720, one), note: "Even 180° firing." },
  { id: "flat4", label: "Flat 4 (boxer)", cylinders: 4, banks: 2, cycle: 720, order: [1, 3, 2, 4], cyl: evenly([1, 3, 2, 4], 720, (n) => (n % 2 ? 1 : 0)),
    note: "Even 180° firing, two banks; unequal-length headers give the rumble." },
  { id: "i5", label: "Inline 5", cylinders: 5, banks: 1, cycle: 720, order: [1, 2, 4, 5, 3], cyl: evenly([1, 2, 4, 5, 3], 720, one), note: "Even 144° firing." },
  { id: "i6", label: "Inline 6", cylinders: 6, banks: 1, cycle: 720, order: [1, 5, 3, 6, 2, 4], cyl: evenly([1, 5, 3, 6, 2, 4], 720, one),
    note: "Even 120° firing." },
  { id: "v6", label: "V6 60°", cylinders: 6, banks: 2, cycle: 720, order: [1, 2, 3, 4, 5, 6], cyl: evenly([1, 2, 3, 4, 5, 6], 720, (n) => (n % 2 ? 0 : 1)),
    note: "Even 120° firing, banks alternate." },
  { id: "flat6", label: "Flat 6", cylinders: 6, banks: 2, cycle: 720, order: [1, 6, 2, 4, 3, 5], cyl: evenly([1, 6, 2, 4, 3, 5], 720, (n) => (n <= 3 ? 0 : 1)),
    note: "Even 120° firing, two banks." },
  { id: "v8cross", label: "V8 cross-plane", cylinders: 8, banks: 2, cycle: 720, order: [1, 8, 4, 3, 6, 5, 7, 2],
    cyl: evenly([1, 8, 4, 3, 6, 5, 7, 2], 720, (n) => (n % 2 ? 0 : 1)),
    note: "Even 90° overall, but each bank fires at 90-180-270-180°: the burble when the banks have separate pipes." },
  { id: "v8flat", label: "V8 flat-plane", cylinders: 8, banks: 2, cycle: 720, order: [1, 5, 3, 7, 4, 8, 2, 6],
    cyl: evenly([1, 5, 3, 7, 4, 8, 2, 6], 720, (n) => (n <= 4 ? 0 : 1)),
    note: "Even 90°, and each bank fires every 180° like an inline 4: the high-pitched scream." },
  { id: "v10", label: "V10 72°", cylinders: 10, banks: 2, cycle: 720, order: [1, 6, 5, 10, 2, 7, 3, 8, 4, 9],
    cyl: evenly([1, 6, 5, 10, 2, 7, 3, 8, 4, 9], 720, (n) => (n <= 5 ? 0 : 1)), note: "Even 72° firing." },
  { id: "v12", label: "V12 60°", cylinders: 12, banks: 2, cycle: 720, order: [1, 7, 5, 11, 3, 9, 6, 12, 2, 8, 4, 10],
    cyl: evenly([1, 7, 5, 11, 3, 9, 6, 12, 2, 8, 4, 10], 720, (n) => (n <= 6 ? 0 : 1)), note: "Even 60° firing." },
  { id: "rotary2", label: "Rotary, 2 rotors", cylinders: 6, banks: 1, cycle: 1080, order: [1, 4, 2, 5, 3, 6], rotary: true,
    cyl: evenly([1, 4, 2, 5, 3, 6], 1080, one),
    note: "Each rotor face completes its cycle in 3 shaft turns; with two rotors a pulse every 180° of shaft, through a peripheral port that opens abruptly." },
];

export const layoutById = (id: string): Layout => LAYOUTS.find((l) => l.id === id) || LAYOUTS.find((l) => l.id === "i4")!;

/** A sensible layout for a cylinder count. */
export function layoutFor(cylinders: number): string {
  return ({ 1: "i1", 2: "twin270", 3: "i3", 4: "i4", 5: "i5", 6: "i6", 8: "v8cross", 10: "v10", 12: "v12" } as Record<number, string>)[cylinders] || "i4";
}

/** Firing intervals (degrees) between successive pulses within each bank, in firing order. */
export function bankIntervals(l: Layout): number[][] {
  const out: number[][] = [];
  for (let b = 0; b < l.banks; b++) {
    const f = l.cyl.filter((c) => c.bank === b).map((c) => c.fire).sort((x, y) => x - y);
    out.push(f.map((a, i) => ((f[(i + 1) % f.length] - a + l.cycle) % l.cycle) || l.cycle));
  }
  return out;
}

/** Pulses per engine revolution (the firing order of the engine, in engine orders). */
export const firingOrder = (l: Layout) => (l.rotary ? l.cylinders / 3 : l.cylinders / 2);
