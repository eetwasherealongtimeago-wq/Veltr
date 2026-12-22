// 16px line icons drawn for Veltr (stroke = currentColor).
const P: Record<string, string> = {
  fit: "M2 6V2h4M10 2h4v4M14 10v4h-4M6 14H2v-4M5.5 5.5h5v5h-5z",
  orbit: "M8 2.5a5.5 2.6 0 1 0 0.01 0M8 2v12M3 13l-1 1.5M13 3l1-1.5",
  ruler: "M2.5 10.5l8-8 3 3-8 8zM5 8l1.5 1.5M7 6l1 1M9 4l1.5 1.5",
  probe: "M8 1.5v3M8 11.5v3M1.5 8h3M11.5 8h3M8 5.5a2.5 2.5 0 1 0 0.01 0",
  flip: "M3 5h9l-2.5-2.5M13 11H4l2.5 2.5",
  grid: "M2 2h12v12H2zM6 2v12M10 2v12M2 6h12M2 10h12",
  camera: "M2 5h3l1.2-1.8h3.6L11 5h3v8H2zM8 6.5a2.5 2.5 0 1 0 0.01 0",
  play: "M4.5 3l8 5-8 5z",
  stop: "M4 4h8v8H4z",
  pause: "M5 3.5v9M11 3.5v9",
  volume: "M2.5 6h2.5l3.5-3v10L5 10H2.5zM11 5.5a3.5 3.5 0 0 1 0 5M12.8 3.6a6 6 0 0 1 0 8.8",
  mute: "M2.5 6h2.5l3.5-3v10L5 10H2.5zM11 6l3.5 4M14.5 6L11 10",
  steering: "M8 2a6 6 0 1 0 0.01 0M2.2 7.2h11.6M8 9.5v4.4M8 7.5a2 2 0 1 0 0.01 0",
  plus: "M8 3v10M3 8h10",
  trash: "M3 4.5h10M6.5 4.5V3h3v1.5M4.5 4.5l.7 9h5.6l.7-9",
  copy: "M5.5 5.5h7.5v8H5.5zM3 10.5V2.5h7.5",
  chevronDown: "M4 6l4 4 4-4",
  chevronRight: "M6 4l4 4-4 4",
  check: "M3 8.5l3 3 7-7",
  warn: "M8 2l6.5 11.5h-13zM8 6.5v3.5M8 11.8v.4",
  info: "M8 1.8a6.2 6.2 0 1 0 0.01 0M8 7v4.5M8 4.8v.4",
  flask: "M6 2h4M6.5 2v4.5L3 13h10L9.5 6.5V2M4.6 10h6.8",
  x: "M4 4l8 8M12 4l-8 8",
  upload: "M8 11V2.5M4.5 6L8 2.5 11.5 6M2.5 10.5v3h11v-3",
  folder: "M2 4h4.5l1.5 1.5h6V13H2z",
  eye: "M1.5 8s2.5-4.5 6.5-4.5S14.5 8 14.5 8 12 12.5 8 12.5 1.5 8 1.5 8zM8 6.2a1.8 1.8 0 1 0 0.01 0",
  eyeOff: "M2 2l12 12M6.5 3.8A6.5 6.5 0 0 1 8 3.5c4 0 6.5 4.5 6.5 4.5s-.7 1.3-2 2.5M4 5.3C2.5 6.5 1.5 8 1.5 8S4 12.5 8 12.5c1 0 1.9-.3 2.7-.7",
  refresh: "M13 4v3.5H9.5M12.5 7.2A5 5 0 1 0 12 10.5",
  report: "M3.5 1.5h6l3 3v10h-9zM9.5 1.5v3h3M5.5 8h5M5.5 10.5h5M5.5 5.5h2",
  left: "M2 2.5h12v11H2zM6 2.5v11",
  right: "M2 2.5h12v11H2zM10 2.5v11",
  dock: "M2 2.5h12v11H2zM2 9.5h12",
  history: "M2.5 8a5.5 5.5 0 1 0 1.6-3.9M2.5 2.5v3h3M8 5v3.5l2.5 1.5",
  save: "M2.5 2.5h9l2 2v9h-11zM5 2.5v3.5h5V2.5M5 13.5v-4h6v4",
  gauge: "M2.5 11a5.5 5.5 0 1 1 11 0M8 11l3-4",
  sliders: "M2.5 4.5h6M11.5 4.5h2M10 3v3M2.5 11.5h2M7.5 11.5h6M6 10v3",
  download: "M8 2.5v8M4.5 7l3.5 3.5L11.5 7M3 13.5h10",
  external: "M9.5 2.5h4v4M13.5 2.5L8 8M12 9.5v4H2.5V4h4",
  wheel: "M8 2a6 6 0 1 0 0.01 0M8 5.6a2.4 2.4 0 1 0 0.01 0M8 2v3.6M8 10.4V14M2 8h3.6M10.4 8H14",
  split: "M4 4.5a1.5 1.5 0 1 0 0.01 0M4 11.5a1.5 1.5 0 1 0 0.01 0M5.3 5.3L13.5 12M5.3 10.7L13.5 4",
  merge: "M3 2.5l5 5 5-5M8 7.5v6",
  undo: "M5.5 3.5L2.5 6.5l3 3M2.5 6.5h7a3.5 3.5 0 0 1 0 7H7",
  ground: "M2 13.5h12M8 2.5v7.5M5 7l3 3 3-3",
  isolate: "M2 2h3M2 2v3M14 2h-3M14 2v3M2 14h3M2 14v-3M14 14h-3M14 14v-3M5.5 5.5h5v5h-5z",
  link: "M6.5 9.5l3-3M5 7.5l-1.5 1.5a2.1 2.1 0 0 0 3 3L8 10.5M11 8.5l1.5-1.5a2.1 2.1 0 0 0-3-3L8 5.5",
};

export function Icon({ name, size = 16, title }: { name: string; size?: number; title?: string }) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth={1.3}
      strokeLinecap="round" strokeLinejoin="round" aria-hidden={title ? undefined : true} role={title ? "img" : undefined}>
      {title && <title>{title}</title>}
      <path d={P[name] || P.info} />
    </svg>
  );
}

export function Logo() {
  // a streamline lifting off a ground line: flow over a body
  return (
    <svg width={18} height={18} viewBox="0 0 18 18" aria-hidden="true">
      <path d="M1.5 13.5h15" stroke="#9ba4ae" strokeWidth={1.4} strokeLinecap="round" />
      <path d="M1.5 10.5c3 0 4-5 8-5s5 2.5 7 2.5" stroke="#c9b48f" strokeWidth={1.8} fill="none" strokeLinecap="round" />
    </svg>
  );
}
