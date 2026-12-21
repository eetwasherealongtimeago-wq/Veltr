import { useState } from "react";
import { useStore } from "../store";
import { Icon } from "./Icon";

/** One statistic: section, quantity, value, unit, note. */
export type StatRow = [string, string, unknown, string?, string?];

/** Numbers at full useful precision (no thousands separators), so a spreadsheet reads them as numbers. */
export function statValue(v: unknown): string {
  if (v == null) return "";
  if (typeof v === "number") return Number.isFinite(v) ? String(+v.toPrecision(7)) : "";
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (Array.isArray(v)) return v.map(statValue).join(", ");
  return String(v).replace(/[\t\r\n]+/g, " ");
}

/** Tab-separated text with a header: pastes into a spreadsheet as columns and reads fine as plain text. */
export function statsText(title: string, rows: StatRow[]): string {
  const stamp = new Date().toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
  const lines = [title, `Copied from Veltr, ${stamp}`, "", ["Section", "Quantity", "Value", "Unit", "Note"].join("\t")];
  for (const [sec, label, v, unit, note] of rows) {
    if (v === undefined || (v === null && !note)) continue;
    lines.push([sec, label, statValue(v), unit || "", (note || "").replace(/[\t\r\n]+/g, " ")].join("\t"));
  }
  return lines.join("\n") + "\n";
}

/** Clipboard API where allowed, else the selection fallback (older web views). */
export async function copyText(text: string): Promise<void> {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return;
    }
  } catch {
    /* fall through */
  }
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.setAttribute("readonly", "");
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  const ok = document.execCommand("copy");
  document.body.removeChild(ta);
  if (!ok) throw new Error("The clipboard is not available here");
}

/** "Copy stats" button: builds the rows when clicked, so it always copies what is current. */
export function CopyStats({ title, rows, label = "Copy stats", small = true, what }: {
  title: string; rows: () => StatRow[] | Promise<StatRow[]>; label?: string; small?: boolean; what?: string;
}) {
  const [busy, setBusy] = useState(false);
  const go = async () => {
    setBusy(true);
    try {
      const r = await rows();
      const n = r.filter((x) => x[2] !== undefined && x[2] !== null).length;
      await copyText(statsText(title, r));
      useStore.getState().toast(`Copied ${n} ${what || "values"} to the clipboard`);
    } catch (e) {
      useStore.getState().toast(`Could not copy: ${e instanceof Error ? e.message : String(e)}`, "error");
    } finally {
      setBusy(false);
    }
  };
  return (
    <button className={small ? "btn small" : "btn"} disabled={busy} onClick={go}
      title="Copies every value shown here as a table: paste into a spreadsheet, a document or a message">
      <Icon name="copy" size={12} />{label}
    </button>
  );
}
