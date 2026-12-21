// Loads the sound model (src/sound/synth/*.ts) in Node by transpiling it to a temporary folder.
import { createRequire } from "node:module";
import { readFileSync, readdirSync, mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const ts = createRequire(import.meta.url)("typescript");

export async function loadSynth() {
  const srcDir = join(here, "../src/sound/synth");
  const dir = mkdtempSync(join(tmpdir(), "veltr-synth-"));
  for (const f of readdirSync(srcDir)) {
    if (!f.endsWith(".ts") || f === "worklet.ts" || f === "player.ts") continue; // browser only
    let js = ts.transpileModule(readFileSync(join(srcDir, f), "utf8"), {
      compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext, verbatimModuleSyntax: false },
    }).outputText;
    js = js.replace(/from "\.\/([\w-]+)"/g, 'from "./$1.mjs"');
    writeFileSync(join(dir, f.replace(/\.ts$/, ".mjs")), js);
  }
  const mods = {};
  for (const f of readdirSync(dir)) Object.assign(mods, await import(pathToFileURL(join(dir, f)).href));
  rmSync(dir, { recursive: true, force: true });
  return mods;
}
