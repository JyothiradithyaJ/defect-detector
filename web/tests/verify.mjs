import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { chromium } from "playwright-core";

const BASE_URL = process.env.WEB_URL || "http://127.0.0.1:4173";
const SHOTS_DIR = path.resolve("shots");
fs.mkdirSync(SHOTS_DIR, { recursive: true });

// Verify no API key leaks in dist/
const distDir = path.resolve("dist");
for (const f of fs.readdirSync(distDir, { recursive: true })) {
  const fp = path.join(distDir, String(f));
  if (fs.statSync(fp).isFile()) {
    const txt = fs.readFileSync(fp, "utf8");
    assert(!txt.includes("GEMINI_API_KEY") && !txt.includes("AIza"), `Potential key leak in ${fp}`);
  }
}

// Verify thresholds in sim index.json match results_final.json
const rf = JSON.parse(fs.readFileSync(path.resolve("public/results_final.json"), "utf8"));
for (const b of ["visa_pcb1", "visa_pcb4"]) {
  const idxPath = path.resolve(`public/sim/${b}/index.json`);
  if (!fs.existsSync(idxPath)) continue;
  const simIdx = JSON.parse(fs.readFileSync(idxPath, "utf8"));
  const short = b.replace("visa_", "");
  for (const r of rf.decision.per_board[short].rows) {
    const a = r.alpha.toFixed(2);
    if (simIdx.taus[a] !== undefined) {
      assert(Math.abs(simIdx.taus[a] - r.conformal.threshold) < 1e-4, `Tau mismatch on ${b} alpha=${a}`);
    }
  }
}

const browser = await chromium.launch({ channel: "chrome", headless: true });
for (const [label, vp] of [["1440x900", { width: 1440, height: 900 }], ["390x844", { width: 390, height: 844 }]]) {
  const page = await browser.newPage({ viewport: vp });
  await page.goto(BASE_URL, { waitUntil: "networkidle" });
  await page.click("#tab-sim");
  await page.waitForSelector("#q-one");
  await page.screenshot({ path: path.join(SHOTS_DIR, `sim_idle_${label}.png`) });

  await page.click("#q-one");
  await page.waitForTimeout(800);
  await page.screenshot({ path: path.join(SHOTS_DIR, `sim_gate_${label}.png`) });

  await page.waitForSelector(".batch-row", { timeout: 10000 });
  await page.screenshot({ path: path.join(SHOTS_DIR, `sim_routed_${label}.png`) });

  await page.click("#sim-audit");
  await page.waitForTimeout(150);
  await page.screenshot({ path: path.join(SHOTS_DIR, `sim_audit_${label}.png`) });
  await page.close();
}
await browser.close();
console.log("PASS: Playwright screenshots & dist/threshold checks complete");
