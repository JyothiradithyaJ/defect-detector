import type { ResultsFinal } from "../types";

export function renderEvidenceView(root: HTMLElement, results: ResultsFinal | null): void {
  if (!results) {
    root.innerHTML = `<div class="card"><h3>Evidence &amp; ROI</h3><p>Place <code>results_final.json</code> in <code>web/public/</code> to load live verified metrics.</p></div>`;
    return;
  }

  const pooled05 = results.decision.pooled.conformal.find((r) => Math.abs(r.alpha - 0.05) < 1e-6);
  const rev10 = results.decision.pooled.review_band.find((r) => Math.abs(r.abstention_frac - 0.1) < 1e-6);
  const boards = Object.entries(results.visa.boards);
  const contrib = results.contribution.visa_fused_minus_dino;

  root.innerHTML = `
    <div class="evidence-grid">
      <div class="card">
        <h3>Criteria Summary (from results_final.json)</h3>
        <p>
          <strong>M1:</strong> ${results.criteria.M1} (${results.visa.m1_hits}/4 VisA boards) &nbsp;|&nbsp;
          <strong>M2:</strong> ${results.criteria.M2} &nbsp;|&nbsp;
          <strong>R1:</strong> ${results.criteria.R1}
        </p>
        <p class="gallery-meta">Scope: ${results.criteria.multi_layer_scope} | ref-rot=90 enabled: ${String(results.criteria.ref_rot_90_enabled)}</p>
        ${pooled05 ? `<p><strong>Pooled &alpha;=0.05:</strong> Recall ${(pooled05.conformal.recall * 100).toFixed(1)}%, FRR ${(pooled05.conformal.frr * 100).toFixed(1)}% (<em>${pooled05.calibration_status}</em>)</p>` : ""}
        ${rev10 ? `<p><strong>REVIEW 10%:</strong> Error reduction +${(rev10.error_reduction_vs_random * 100).toFixed(2)} pts [${(rev10.ci_low * 100).toFixed(2)}, ${(rev10.ci_high * 100).toFixed(2)}]</p>` : ""}
      </div>

      <div class="card">
        <h3>VisA {24} &rarr; {20,24} &amp; Component Contribution</h3>
        <table class="data-table">
          <thead><tr><th>Board</th><th>Fused {24}&rarr;{20,24}</th><th>Gain [95% CI]</th><th>Fused - DINO {20,24}</th></tr></thead>
          <tbody>
            ${boards
              .map(([b, v]) => {
                const fd = contrib[b]?.["20_24"];
                return `<tr>
                  <td>${b}</td>
                  <td>${v.mean_a.fused.toFixed(4)} &rarr; ${v.mean_b.fused.toFixed(4)}</td>
                  <td>+${v.fused_delta.delta.toFixed(4)} [${v.fused_delta.ci_low.toFixed(4)}, ${v.fused_delta.ci_high.toFixed(4)}]</td>
                  <td>${fd ? `${fd.delta >= 0 ? "+" : ""}${fd.delta.toFixed(4)}` : "N/A"}</td>
                </tr>`;
              })
              .join("")}
          </tbody>
        </table>
      </div>

      <div class="card">
        <h3>Measured Limits (What We Do Not Claim)</h3>
        <table class="data-table">
          <tbody>
            <tr><td>LOCO logical (fused / DINO)</td><td>${results.external.loco_sc.subsets.logical?.["20_24"]?.fused?.toFixed(4) ?? "N/A"} / ${results.external.loco_sc.subsets.logical?.["20_24"]?.dino?.toFixed(4) ?? "N/A"}</td></tr>
            <tr><td>AutoVI fastening (fused)</td><td>${results.external.autovi_ew.defect_types.fastening?.fused?.toFixed(4) ?? "N/A"}</td></tr>
            <tr><td>AutoVI overall (fused / DINO)</td><td>${results.external.autovi_ew.overall.fused?.toFixed(4) ?? "N/A"} / ${results.external.autovi_ew.overall.dino?.toFixed(4) ?? "N/A"}</td></tr>
            <tr><td>H3 disagreement AUROC</td><td>${results.decision.pooled.h3.disagreement_auroc.toFixed(4)}</td></tr>
          </tbody>
        </table>
        <p class="gallery-meta" style="margin-top:8px">Not replacing AOI; pixel localisation not evaluated; logical/semantic defects remain weak.</p>
      </div>

      <div class="card">
        <h3>Illustrative Shift Impact Calculator</h3>
        <p class="gallery-meta">Arithmetic using measured VisA &alpha;=0.05 recall &amp; FRR (user-set shift assumptions):</p>
        <div class="controls-row" style="margin-bottom:10px">
          <label class="slider-group">Boards/shift <input id="calc-n" type="number" value="2000" min="100" step="100" style="width:76px"></label>
          <label class="slider-group">Defect % <input id="calc-p" type="number" value="2.0" min="0.1" max="50" step="0.5" style="width:64px"></label>
        </div>
        <div id="calc-out"></div>
      </div>
    </div>
  `;

  const nInput = root.querySelector<HTMLInputElement>("#calc-n");
  const pInput = root.querySelector<HTMLInputElement>("#calc-p");
  const outEl = root.querySelector<HTMLDivElement>("#calc-out");
  const updateCalc = () => {
    if (!nInput || !pInput || !outEl) return;
    const N = Math.max(1, Number(nInput.value) || 2000);
    const p = Math.max(0.0001, Math.min(0.99, (Number(pInput.value) || 2) / 100));
    const rows = Object.entries(results.decision.per_board).map(([b, bd]) => {
      const r05 = bd.rows.find((r) => Math.abs(r.alpha - 0.05) < 1e-6);
      const R = r05?.conformal.recall ?? 0;
      const F = r05?.conformal.frr ?? 0;
      const flagged = N * (p * R + (1 - p) * F);
      const saved = N - flagged;
      const missed = N * p * (1 - R);
      return `<tr><td>${b}</td><td>${(R * 100).toFixed(1)}% / ${(F * 100).toFixed(1)}%</td><td>${Math.round(saved)}</td><td>${missed.toFixed(1)}</td></tr>`;
    });
    outEl.innerHTML = `<table class="data-table"><thead><tr><th>Board</th><th>Recall / FRR</th><th>Reviews Saved</th><th>Missed Defects</th></tr></thead><tbody>${rows.join("")}</tbody></table>`;
  };
  nInput?.addEventListener("input", updateCalc);
  pInput?.addEventListener("input", updateCalc);
  updateCalc();
}
