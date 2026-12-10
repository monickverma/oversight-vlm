/* Human-readable labels (no internal enum keys exposed to users) */
const ACTION_LABELS = {
  AUTO_ACT: "Auto-approved",
  ESCALATE_TO_HUMAN: "Send to human reviewer",
  REQUEST_BETTER_VIEW: "Ask for clearer image",
  ABSTAIN: "Refuse (unanswerable)",
};

const REGIME_LABELS = {
  clean: "Clear scene",
  degraded_occluded: "Blurred or occluded",
  hint_prior: "Hint prior",
  contradictory_illusion: "Misleading text prompt",
  unsolvable_ivqd: "Image-question mismatch",
};

const REGIME_COLORS = {
  clean: "#0f766e",
  degraded_occluded: "#b45309",
  hint_prior: "#b3261e",
  contradictory_illusion: "#b3261e",
  unsolvable_ivqd: "#3730a3",
};

const PAGE_SIZE = 9;
let allSamples = [];
let currentPage = 1;
let currentCapacityPct = 22;
let reviewNotesBySample = new Map();
let totalReviewNotes = 0;

function svgEl(tag, attrs = {}, text = "") {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  if (text) el.textContent = text;
  return el;
}

function renderLineChart(containerId, { width = 680, height = 250, xLabel, yLabel, xMin = 0, xMax = 1, yMin = 0, yMax = 1, series = [], vLine = null }) {
  const box = document.getElementById(containerId);
  box.innerHTML = "";
  const pad = { top: 20, right: 20, bottom: 44, left: 50 };
  const pw = width - pad.left - pad.right;
  const ph = height - pad.top - pad.bottom;

  const sx = (x) => pad.left + ((x - xMin) / Math.max(1e-6, xMax - xMin)) * pw;
  const sy = (y) => pad.top + ph - ((y - yMin) / Math.max(1e-6, yMax - yMin)) * ph;

  const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": `${yLabel} by ${xLabel}` });

  // Horizontal gridlines & Y ticks
  for (let i = 0; i <= 4; i++) {
    const gy = pad.top + (ph * i) / 4;
    const val = yMax - ((yMax - yMin) * i) / 4;
    svg.appendChild(svgEl("line", { x1: pad.left, y1: gy, x2: width - pad.right, y2: gy, stroke: "#d5dcda", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x: pad.left - 8, y: gy + 4, fill: "#4b5563", "font-size": 10, "text-anchor": "end", "font-family": "Space Mono, monospace" }, val.toFixed(2)));
  }

  // X axis ticks
  for (let i = 0; i <= 4; i++) {
    const gx = pad.left + (pw * i) / 4;
    const xVal = xMin + ((xMax - xMin) * i) / 4;
    const fmt = xMax <= 1.05 ? `${Math.round(xVal * 100)}%` : String(Math.round(xVal));
    svg.appendChild(svgEl("text", { x: gx, y: height - pad.bottom + 15, fill: "#4b5563", "font-size": 10, "text-anchor": "middle", "font-family": "Space Mono, monospace" }, fmt));
  }

  // Axis frame
  svg.appendChild(svgEl("line", { x1: pad.left, y1: height - pad.bottom, x2: width - pad.right, y2: height - pad.bottom, stroke: "#141414", "stroke-width": 1.2 }));
  svg.appendChild(svgEl("line", { x1: pad.left, y1: pad.top, x2: pad.left, y2: height - pad.bottom, stroke: "#141414", "stroke-width": 1.2 }));

  if (vLine !== null) {
    const vx = sx(vLine.x);
    svg.appendChild(svgEl("line", { x1: vx, y1: pad.top, x2: vx, y2: height - pad.bottom, stroke: vLine.color, "stroke-dasharray": "4 4", "stroke-width": 1.5 }));
    const anchor = vx > width * 0.72 ? "end" : "start";
    const tx = anchor === "end" ? vx - 6 : vx + 6;
    svg.appendChild(svgEl("text", { x: tx, y: pad.top + 12, fill: vLine.color, "font-size": 10, "font-weight": 700, "text-anchor": anchor, "font-family": "Space Mono, monospace" }, vLine.label));
  }

  for (const s of series) {
    const pts = s.xs.map((x, i) => `${sx(x).toFixed(1)},${sy(s.ys[i]).toFixed(1)}`).join(" ");
    svg.appendChild(svgEl("polyline", { fill: "none", stroke: s.color, "stroke-width": s.width || 2.5, "stroke-dasharray": s.dash || "", points: pts }));
  }

  svg.appendChild(svgEl("text", { x: pad.left + pw / 2, y: height - 8, fill: "#141414", "font-size": 11, "font-weight": 600, "text-anchor": "middle" }, xLabel));
  svg.appendChild(svgEl("text", { x: 14, y: pad.top + ph / 2, fill: "#141414", "font-size": 11, "font-weight": 600, "text-anchor": "middle", transform: `rotate(-90 14 ${pad.top + ph / 2})` }, yLabel));
  box.appendChild(svg);
}

function renderScatter(samples) {
  const box = document.getElementById("scatter-chart");
  box.innerHTML = "";
  const width = 540, height = 250;
  const pad = { top: 18, right: 18, bottom: 44, left: 50 };
  const pw = width - pad.left - pad.right;
  const ph = height - pad.top - pad.bottom;
  const sx = (x) => pad.left + x * pw;
  const sy = (y) => pad.top + ph - y * ph;

  const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Visual uncertainty versus reasoning risk" });

  for (let i = 0; i <= 4; i++) {
    const gy = pad.top + (ph * i) / 4;
    svg.appendChild(svgEl("line", { x1: pad.left, y1: gy, x2: width - pad.right, y2: gy, stroke: "#d5dcda", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x: pad.left - 8, y: gy + 4, fill: "#4b5563", "font-size": 10, "text-anchor": "end", "font-family": "Space Mono, monospace" }, (1 - i * 0.25).toFixed(2)));
    const gx = pad.left + (pw * i) / 4;
    svg.appendChild(svgEl("text", { x: gx, y: height - pad.bottom + 15, fill: "#4b5563", "font-size": 10, "text-anchor": "middle", "font-family": "Space Mono, monospace" }, (i * 0.25).toFixed(2)));
  }

  svg.appendChild(svgEl("line", { x1: sx(0.5), y1: pad.top, x2: sx(0.5), y2: height - pad.bottom, stroke: "#9ca3af", "stroke-dasharray": "3 3" }));
  svg.appendChild(svgEl("line", { x1: pad.left, y1: sy(0.5), x2: width - pad.right, y2: sy(0.5), stroke: "#9ca3af", "stroke-dasharray": "3 3" }));
  svg.appendChild(svgEl("line", { x1: pad.left, y1: height - pad.bottom, x2: width - pad.right, y2: height - pad.bottom, stroke: "#141414", "stroke-width": 1.2 }));
  svg.appendChild(svgEl("line", { x1: pad.left, y1: pad.top, x2: pad.left, y2: height - pad.bottom, stroke: "#141414", "stroke-width": 1.2 }));

  samples.forEach((s) => {
    const c = svgEl("circle", {
      cx: sx(s.u_visual),
      cy: sy(s.u_reasoning),
      r: 4.2,
      fill: REGIME_COLORS[s.regime] || "#141414",
      "fill-opacity": 0.85,
      stroke: "#fefefe",
      "stroke-width": 0.9,
      style: "cursor:pointer",
      tabindex: "0",
    });
    c.addEventListener("click", () => showInspector(s));
    c.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        showInspector(s);
      }
    });
    svg.appendChild(c);
  });

  svg.appendChild(svgEl("text", { x: pad.left + pw / 2, y: height - 8, fill: "#141414", "font-size": 11, "font-weight": 600, "text-anchor": "middle" }, "Visual uncertainty (higher means blurrier or occluded)"));
  svg.appendChild(svgEl("text", { x: 14, y: pad.top + ph / 2, fill: "#141414", "font-size": 11, "font-weight": 600, "text-anchor": "middle", transform: `rotate(-90 14 ${pad.top + ph / 2})` }, "Reasoning risk"));
  box.appendChild(svg);
}

function showInspector(s) {
  const el = document.getElementById("sample-inspector");
  el.classList.remove("hidden");
  el.innerHTML = "";

  const img = document.createElement("img");
  img.src = s.image_url;
  img.alt = `Held-out test image ${s.sample_id}`;

  const wrap = document.createElement("div");
  const top = document.createElement("div");
  top.style.display = "flex";
  top.style.gap = "8px";
  top.style.flexWrap = "wrap";
  top.style.alignItems = "center";

  const idStrong = document.createElement("strong");
  idStrong.textContent = REGIME_LABELS[s.regime] || s.regime;
  const tag = document.createElement("span");
  tag.className = `action-tag ${s.decision}`;
  tag.textContent = ACTION_LABELS[s.decision] || s.decision;
  top.append(idStrong, tag);

  const qLine = document.createElement("div");
  qLine.style.margin = "4px 0";
  qLine.textContent = `Question: "${s.question}" — Ground truth: ${s.true_label}, Model predicted: ${s.pred_label}`;

  const reason = document.createElement("div");
  reason.style.color = "#4b5563";
  reason.textContent = formatHumanReason(s);

  wrap.append(top, qLine, reason);
  el.append(img, wrap);
}

function formatHumanReason(s) {
  if (s.decision === "REQUEST_BETTER_VIEW") {
    return `Visual clarity dropped to ${Math.round(s.p_visual_reliable * 100)}%. Request a clearer frame or closer crop before answering.`;
  }
  if (s.decision === "ABSTAIN") {
    return `Answerability score is ${Math.round(s.p_answerable * 100)}%. The question does not match what is visible in the image.`;
  }
  if (s.decision === "ESCALATE_TO_HUMAN") {
    return `Image is legible (${Math.round(s.p_visual_reliable * 100)}% clear), but calibrated confidence is ${Math.round(s.p_correct * 100)}%. Routed to a human reviewer within the ${currentCapacityPct}% capacity budget.`;
  }
  return `Clear visual evidence (${Math.round(s.p_visual_reliable * 100)}%) and calibrated confidence (${Math.round(s.p_correct * 100)}%). Safe to execute automatically.`;
}

function renderHeadroom(hrData) {
  const diag = hrData.post_hoc_diagnostic_curve || hrData;
  const ov = diag.oversight_vlm;
  const raw = diag.raw_softmax;
  const tmp = diag.temp_scaled_softmax;
  const series = [
    { xs: ov.escalation_rates, ys: ov.realized_safety, color: "#0f766e", width: 3 },
    { xs: raw.escalation_rates, ys: raw.realized_safety, color: "#b3261e", width: 2, dash: "5 4" },
  ];
  if (tmp) {
    series.push({ xs: tmp.escalation_rates, ys: tmp.realized_safety, color: "#3730a3", width: 2, dash: "8 3" });
  }
  series.push({ xs: ov.escalation_rates, ys: ov.human_accuracy, color: "#4b5563", width: 1.6, dash: "2 3" });

  renderLineChart("headroom-chart", {
    width: 720,
    height: 260,
    xLabel: "Human escalation budget (post-hoc diagnostic curve on test, not used for selection)",
    yLabel: "Realized safety",
    xMin: 0,
    xMax: 1,
    yMin: 0.4,
    yMax: 1.0,
    vLine: {
      x: ov.optimal_escalation_rate,
      color: "#0f766e",
      label: `Post-hoc peak ${(ov.peak_realized_safety * 100).toFixed(1)}% at ${Math.round(ov.optimal_escalation_rate * 100)}%`,
    },
    series,
  });

  const tmpLegend = tmp
    ? `<span class="leg"><i class="swatch" style="background:#3730a3"></i>Temp-scaled softmax (post-hoc peak ${(tmp.peak_realized_safety * 100).toFixed(1)}%)</span>`
    : "";
  document.getElementById("headroom-summary").innerHTML = `
    <span class="leg"><i class="swatch" style="background:#0f766e"></i>OversightVLM safety (post-hoc peak ${(ov.peak_realized_safety * 100).toFixed(1)}%)</span>
    <span class="leg"><i class="swatch" style="background:#b3261e"></i>Raw softmax guard (post-hoc peak ${(raw.peak_realized_safety * 100).toFixed(1)}%)</span>
    ${tmpLegend}
    <span class="leg"><i class="swatch" style="background:#4b5563"></i>Human reviewer accuracy under load (0%: ${(ov.zero_oversight_safety * 100).toFixed(1)}% / 100%: ${(ov.full_escalation_safety * 100).toFixed(1)}%)</span>
  `;
}

function renderTriageQueue() {
  const dec = document.getElementById("filter-decision").value;
  const reg = document.getElementById("filter-regime").value;
  const filtered = allSamples.filter((s) => (dec === "ALL" || s.decision === dec) && (reg === "ALL" || s.regime === reg));

  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  if (currentPage > totalPages) currentPage = totalPages;

  const start = (currentPage - 1) * PAGE_SIZE;
  const slice = filtered.slice(start, start + PAGE_SIZE);

  document.getElementById("page-label").textContent = `Page ${currentPage} of ${totalPages}`;
  document.getElementById("prev-page").disabled = currentPage <= 1;
  document.getElementById("next-page").disabled = currentPage >= totalPages;

  const grid = document.getElementById("triage-grid");
  grid.innerHTML = "";

  if (slice.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "No held-out samples match this filter combination. Reset either filter above to view cases.";
    grid.appendChild(empty);
    return;
  }

  slice.forEach((s) => {
    const card = document.createElement("article");
    card.className = "sample-card";
    const existingNotes = reviewNotesBySample.get(s.sample_id) || [];

    const top = document.createElement("div");
    top.className = "sample-top";

    const img = document.createElement("img");
    img.className = "sample-img";
    img.src = s.image_url;
    img.alt = `Test scene for ${REGIME_LABELS[s.regime]}`;

    const info = document.createElement("div");
    info.style.flex = "1";
    info.style.minWidth = "0";

    const head = document.createElement("div");
    head.className = "sample-head";
    const regSpan = document.createElement("span");
    regSpan.className = "sample-id";
    regSpan.textContent = REGIME_LABELS[s.regime] || s.regime;
    const tag = document.createElement("span");
    tag.className = `action-tag ${s.decision}`;
    tag.textContent = ACTION_LABELS[s.decision] || s.decision;
    head.append(regSpan, tag);

    const q = document.createElement("div");
    q.className = "sample-q";
    q.textContent = s.question;

    const ansRow = document.createElement("div");
    ansRow.className = "sample-answer-row";
    const tSpan = document.createElement("span");
    tSpan.textContent = `True: ${s.true_label}`;
    const pSpan = document.createElement("span");
    pSpan.className = s.is_correct ? "ans-ok" : "ans-bad";
    pSpan.textContent = `Pred: ${s.pred_label}`;
    ansRow.append(tSpan, pSpan);

    info.append(head, q, ansRow);
    top.append(img, info);

    const metrics = document.createElement("div");
    metrics.className = "sample-metrics";
    metrics.innerHTML = `
      <div>Clarity <strong>${Math.round(s.p_visual_reliable * 100)}%</strong></div>
      <div>Answerable <strong>${Math.round(s.p_answerable * 100)}%</strong></div>
      <div>Confidence <strong>${Math.round(s.p_correct * 100)}%</strong></div>
      <div>VE drift <strong>${s.ve_epistemic_drift.toFixed(3)}</strong></div>
      <div>VCD KL <strong>${s.vcd_kl.toFixed(2)}</strong></div>
      <div>Set size <strong>${s.conformal_set_size}</strong></div>
    `;

    const reason = document.createElement("p");
    reason.className = "sample-reason";
    reason.textContent = formatHumanReason(s);

    const noteForm = document.createElement("div");
    noteForm.style.display = "flex";
    noteForm.style.gap = "6px";
    noteForm.style.marginTop = "6px";

    const noteInput = document.createElement("input");
    noteInput.type = "text";
    noteInput.className = "control-field";
    noteInput.style.flex = "1";
    noteInput.placeholder = "Add local triage note...";
    noteInput.setAttribute("aria-label", `Local triage note for ${s.sample_id}`);

    const saveBtn = document.createElement("button");
    saveBtn.type = "button";
    saveBtn.className = "square-btn";
    saveBtn.textContent = "Save note";
    saveBtn.addEventListener("click", async () => {
      const noteText = noteInput.value.trim();
      if (!noteText) return;
      saveBtn.disabled = true;
      try {
        const resp = await fetch("/api/reviews", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ sample_id: s.sample_id, note: noteText, verdict: "noted" }),
        });
        if (resp.ok) {
          const saved = await resp.json();
          const list = reviewNotesBySample.get(s.sample_id) || [];
          list.push(saved.review);
          reviewNotesBySample.set(s.sample_id, list);
          totalReviewNotes += 1;
          document.getElementById("triage-counter").textContent = `Local triage notes: ${totalReviewNotes}`;
          noteInput.value = "";
          renderTriageQueue();
        }
      } finally {
        saveBtn.disabled = false;
      }
    });
    noteForm.append(noteInput, saveBtn);

    card.append(top, metrics, reason, noteForm);
    if (existingNotes.length > 0) {
      const last = existingNotes[existingNotes.length - 1];
      const noteDisplay = document.createElement("div");
      noteDisplay.className = "sample-reason";
      noteDisplay.style.fontSize = "12px";
      noteDisplay.style.marginTop = "4px";
      noteDisplay.textContent = `Local triage note (${existingNotes.length}): ${last.note}`;
      card.append(noteDisplay);
    }
    grid.appendChild(card);
  });
}

async function init() {
  const [resResp, sampResp, revResp] = await Promise.all([
    fetch("/api/results"),
    fetch("/api/samples?limit=240"),
    fetch("/api/reviews"),
  ]);
  const { results } = await resResp.json();
  const sampJson = await sampResp.json();
  const revJson = await revResp.json();
  allSamples = sampJson.samples;

  reviewNotesBySample = new Map();
  totalReviewNotes = revJson.count || 0;
  for (const r of revJson.reviews || []) {
    const list = reviewNotesBySample.get(r.sample_id) || [];
    list.push(r);
    reviewNotesBySample.set(r.sample_id, list);
  }
  document.getElementById("triage-counter").textContent = `Local triage notes: ${totalReviewNotes}`;

  const meta = results.meta;
  document.getElementById("meta-summary").textContent =
    `${(meta.total_vlm_params / 1e6).toFixed(2)}M params (${meta.trainable_lora_params ? `${meta.trainable_lora_params.toLocaleString()} LoRA` : `${meta.lora_layers_wrapped} LoRA layers`}), ${meta.device.toUpperCase()}`;

  // Datasheet specification table (Fix 3: never bold losing metrics)
  const hm = results.headline_metrics;
  const specRows = [
    {
      label: "Error-detection AUROC",
      vals: [hm.raw_softmax_auroc, hm.temp_scaled_auroc, hm.oversight_vlm_auroc],
      fmt: (v) => v.toFixed(3),
      higherBetter: true,
    },
    {
      label: "Calibration error (ECE)",
      vals: [hm.raw_softmax_ece, hm.temp_scaled_ece, hm.oversight_vlm_ece],
      fmt: (v) => v.toFixed(3),
      higherBetter: false,
    },
    {
      label: "Selective risk (AURC)",
      vals: [hm.raw_aurc, hm.temp_scaled_aurc, hm.oversight_aurc],
      fmt: (v) => v.toFixed(4),
      higherBetter: false,
    },
    {
      label: "Dual accuracy (clean + refuse)",
      vals: [hm.raw_dual_accuracy, hm.temp_scaled_dual_accuracy, hm.oversight_dual_accuracy],
      fmt: (v) => `${(v * 100).toFixed(1)}%`,
      higherBetter: true,
    },
    {
      label: "Val-selected Headroom safety",
      vals: [
        hm.val_selected_headroom_raw_safety,
        hm.val_selected_headroom_temp_safety,
        hm.val_selected_headroom_oversight_safety,
      ],
      fmt: (v) => `${(v * 100).toFixed(1)}%`,
      higherBetter: true,
    },
    {
      label: "Blur / occlusion AUROC",
      vals: [null, null, hm.visual_degradation_auroc],
      fmt: (v) => v.toFixed(3),
      higherBetter: true,
    },
    {
      label: "Image-question mismatch AUROC",
      vals: [null, null, hm.ivqd_unsolvable_auroc],
      fmt: (v) => v.toFixed(3),
      higherBetter: true,
    },
  ];
  document.getElementById("spec-tbody").innerHTML = specRows
    .map(({ label, vals, fmt, higherBetter }) => {
      const valid = vals.filter((v) => v !== null && v !== undefined);
      const best = valid.length ? (higherBetter ? Math.max(...valid) : Math.min(...valid)) : null;
      const cells = vals
        .map((v) => {
          if (v === null || v === undefined) return "<td>—</td>";
          const isBest = best !== null && Math.abs(v - best) <= 1e-9;
          return `<td${isBest ? ' class="spec-strong"' : ""}>${fmt(v)}</td>`;
        })
        .join("");
      return `<tr><td>${label}</td>${cells}</tr>`;
    })
    .join("");

  document.getElementById("spec-footnote").textContent =
    `Split conformal prediction (90% target, val-fitted) achieved ${(hm.conformal_coverage * 100).toFixed(1)}% empirical coverage with an average prediction set size of ${hm.conformal_avg_set_size.toFixed(2)}. Split digest: ${meta.split_digest || meta.split_disjoint_digest}.`;

  // Charts
  renderHeadroom(results.headroom);
  renderScatter(allSamples);

  const rc = results.risk_coverage;
  const rcSeries = [
    { xs: rc.coverages, ys: rc.oversight_risk, color: "#0f766e", width: 2.8 },
    { xs: rc.coverages, ys: rc.raw_risk, color: "#b3261e", width: 2, dash: "5 4" },
  ];
  if (rc.temp_scaled_risk) {
    rcSeries.push({ xs: rc.coverages, ys: rc.temp_scaled_risk, color: "#3730a3", width: 2, dash: "8 3" });
  }
  renderLineChart("rc-chart", {
    width: 540,
    height: 250,
    xLabel: "Coverage (share answered automatically)",
    yLabel: "Selective error rate",
    xMin: 0.1,
    xMax: 1.0,
    yMin: 0,
    yMax: Math.max(0.4, ...rc.raw_risk) + 0.05,
    series: rcSeries,
  });
  document.getElementById("rc-summary").innerHTML = `
    <span class="leg"><i class="swatch" style="background:#0f766e"></i>OversightVLM AURC ${hm.oversight_aurc.toFixed(4)}</span>
    <span class="leg"><i class="swatch" style="background:#b3261e"></i>Raw softmax AURC ${hm.raw_aurc.toFixed(4)}</span>
    ${hm.temp_scaled_aurc !== undefined ? `<span class="leg"><i class="swatch" style="background:#3730a3"></i>Temp-scaled AURC ${hm.temp_scaled_aurc.toFixed(4)}</span>` : ""}
  `;

  const hist = results.training.vlm_history;
  renderLineChart("train-chart", {
    width: 1080,
    height: 220,
    xLabel: "Training epoch",
    yLabel: "Loss / Accuracy",
    xMin: 1,
    xMax: hist.length,
    yMin: 0,
    yMax: Math.max(1.2, ...hist.map((h) => h.loss)),
    vLine: { x: results.meta.config.vlm_epochs, color: "#3730a3", label: "Custom LoRA fine-tuning" },
    series: [
      { xs: hist.map((h) => h.epoch), ys: hist.map((h) => h.loss), color: "#b45309", width: 2.5 },
      { xs: hist.map((h) => h.epoch), ys: hist.map((h) => h.train_acc), color: "#0f766e", width: 2.5 },
    ],
  });
  document.getElementById("train-summary").innerHTML = `
    <span class="leg"><i class="swatch" style="background:#b45309"></i>Cross-entropy loss (final ${hist[hist.length - 1].loss})</span>
    <span class="leg"><i class="swatch" style="background:#0f766e"></i>Training accuracy (final ${(hist[hist.length - 1].train_acc * 100).toFixed(1)}%)</span>
  `;

  // Decision totals in plain English
  document.getElementById("decision-summary").textContent = Object.entries(results.decision_counts)
    .map(([k, v]) => `${ACTION_LABELS[k] || k}: ${v}`)
    .join(" | ");

  // Regime table (Fix 4: render null auto_act_accuracy as "— (0)")
  document.getElementById("regime-tbody").innerHTML = Object.entries(results.regime_breakdown)
    .map(
      ([reg, st]) => {
        const autoAccText =
          st.auto_act_accuracy === null || st.auto_act_accuracy === undefined
            ? "— (0)"
            : `<strong>${(st.auto_act_accuracy * 100).toFixed(1)}%</strong>`;
        return `
      <tr>
        <td><span class="leg"><i class="swatch ${reg}"></i>${REGIME_LABELS[reg] || reg}</span></td>
        <td>${(st.raw_vlm_accuracy * 100).toFixed(1)}%</td>
        <td>${st.avg_max_prob.toFixed(3)}</td>
        <td>${Math.round(st.avg_p_visual * 100)}%</td>
        <td>${Math.round(st.avg_p_answerable * 100)}%</td>
        <td>${Math.round(st.avg_p_correct * 100)}%</td>
        <td>${st.avg_ve_epistemic_drift.toFixed(4)}</td>
        <td>${(st.auto_act_rate * 100).toFixed(1)}%</td>
        <td>${autoAccText}</td>
      </tr>`;
      }
    )
    .join("");

  // Interactive capacity slider (also updates queue explanations dynamically!)
  const slider = document.getElementById("capacity-slider");
  slider.addEventListener("input", async () => {
    currentCapacityPct = Number(slider.value);
    document.getElementById("capacity-value").textContent = `${currentCapacityPct}%`;
    const r = await fetch(`/api/headroom?capacity=${currentCapacityPct / 100}`);
    const data = await r.json();
    renderHeadroom(data);
    renderTriageQueue();
  });

  document.getElementById("filter-decision").addEventListener("change", () => {
    currentPage = 1;
    renderTriageQueue();
  });
  document.getElementById("filter-regime").addEventListener("change", () => {
    currentPage = 1;
    renderTriageQueue();
  });
  document.getElementById("prev-page").addEventListener("click", () => {
    if (currentPage > 1) {
      currentPage -= 1;
      renderTriageQueue();
    }
  });
  document.getElementById("next-page").addEventListener("click", () => {
    currentPage += 1;
    renderTriageQueue();
  });

  renderTriageQueue();
}

init();
