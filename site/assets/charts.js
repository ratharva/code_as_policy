// Charts for the SkillForge page. Plain SVG, no dependencies.
// Every number comes from assets/results.json (written by scripts/site_data.py).
// Colours: the first three slots of a CVD-validated categorical palette, used in fixed order.
//   slot 1 blue   = with simulator / library + 10 demos   (the condition being tested)
//   slot 2 orange = offline only   / no library           (the baseline)
//   slot 3 aqua   = library + 50 demos
// Two of these sit below 3:1 contrast on the page, so every mark has a value label or a table view.

const NS = "http://www.w3.org/2000/svg";
const C = { s1: "var(--series-1)", s2: "var(--series-2)", s3: "var(--series-3)" };

const el = (tag, attrs = {}, parent) => {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
};
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const pct = (v) => `${(+v).toFixed(v >= 99.95 || v % 1 === 0 ? 0 : 1)}%`;
const usd = (v) => `$${v.toFixed(2)}`;

// ---- tooltip -------------------------------------------------------------------------------
const tip = document.createElement("div");
tip.className = "viz-tip";
tip.setAttribute("role", "status");
document.body.appendChild(tip);
function bindTip(node, html) {
  node.setAttribute("tabindex", "0");
  node.setAttribute("aria-label", html.replace(/<[^>]+>/g, " "));
  const show = (e) => {
    tip.innerHTML = html;
    tip.style.display = "block";
    const r = node.getBoundingClientRect();
    const x = e && e.clientX ? e.clientX : r.left + r.width / 2;
    const y = e && e.clientY ? e.clientY : r.top;
    const w = tip.offsetWidth;
    tip.style.left = `${Math.min(window.innerWidth - w - 8, Math.max(8, x - w / 2))}px`;
    tip.style.top = `${y - tip.offsetHeight - 14 + window.scrollY}px`;
  };
  node.addEventListener("mousemove", show);
  node.addEventListener("focus", () => show());
  node.addEventListener("mouseleave", () => (tip.style.display = "none"));
  node.addEventListener("blur", () => (tip.style.display = "none"));
}

// ---- shared pieces -------------------------------------------------------------------------
function legend(host, series) {
  const lg = document.createElement("div");
  lg.className = "viz-legend";
  for (const s of series) {
    const it = document.createElement("span");
    it.innerHTML = `<i class="sw ${s.shape || ""}" style="--c:${s.color}"></i>${s.name}`;
    lg.appendChild(it);
  }
  host.appendChild(lg);
}
function tableView(host, head, rows, caption) {
  const d = document.createElement("details");
  d.className = "viz-table";
  d.innerHTML = `<summary>Table view</summary>`;
  const t = document.createElement("table");
  t.innerHTML = `<caption>${caption}</caption><thead><tr>${head.map((h, i) => `<th${i ? ' style="text-align:right"' : ""}>${h}</th>`).join("")}</tr></thead>`;
  const tb = document.createElement("tbody");
  for (const r of rows) tb.innerHTML += `<tr>${r.map((c, i) => `<td${i ? ' style="text-align:right"' : ""}>${c}</td>`).join("")}</tr>`;
  t.appendChild(tb);
  const w = document.createElement("div");
  w.className = "table-wrap";
  w.appendChild(t);
  d.appendChild(w);
  host.appendChild(d);
}
function xAxis(svg, x, ticks, y0, y1, fmt) {
  const g = el("g", { class: "axis" }, svg);
  for (const t of ticks) {
    el("line", { x1: x(t), x2: x(t), y1: y0, y2: y1, class: "grid" }, g);
    const lab = el("text", { x: x(t), y: y1 + 18, "text-anchor": "middle" }, g);
    lab.textContent = fmt(t);
  }
}

// ---- dumbbell: offline -> sim per row, in one or more panels --------------------------------
function dumbbell(host, { panels, series, domain, ticks, fmt, label = 168 }) {
  legend(host, series);
  const wrap = document.createElement("div");
  wrap.className = "viz-panels";
  host.appendChild(wrap);
  for (const p of panels) {
    const box = document.createElement("div");
    box.innerHTML = `<p class="viz-panel-title">${p.title}</p>`;
    wrap.appendChild(box);
    const W = 460, rowH = 46, top = 8, H = top + p.rows.length * rowH + 30;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": p.title }, box);
    const x = (v) => label + ((v - domain[0]) / (domain[1] - domain[0])) * (W - label - 22);
    xAxis(svg, x, ticks, top, H - 30, fmt);
    p.rows.forEach((r, i) => {
      const y = top + i * rowH + rowH / 2;
      const name = el("text", { x: 0, y: y + 5, class: "row-label" }, svg);
      name.textContent = r.label;
      el("line", { x1: x(r.a), x2: x(r.b), y1: y, y2: y, class: "connector" }, svg);
      [[r.a, series[0], "a"], [r.b, series[1], "b"]].forEach(([v, s, k]) => {
        el("circle", { cx: x(v), cy: y, r: 6, fill: s.color, class: "dot" }, svg);
        const hit = el("circle", { cx: x(v), cy: y, r: 14, class: "hit" }, svg);
        bindTip(hit, `<b>${r.label}</b><br>${s.name}: ${fmt(v)}${r.note ? `<br><small>${r.note[k]}</small>` : ""}`);
      });
      // each value label sits beside its own dot: the larger value to the right, the smaller to the left
      const [lo, hi] = r.b >= r.a ? [["a", r.a], ["b", r.b]] : [["b", r.b], ["a", r.a]];
      const lh = el("text", { x: x(hi[1]) + 11, y: y + 4, class: hi[0] === "b" ? "val" : "val muted" }, svg);
      lh.textContent = fmt(hi[1]);
      const ll = el("text", { x: x(lo[1]) - 11, y: y + 4, class: lo[0] === "b" ? "val" : "val muted", "text-anchor": "end" }, svg);
      ll.textContent = fmt(lo[1]);
    });
  }
}

// ---- grouped horizontal bars ---------------------------------------------------------------
function bars(host, { rows, series, max, ticks, fmt, label = 190, barH = 14 }) {
  legend(host, series);
  const W = 920, gap = 2, groupPad = 16, top = 6;
  const groupH = series.length * barH + (series.length - 1) * gap + groupPad;
  const H = top + rows.length * groupH + 26;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, host);
  const x = (v) => label + (v / max) * (W - label - 70);
  xAxis(svg, x, ticks, top, H - 26, fmt);
  rows.forEach((r, i) => {
    const y0 = top + i * groupH + groupPad / 2;
    const name = el("text", { x: 0, y: y0 + (groupH - groupPad) / 2 + 5, class: "row-label" }, svg);
    name.textContent = r.label;
    series.forEach((s, j) => {
      const v = r.values[j];
      if (v == null) return;
      const y = y0 + j * (barH + gap);
      const w = Math.max(2, x(v) - x(0));
      // square at the baseline, 4px round at the data end
      el("path", { d: `M${x(0)},${y}h${w - 4}a4,4 0 0 1 4,4v${barH - 8}a4,4 0 0 1 -4,4h${-(w - 4)}z`, fill: s.color }, svg);
      const hit = el("rect", { x: x(0), y: y - 1, width: Math.max(w, 30), height: barH + 2, class: "hit" }, svg);
      bindTip(hit, `<b>${r.label}</b><br>${s.name}: ${fmt(v)}${r.tips ? `<br><small>${r.tips[j]}</small>` : ""}`);
      const t = el("text", { x: x(0) + w + 6, y: y + barH - 3, class: "val" }, svg);
      t.textContent = fmt(v);
    });
  });
  el("line", { x1: x(0), x2: x(0), y1: top, y2: H - 26, class: "baseline" }, svg);
}

// ---- strip plot: one dot per run, rows per setup, small multiples per task -------------------
function strip(host, { facets, domain, ticks, fmt, color, label = 210 }) {
  for (const f of facets) {
    const box = document.createElement("div");
    box.innerHTML = `<p class="viz-panel-title">${f.title}</p>`;
    host.appendChild(box);
    const W = 920, rowH = 30, top = 6, H = top + f.rows.length * rowH + 26;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": f.title }, box);
    const x = (v) => label + ((Math.min(v, domain[1]) - domain[0]) / (domain[1] - domain[0])) * (W - label - 30);
    xAxis(svg, x, ticks, top, H - 26, fmt);
    f.rows.forEach((r, i) => {
      const y = top + i * rowH + rowH / 2;
      const name = el("text", { x: 0, y: y + 5, class: "row-label" }, svg);
      name.textContent = r.label;
      el("line", { x1: x(domain[0]), x2: x(domain[1]), y1: y, y2: y, class: "lane" }, svg);
      r.points.forEach((p, k) => {
        const jitter = (k - (r.points.length - 1) / 2) * 7;
        const attrs = p.failed
          ? { cx: x(p.v), cy: y + jitter, r: 5.5, class: "dot failed" }
          : { cx: x(p.v), cy: y + jitter, r: 5.5, fill: color, class: "dot" };
        el("circle", attrs, svg);
        const hit = el("circle", { cx: x(p.v), cy: y + jitter, r: 12, class: "hit" }, svg);
        bindTip(hit, p.tip);
      });
    });
  }
}

// ---- data -> figures -----------------------------------------------------------------------
const NO_POLICY = [
  // Qwen runs that ended without a policy, so they have no report.json.
  { task: "swap_cubes", model: "Qwen (local) baseline", run: "qwen-lib10-r1", why: "crashed: llama-server returned a malformed tool call (fixed with a retry)" },
  { task: "invert_stack", model: "Qwen (local) baseline", run: "qwen-lib10-r1", why: "ran out of context at 64k tokens" },
  { task: "invert_stack", model: "Qwen (local) baseline", run: "qwen-lib10-r2", why: "ran out of context at 64k tokens" },
  { task: "invert_stack", model: "Qwen (local) + harness fixes", run: "qwenfix-lib10-r1", why: "stopped by hand at turn 37: still exploring, no policy written" },
];

function build(rs) {
  const rob = (r) => 100 * (r.nudge + r.drop) / 2;
  const pick = (f) => rs.filter(f);

  // Figure 1 + 2: Phase 4, offline vs sim
  const batches = [
    ["Sonnet 5.5 · medium", "Sonnet 5.5", "medium"],
    ["Sonnet 5.5 · high", "Sonnet 5.5", "high"],
    ["Opus 5.5 · high", "Opus 5.5", "high"],
    ["GPT-6.2 Astra · high", "GPT-6.2 Astra", "high"],
  ];
  const p4 = batches.map(([label, m, e]) => {
    const g = (s) => pick((r) => r.phase === "p4" && r.model === m && r.effort === e && r.setup === s);
    const off = g("offline"), sim = g("sim");
    return { label, off, sim };
  });
  const sOff = { name: "Offline only (PCP setting)", color: C.s2 };
  const sSim = { name: "With simulator rollouts", color: C.s1 };
  const f1 = document.getElementById("fig-robustness");
  if (f1) {
    dumbbell(f1, {
      series: [sOff, sSim], domain: [50, 100], ticks: [50, 60, 70, 80, 90, 100], fmt: pct,
      panels: [
        { title: "Mean over 6 runs", rows: p4.map((b) => ({ label: b.label, a: mean(b.off.map(rob)), b: mean(b.sim.map(rob)) })) },
        { title: "Worst single run", rows: p4.map((b) => {
          const wo = b.off.reduce((m, r) => (rob(r) < rob(m) ? r : m)), ws = b.sim.reduce((m, r) => (rob(r) < rob(m) ? r : m));
          return { label: b.label, a: rob(wo), b: rob(ws), note: { a: `${wo.task} · ${wo.run}`, b: `${ws.task} · ${ws.run}` } };
        }) },
      ],
    });
    tableView(f1, ["Model · effort", "Offline mean", "Offline worst", "Sim mean", "Sim worst"],
      p4.map((b) => [b.label, pct(mean(b.off.map(rob))), pct(Math.min(...b.off.map(rob))), pct(mean(b.sim.map(rob))), pct(Math.min(...b.sim.map(rob)))]),
      "Robustness = mean of nudge and drop success, 100 test episodes each; 6 runs per cell (lift_red and stack_red_on_green × 3).");
  }
  const f2 = document.getElementById("fig-p4-cost");
  if (f2) {
    const rows = p4.map((b) => ({
      label: b.label, values: [mean(b.off.map((r) => r.usd)), mean(b.sim.map((r) => r.usd))],
      tips: [`${Math.round(mean(b.off.map((r) => r.turns)))} turns on average`, `${Math.round(mean(b.sim.map((r) => r.turns)))} turns on average`],
    }));
    bars(f2, { rows, series: [sOff, sSim], max: 3.5, ticks: [0, 1, 2, 3], fmt: usd });
    tableView(f2, ["Model · effort", "Offline $/run", "Sim $/run"], rows.map((r) => [r.label, usd(r.values[0]), usd(r.values[1])]),
      "Mean API cost per agent run, 6 runs per cell. Excludes the final 300-episode test, which runs no model.");
  }

  // Figure 3: library cost per task
  const tasks = [
    ["lift_green", "p5"], ["stack_green_on_red", "p5"], ["place_red_beside_green", "p5"],
    ["swap_cubes", "p5b"], ["invert_stack", "p5b"], ["push_red_to_green", "p5b"],
  ];
  const setups = [
    { key: "scratch50", name: "No library · 50 demos", color: C.s2 },
    { key: "lib50", name: "Library · 50 demos", color: C.s3 },
    { key: "lib10", name: "Library · 10 demos", color: C.s1 },
  ];
  const f3 = document.getElementById("fig-library");
  if (f3) {
    const ctl = document.createElement("div");
    ctl.className = "viz-filter";
    ctl.setAttribute("role", "group");
    ctl.setAttribute("aria-label", "Model");
    const plot = document.createElement("div");
    const draw = (model) => {
      plot.innerHTML = "";
      const rows = tasks.map(([t, ph]) => {
        const cell = (s) => pick((r) => r.phase === ph && r.task === t && r.model === model && r.setup === s);
        const cs = setups.map((s) => cell(s.key));
        return {
          label: `${t}${ph === "p5b" ? " ·  harder" : ""}`,
          values: cs.map((c) => mean(c.map((r) => r.usd))),
          tips: cs.map((c) => `${Math.round(mean(c.map((r) => r.turns)))} turns · worst condition ${pct(Math.min(...c.map((r) => 100 * Math.min(r.clean, r.nudge, r.drop))))}`),
        };
      });
      bars(plot, { rows, series: setups, max: 1.8, ticks: [0, 0.5, 1, 1.5], fmt: usd, barH: 11, label: 210 });
      tableView(plot, ["Task", ...setups.map((s) => s.name)], rows.map((r) => [r.label, ...r.values.map(usd)]),
        `${model}: mean API cost per run, 3 runs per cell, all with simulator rollouts and nudge + drop perturbations.`);
    };
    for (const m of ["Sonnet 5.5", "GPT-6.2 Astra"]) {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = m;
      b.addEventListener("click", () => {
        ctl.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x === b));
        draw(m);
      });
      ctl.appendChild(b);
    }
    f3.appendChild(ctl);
    f3.appendChild(plot);
    ctl.querySelector("button").click();
  }

  // Figures 4 + 5: local Qwen vs the API models, per run
  const qTasks = ["lift_green", "swap_cubes", "invert_stack"];
  const qRows = [
    ["Sonnet 5.5", "Sonnet 5.5"], ["GPT-6.2 Astra", "GPT-6.2 Astra"],
    ["Qwen · baseline", "Qwen (local) baseline"], ["Qwen · harness fixes", "Qwen (local) + harness fixes"],
    ["Qwen · fixes + working method", "Qwen (local) + working method"],
  ];
  const runsFor = (t, m) => pick((r) => r.task === t && r.model === m && r.setup === "lib10" && (r.phase !== "p4"));
  const qTip = (r) => `<b>${r.model}</b> · ${r.run}<br>clean / nudge / drop: ${[r.clean, r.nudge, r.drop].map((v) => Math.round(100 * v)).join(" / ")}%<br>${r.turns} turns · ${(r.seconds / 60).toFixed(1)} agent min · ${r.usd ? usd(r.usd) : "$0 (local)"}`;
  const f4 = document.getElementById("fig-qwen-score");
  const f5 = document.getElementById("fig-qwen-time");
  const tableRows = [];
  const facets = (val, withFailed) => qTasks.map((t) => ({
    title: t,
    rows: qRows.map(([label, m]) => {
      const pts = runsFor(t, m).map((r) => ({ v: val(r), tip: qTip(r) }));
      if (withFailed) NO_POLICY.filter((n) => n.task === t && n.model === m).forEach((n) => pts.push({ v: 0, failed: true, tip: `<b>${m}</b> · ${n.run}<br>No policy: ${n.why}` }));
      return { label, points: pts };
    }).filter((r) => r.points.length),
  }));
  for (const t of qTasks) for (const [label, m] of qRows) {
    for (const r of runsFor(t, m)) tableRows.push([`${t} · ${label} · ${r.run}`, `${Math.round(100 * r.clean)} / ${Math.round(100 * r.nudge)} / ${Math.round(100 * r.drop)}`, r.turns, (r.seconds / 60).toFixed(1), r.usd ? usd(r.usd) : "$0"]);
    for (const n of NO_POLICY.filter((n) => n.task === t && n.model === m)) tableRows.push([`${t} · ${label} · ${n.run}`, `no policy (${n.why})`, "–", "–", "$0"]);
  }
  if (f4) {
    legend(f4, [{ name: "One run (mean of clean, nudge, drop)", color: C.s1 }, { name: "Run ended with no policy", color: "transparent", shape: "hollow" }]);
    strip(f4, { facets: facets((r) => 100 * (r.clean + r.nudge + r.drop) / 3, true), domain: [0, 100], ticks: [0, 25, 50, 75, 100], fmt: (v) => `${v}%`, color: C.s1 });
    tableView(f4, ["Task · setup · run", "Clean / nudge / drop %", "Turns", "Agent min", "Cost"], tableRows,
      "Library + 10 demos + simulator rollouts. Qwen runs had a 60-turn limit; 100 test episodes per condition.");
  }
  if (f5) {
    strip(f5, { facets: facets((r) => r.seconds / 60, false), domain: [0, 20], ticks: [0, 5, 10, 15, 20], fmt: (v) => `${v} min`, color: C.s1 });
  }
}

fetch("assets/results.json").then((r) => r.json()).then(build).catch((e) => {
  for (const id of ["fig-robustness", "fig-p4-cost", "fig-library", "fig-qwen-score", "fig-qwen-time"]) {
    const n = document.getElementById(id);
    if (n) n.textContent = `Chart data could not be loaded (${e}). Serve the folder over HTTP rather than opening the file directly.`;
  }
});
