// Charts for the SkillForge page. Plain SVG, no dependencies.
// Every number comes from assets/results.json (written by scripts/site_data.py).
// Colours: the first three slots of a CVD-validated categorical palette, used in fixed order.
//   slot 1 blue   = library + 10 demos   slot 2 orange = no library   slot 3 aqua = library + 50 demos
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

// ---- data -> figure ------------------------------------------------------------------------
function build(rs) {
  const tasks = [
    ["lift_green", "library_close"], ["stack_green_on_red", "library_close"], ["place_red_beside_green", "library_close"],
    ["swap_cubes", "library_far"], ["invert_stack", "library_far"], ["push_red_to_green", "library_far"],
  ];
  const setups = [
    { key: "scratch50", name: "Agent 1 · no library, 50 demos", color: C.s2 },
    { key: "lib50", name: "Agent 2 · library, 50 demos", color: C.s3 },
    { key: "lib10", name: "Agent 3 · library, 10 demos", color: C.s1 },
  ];
  const f3 = document.getElementById("fig-library");
  if (!f3) return;
  const ctl = document.createElement("div");
  ctl.className = "viz-filter";
  ctl.setAttribute("role", "group");
  ctl.setAttribute("aria-label", "Model");
  const plot = document.createElement("div");
  const draw = (model) => {
    plot.innerHTML = "";
    const rows = tasks.map(([t, study]) => {
      const cs = setups.map((s) => rs.filter((r) => r.study === study && r.task === t && r.model === model && r.setup === s.key));
      return {
        label: `${t}${study === "library_far" ? " · further" : ""}`,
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

fetch("assets/results.json").then((r) => r.json()).then(build).catch((e) => {
  const n = document.getElementById("fig-library");
  if (n) n.textContent = `Chart data could not be loaded (${e}). Serve the folder over HTTP rather than opening the file directly.`;
});
