// SCOUT dashboard. Plain JS, no build step. State arrives over server-sent events.
const $ = (id) => document.getElementById(id);
const RAMP = ["--r0", "--r1", "--r2", "--r3", "--r4", "--r5"].map((v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim());
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const pct = (x) => (x == null ? "—" : `${Math.round(x * 100)}%`);
let S = null, selected = null, plantSel = null, frozen = false, detailCache = {};

function riskColor(r) { // one hue, dark to light: higher risk reads brighter on the dark panel
  const i = Math.min(RAMP.length - 1, Math.floor(Math.max(0, Math.min(0.999, r / 0.8)) * RAMP.length));
  return RAMP[i];
}
function inkFor(bg) { return RAMP.indexOf(bg) >= 4 ? "#15130f" : css("--text"); }

const tip = $("tip");
function showTip(e, html) { tip.innerHTML = html; tip.hidden = false; tip.style.left = `${e.clientX + 14}px`; tip.style.top = `${e.clientY + 12}px`; }
function hideTip() { tip.hidden = true; }

async function post(action, extra = {}) {
  const r = await fetch("/api/clock", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ action, ...extra }) });
  render(await r.json());
}
$("reset").onclick = () => post("reset");
$("step").onclick = () => post("step");
$("play").onclick = () => post(S && S.playing ? "pause" : "play");

function render(state) {
  if (frozen) return;
  S = state;
  $("date").textContent = new Date(S.date + "T00:00:00").toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short", year: "numeric" });
  $("progress").style.width = `${(100 * (S.day - S.go_live)) / (S.last_day - S.go_live)}%`;
  $("range").textContent = `live from ${S.first_date} · model retrained ${S.model.retrains}× · trained on outcomes up to ${S.model.trained_through}`;
  $("play").textContent = S.playing ? "Pause" : "Play";
  const tr = S.track_record;
  $("record").innerHTML = tr.flags
    ? `daily top-${S.top_k} alerts that came true<br><b>${pct(tr.hit_rate)}</b> &nbsp;vs ${pct(tr.random_hit_rate)} picking at random · ${tr.flags} alerts`
    : `track record starts once<br>a week has passed`;
  renderSkus();
  renderPlants();
  if (!selected || !S.skus.find((s) => s.sku === selected)) selected = S.skus[0].sku;
  loadDetail(selected);
}

function spark(hist) {
  const w = 132, h = 26, pts = hist.slice(-21);
  if (pts.length < 2) return "";
  const x = (i) => (i / (pts.length - 1)) * (w - 4) + 2, y = (r) => h - 3 - r * (h - 6);
  const d = pts.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p).toFixed(1)}`).join("");
  return `<svg class="spark" viewBox="0 0 ${w} ${h}"><path d="${d}" fill="none" stroke="${css("--muted")}" stroke-width="1.5"/><circle cx="${x(pts.length - 1)}" cy="${y(pts[pts.length - 1])}" r="2.6" fill="${riskColor(pts[pts.length - 1])}"/></svg>`;
}

function renderSkus() {
  const plantSkus = plantSel ? new Set((S.plants.find((p) => p.plant === plantSel) || { skus: [] }).skus) : null;
  $("skus").innerHTML = S.skus.map((s) => {
    const hist = s.spark || [];
    const c = riskColor(s.risk);
    return `<li data-sku="${s.sku}" class="${s.sku === selected ? "sel" : ""} ${plantSkus && !plantSkus.has(s.sku) ? "dim" : ""}">
      <span class="rk">${s.rank}</span>
      <span class="sku">${s.sku}<br><span class="grp">group ${s.group} · ${s.plants.length} plant${s.plants.length > 1 ? "s" : ""}</span></span>
      <span class="pct">${pct(s.risk)}</span>
      <span class="meter"><div style="width:${Math.max(2, s.risk * 100)}%;background:${c}"></div></span>
      <span class="fill">${s.fill_7 == null ? "–" : pct(s.fill_7)}</span>
      ${spark(hist)}
    </li>`;
  }).join("");
  $("idle").textContent = S.idle.length ? `Not scored today, no orders in 28 days: ${S.idle.join(", ")}.` : "";
  document.querySelectorAll("#skus li").forEach((li) => {
    li.onclick = () => { selected = li.dataset.sku; renderSkus(); loadDetail(selected); };
    li.onmousemove = (e) => { const s = S.skus.find((x) => x.sku === li.dataset.sku); showTip(e, `<b>${s.sku}</b> ${pct(s.risk)}<br>${s.why}`); };
    li.onmouseleave = hideTip;
  });
}

function renderPlants() {
  $("plants").innerHTML = S.plants.map((p) => {
    const bg = riskColor(p.risk);
    return `<div class="tile ${p.plant === plantSel ? "sel" : ""}" data-p="${p.plant}" style="background:${bg};color:${inkFor(bg)}">
      <div class="id">${p.plant}</div><div class="v">${pct(p.risk)}</div><div class="n">${p.n_skus} SKUs</div></div>`;
  }).join("");
  document.querySelectorAll(".tile").forEach((t) => {
    const p = S.plants.find((x) => x.plant === +t.dataset.p);
    t.onclick = () => { plantSel = plantSel === p.plant ? null : p.plant; renderPlants(); renderSkus(); };
    t.onmousemove = (e) => showTip(e, `<b>Plant ${p.plant}</b> average risk ${pct(p.risk)}, weighted by recent orders<br>riskiest SKU here: ${p.top_sku} (${pct(p.top_risk)})`);
    t.onmouseleave = hideTip;
  });
}

async function loadDetail(sku) {
  const key = `${sku}@${S.day}`;
  const d = detailCache[key] || (detailCache[key] = await (await fetch(`/api/skus/${encodeURIComponent(sku)}`)).json());
  if (sku !== selected) return;
  $("d-group").textContent = `group ${d.group} · sub-group ${d.subgroup}`;
  $("d-sku").textContent = d.sku;
  $("d-plants").textContent = `made at plant${d.plants.length > 1 ? "s" : ""} ${d.plants.join(", ")}`;
  $("d-risk").textContent = pct(d.risk);
  $("d-risk").style.color = d.risk == null ? css("--muted") : riskColor(Math.max(d.risk, 0.5));
  $("d-why").textContent = d.why;
  drivers(d.drivers);
  flow(d.recent || []);
  history(d.history || []);
}

function drivers(list) {
  const max = Math.max(1, ...list.map((d) => Math.abs(d.log_odds)));
  $("d-drivers").innerHTML = list.map((d) => {
    const w = (Math.abs(d.log_odds) / max) * 48;
    const pos = d.log_odds > 0 ? `left:50%;width:${w}%;background:var(--up)` : `right:50%;width:${w}%;background:var(--down)`;
    return `<div class="row"><span class="lab">${d.label}<b>${d.shown}</b><em>${d.vs_typical}</em></span><span class="dv"><div style="${pos}"></div></span></div>`;
  }).join("");
}

function flow(rows) {
  const svg = $("d-flow"), W = 560, H = 150, n = rows.length;
  if (!n) { svg.innerHTML = ""; return; }
  const max = Math.max(1, ...rows.map((r) => Math.max(r.orders, r.delivered)));
  const bw = W / n, y = (v) => H - 16 - (v / max) * (H - 24);
  let s = `<line x1="0" x2="${W}" y1="${H - 16}" y2="${H - 16}" stroke="${css("--line")}"/>`;
  rows.forEach((r, i) => {
    const x = i * bw;
    s += `<rect x="${x + 1}" y="${y(r.orders)}" width="${bw / 2 - 1.5}" height="${H - 16 - y(r.orders)}" rx="1.5" fill="${css("--ord")}"><title>${r.date}: ordered ${Math.round(r.orders)}</title></rect>`;
    s += `<rect x="${x + bw / 2}" y="${y(r.delivered)}" width="${bw / 2 - 1.5}" height="${H - 16 - y(r.delivered)}" rx="1.5" fill="${css("--del")}"><title>${r.date}: delivered ${Math.round(r.delivered)}</title></rect>`;
  });
  s += `<text x="0" y="${H - 2}" fill="${css("--faint")}" font-size="10" font-family="JBM">${rows[0].date}</text><text x="${W}" y="${H - 2}" text-anchor="end" fill="${css("--faint")}" font-size="10" font-family="JBM">${rows[n - 1].date}</text>`;
  svg.innerHTML = s;
}

function history(pts) {
  const svg = $("d-hist"), W = 560, H = 140;
  if (pts.length < 2) { svg.innerHTML = `<text x="0" y="20" fill="${css("--faint")}" font-size="11">Scores build up as the days play.</text>`; return; }
  const x = (i) => 6 + (i / (pts.length - 1)) * (W - 12), y = (r) => H - 18 - r * (H - 28);
  let s = "";
  [0, 0.5, 1].forEach((g) => { s += `<line x1="0" x2="${W}" y1="${y(g)}" y2="${y(g)}" stroke="${css("--line")}"/><text x="${W}" y="${y(g) - 3}" text-anchor="end" fill="${css("--faint")}" font-size="9.5" font-family="JBM">${g * 100}%</text>`; });
  s += `<path d="${pts.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p.risk).toFixed(1)}`).join("")}" fill="none" stroke="${css("--r4")}" stroke-width="2"/>`;
  pts.forEach((p, i) => {
    if (p.shortfall == null) return;
    s += `<circle cx="${x(i)}" cy="${y(p.risk)}" r="3.4" fill="${p.shortfall ? css("--text") : css("--panel")}" stroke="${css("--text")}" stroke-width="1.4"><title>${p.date}: risk ${pct(p.risk)}, next week ${p.shortfall ? "fell short" : "did not"} (delivered ${pct(p.fill_next)})</title></circle>`;
  });
  s += `<text x="0" y="${H - 2}" fill="${css("--faint")}" font-size="10" font-family="JBM">${pts[0].date}</text><text x="${W}" y="${H - 2}" text-anchor="end" fill="${css("--faint")}" font-size="10" font-family="JBM">${pts[pts.length - 1].date}</text>`;
  svg.innerHTML = s;
}

// live updates
const es = new EventSource("/api/stream");
es.onmessage = (e) => render(JSON.parse(e.data));
// hooks used by the demo recorder
window.scout = { select: (sku) => { selected = sku; renderSkus(); loadDetail(sku); }, plant: (p) => { plantSel = p; renderPlants(); renderSkus(); }, freeze: (f) => { frozen = f; }, state: () => S };
