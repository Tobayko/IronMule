"""Static, dependency-free UI for the read-only local monitor."""

LIVE_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light"><title>Live monitor · IronMule</title>
<style>
:root{--green:#08765a;--ink:#192f2a;--muted:#506960;--line:#cfdbd3;--paper:#f5f7f2;--mono:"IBM Plex Mono",ui-monospace,monospace;--sans:Inter,"Segoe UI",system-ui,sans-serif}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.5 var(--sans)}
button,input{font:inherit}
a{color:inherit}
button{cursor:pointer}
button:focus-visible,a:focus-visible,input:focus-visible,summary:focus-visible{outline:3px solid #d48213;outline-offset:4px}
.shell{min-height:100vh;display:grid;grid-template-columns:210px minmax(0,1fr)}
aside{background:#102e27;color:#deeae3;display:flex;flex-direction:column;padding:30px 20px;gap:38px}
aside strong{font-size:23px;letter-spacing:-1.3px}
.brand{display:flex;align-items:center;gap:10px}
.mark{display:inline-block;width:24px;height:24px;background:linear-gradient(120deg,transparent 0 12%,#9cf1ae 13% 33%,transparent 34% 43%,#9cf1ae 44% 63%,transparent 64%);transform:skew(-6deg)}
nav{display:grid;gap:5px}
.sectionlabel{font:600 10px/1.4 var(--mono);letter-spacing:.1em;text-transform:uppercase;color:#a8c6b8;margin:0 0 8px}
nav button,.chatlink{color:#cadfd2;background:transparent;border:0;text-align:left;text-decoration:none;border-radius:8px;padding:10px 12px;display:flex;gap:10px;align-items:center;font-size:14px;font-weight:600}
nav button[aria-current=page]{background:#244b3f;color:#effff3}
nav button:hover,.chatlink:hover{background:#204438}
.icon{font:16px var(--mono);width:16px}
.footer{margin-top:auto;border-top:1px solid #345448;padding-top:18px;color:#b7cbbc;font-size:12px}
.footer time{display:block;color:#eef5ea;font:12px var(--mono);margin-top:4px}
main{min-width:0;max-width:1450px;padding:26px clamp(20px,4vw,68px) 50px;width:100%;margin:auto}
.top{display:flex;align-items:center;justify-content:space-between;gap:14px;border-bottom:1px solid var(--line);padding-bottom:18px;color:var(--muted);font-size:13px}
.top b{color:var(--ink)}
.update{background:#e8eee6;border:1px solid #bbcbbd;border-radius:20px;padding:5px 12px;color:#254d3d;font-size:12px;font-weight:650}
h1{font-size:clamp(35px,4.7vw,68px);line-height:1.02;letter-spacing:-.065em;margin:0}
h2{font-size:22px;letter-spacing:-.045em;margin:0}
h3{font-size:15px;letter-spacing:-.025em;margin:0}
.title{display:flex;justify-content:space-between;align-items:center;gap:14px;margin-top:34px}
.context{color:var(--muted);margin:10px 0 21px;font:13px/1.5 var(--mono);overflow-wrap:anywhere}
.state{white-space:nowrap;border:1px solid var(--line);background:white;padding:5px 10px;border-radius:18px;font:600 12px var(--mono);display:flex;align-items:center;gap:7px}
.dot{width:7px;height:7px;border-radius:50%;background:#8a9c91}
.state[data-tone=good] .dot{background:#18915b}
.state[data-tone=warn] .dot{background:#bd720d}
.state[data-tone=bad] .dot{background:#bc463c}
.hero{display:grid;grid-template-columns:minmax(0,1fr) minmax(165px,1fr);align-items:center;border-radius:15px;background:#183c32;color:#f5fcf5;padding:clamp(18px,2.6vw,38px);gap:28px}
.kicker{color:#bbdac7;font-size:13px;font-weight:650}
.big{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap}
.big strong{font-size:clamp(48px,5.3vw,77px);line-height:1.18;letter-spacing:-.075em;font-weight:590;font-variant-numeric:tabular-nums}
.big span{color:#c2deca;font:14px var(--mono)}
.herotext{color:#c1d5c6;display:block;font-size:12px;margin-top:5px}
.chart{position:relative;height:105px}
canvas{width:100%;height:100%;display:block}
.chart small{position:absolute;bottom:0;right:1px;color:#c1d5c6;font:10px var(--mono)}
.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));margin:14px 0 26px;gap:12px}
.card,.panel{background:#fff;border:1px solid var(--line);border-radius:12px}
.card{padding:16px 19px}
.card span,.card small{display:block;font-size:12px;color:var(--muted)}
.card strong{display:block;font-size:clamp(23px,2.7vw,34px);letter-spacing:-.06em;font-weight:620;font-variant-numeric:tabular-nums}
.card small{font-size:11px}
.panel{padding:18px 21px;margin:12px 0}
.panelhead{display:flex;justify-content:space-between;align-items:baseline;gap:10px;flex-wrap:wrap}
.caption{font:11px var(--mono);color:var(--muted)}
.timing-note{font-size:13px;color:var(--muted);margin:10px 0 0}
.phases{margin-top:15px;border-top:1px solid var(--line);padding-top:13px}
.phase-bar{display:flex;height:10px;border-radius:4px;overflow:hidden;margin:10px 0}
.phase-bar i,.phase-legend dt:before{background:var(--phase)}
.phase-legend dt:before{content:"";display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:6px}
.phase-legend div:nth-child(1),.phase-bar i:nth-child(1){--phase:#b67211}
.phase-legend div:nth-child(2),.phase-bar i:nth-child(2){--phase:#37619c}
.phase-legend div:nth-child(3),.phase-bar i:nth-child(3){--phase:var(--green)}
.table-shelf{overflow:auto}
.table-shelf:focus-visible{outline:2px solid var(--green);outline-offset:3px}
.table-shelf[data-scroll=true]:before{content:"↔  Scroll for more columns";display:block;position:sticky;left:0;margin-top:8px;color:var(--green);font-size:12px}
.table-shelf[data-scroll=true] .rows :is(th,td):first-child{position:sticky;left:0;background:#fff;box-shadow:1px 0 var(--line)}
.rows{width:100%;border-collapse:collapse;font-size:13px;margin-top:12px;white-space:nowrap}
.rows :is(th,td){padding:9px 10px;border-top:1px solid #dce5dc;text-align:right;font-variant-numeric:tabular-nums}
.rows :is(th,td):first-child{text-align:left;padding-left:0}
.rows :is(th,td):last-child{padding-right:0}
.rows th{color:var(--muted);font-size:11px;font-weight:600}
.rows td{font-family:var(--mono);font-size:12px}
.rows td:first-child{font-weight:600}
.empty{color:var(--muted);margin:15px 0 4px;font-size:14px}
.details{margin-top:11px;display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}
.details dt{font-size:11px;color:var(--muted)}
.details dd{margin:2px 0;font:13px var(--mono);overflow-wrap:anywhere}
.notice{padding:10px 14px;margin:12px 0;border:1px solid #d2b277;color:#704f17;background:#fff8e9;border-radius:9px;font-size:13px}
.auth input{max-width:95%;padding:5px;border:1px solid #9daea0;border-radius:4px}
.auth button{border:1px solid #9daea0;border-radius:4px;padding:5px 9px}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
[hidden]{display:none!important}
@media(max-width:800px){.shell{grid-template-columns:142px minmax(0,1fr)}
aside{padding:22px 10px}
.brand{gap:5px}
.brand strong{font-size:21px}
main{padding:20px 18px}
.hero{gap:12px}
.cards{gap:7px}
.card{padding:12px}
.panel{padding:15px}
}
@media(max-width:620px){.shell{display:block}
aside{display:block;padding:12px 14px}
.brand{float:left;margin-right:10px}
.brand strong{font-size:17px}
.mark{width:17px;height:17px}
nav{display:flex;flex-wrap:wrap;justify-content:flex-end;gap:0}
nav button,.chatlink{font-size:12px;padding:4px 7px}
.icon,nav .sectionlabel,.footer{display:none}
main{padding:16px 13px 32px}
.title{margin-top:22px}
.hero{grid-template-columns:minmax(0,1fr) 35%;gap:6px}
.chart{height:74px}
.cards{margin-bottom:16px}
.card{padding:10px 8px}
.card span{min-height:30px}
.details{grid-template-columns:repeat(2,minmax(0,1fr))}
.card{overflow-wrap:anywhere}
.top{padding-bottom:12px}
}
</style></head><body><div class="shell">
<aside><div class="brand"><i class="mark" aria-hidden="true"></i><strong>IronMule</strong></div>
<nav aria-label="Workspace"><div class="sectionlabel">Workspace</div><button id="runtimeTab"><span class="icon" aria-hidden="true">⌁</span>Inference</button><button id="benchTab"><span class="icon" aria-hidden="true">▥</span>Benchmarks</button><a class="chatlink" id="chat" href="/" hidden><span class="icon" aria-hidden="true">↗</span>Chat</a></nav>
<div class="footer">Last synchronized<time id="clock">Waiting for data</time></div></aside>
<main><div class="top"><span>Workspace &nbsp; / &nbsp; <b>Live monitor</b></span><button id="refresh" class="update" aria-pressed="true">Pause updates</button></div>
<div id="message" class="notice" role="status" hidden></div><form id="auth" class="notice auth" hidden><label>Server API key <input id="key" type="password" autocomplete="off"></label> <button>Connect</button></form>
<div class="title"><h1 id="title">Inference</h1><span class="state" id="state"><i class="dot"></i><span id="stateText">Connecting</span></span></div>
<p class="context" id="context">Waiting for the first update</p>
<p class="notice" id="provider" hidden></p>
<p class="notice" id="widthNotice" role="status" hidden></p>
<section class="hero" aria-labelledby="rateLabel"><div><div id="rateLabel" class="kicker">Last completion throughput</div><div class="big"><strong id="rate">—</strong><span>tok/s</span></div><small class="herotext" id="scope"></small></div><div class="chart"><canvas id="plot" aria-hidden="true"></canvas><small id="plotLabel"></small></div></section>
<div class="cards" id="cards"></div>
<section class="panel" id="windowPanel" aria-labelledby="windowTitle" hidden>
<div class="panelhead"><h2 id="windowTitle">Recent completions</h2><span class="caption" id="windowCount"></span></div>
<dl class="details" id="windowDetails"></dl>
<p class="timing-note" id="windowNote"></p>
<div class="phases"><div class="panelhead"><h3>Average request time</h3><span class="caption" id="meanTime"></span></div>
<div class="phase-bar" aria-hidden="true" id="phaseBar"></div><dl class="details phase-legend" id="phaseLegend"></dl></div>
</section>
<section class="panel" id="learnerPanel" aria-labelledby="learnerTitle" hidden>
<div class="panelhead"><h2 id="learnerTitle">Scheduling learner</h2><span class="caption" id="learnerMode"></span></div>
<dl class="details" id="learnerDetails"></dl></section>
<section class="panel" id="placementPanel" hidden><div class="panelhead"><h2>Hardware routing</h2><span id="placementPhase" class="caption"></span></div><dl class="details" id="placementDetails"></dl></section>
<section class="panel" id="admissionPanel" hidden><div class="panelhead"><h2 id="admissionTitle">Prompt admission tuning</h2><span id="admissionState" class="caption"></span></div><dl class="details" id="admissionDetails"></dl></section>
<section class="panel"><div class="panelhead"><h2 id="detailTitle">Runtime</h2><span id="detailBadge" class="caption"></span></div><dl class="details" id="details"></dl></section>
<section class="panel"><div class="panelhead"><h2 id="tableTitle">Request history</h2><span id="rowCount" class="caption"></span></div><div class="table-shelf" role="region" aria-labelledby="tableTitle"><table class="rows" id="table"></table></div><p id="empty" class="empty"></p>
<p id="timingNote" class="timing-note" hidden>Time per output token (TPOT) estimates the interval from first to last visible text divided by the reported completion tokens minus one. Coverage counts streams with measurable timing. A dash means unavailable. Single-token and fully buffered replies have no measurable interval.</p></section>
<section class="panel" id="loadPanel" hidden><div class="panelhead"><h2>Paired engine ratios</h2></div>
<p class="timing-note">Each value is the median across repeats of IronMule divided by the comparison engine. Higher throughput and lower latencies are better. TPOT ratios require complete timing coverage for both engines.</p>
<p class="timing-note" id="gapNote" hidden>Gaps measure pauses between visible stream events. One event can contain several tokens. The p95 ratios compare each request’s first pause and longest pause across the workload.</p>
<div class="table-shelf" role="region" aria-label="Paired engine ratios"><table class="rows" id="loadTable"></table></div><p class="empty" id="loadEmpty"></p></section>
<section class="panel" id="paired" hidden><div class="panelhead"><h2>Paired deployment results</h2></div>
<p>Ratios use IronMule GGUF divided by vLLM AWQ. Higher throughput and lower first-token latency are faster.</p>
<div class="table-shelf" role="region" aria-label="Paired deployment results"><table class="rows" id="pairedTable"></table></div><p class="empty" id="pairedEmpty"></p></section>
<p class="sr" role="status" id="announce"></p></main></div>
<script>
"use strict";
const sharedWatch = document.documentElement.dataset.watch === "shared";
const $ = (id) => document.getElementById(id),
  present = (n) => typeof n === "number" && Number.isFinite(n);
const fmt = (n, d = 1) => (present(n) ? n.toLocaleString(undefined, { maximumFractionDigits: d }) : "—");
const ms = (n) => present(n) ? fmt(n, 2) + " ms" : "—";
const ratio = (value) => present(value) ? fmt(value, 3) + "×" : "—";
const engineName = (e) => ({ ironmule: "IronMule", llama_cpp: "llama.cpp", vllm: "vLLM", ironmule_gguf: "IronMule GGUF", vllm_awq: "vLLM AWQ", stock: "Split KV", batch: "Grouped prefill", shared: "Shared KV" })[e] || "—";
const at = (t) => (present(t) ? new Date(t * 1000).toLocaleTimeString() : "—");
const txt = (id, v) => {
  $(id).textContent = v;
};
function el(tag, value, cls) {
  const n = document.createElement(tag);
  if (value != null) n.textContent = value;
  if (cls) n.className = cls;
  return n;
}
function requestedView() {
  return { "#benchmarks": "benchmark", "#inference": "runtime" }[location.hash] || null;
}
let sawBenchmark = false,
  connected = false;
let data = null,
  chosen = requestedView(),
  timer = null,
  paused = false,
  busy = false,
  locked = false,
  key = "",
  lastState = "",
  points = [];
try {
  if (!sharedWatch) key = sessionStorage.getItem("ironmule-key") || "";
} catch {}
function notice(value) {
  txt("message", value);
  $("message").hidden = !value;
}
function scrollHint(shelf) {
  const wide = shelf.scrollWidth > shelf.clientWidth + 1;
  shelf.dataset.scroll = String(wide);
  shelf.tabIndex = wide ? 0 : -1;
}
function table(head, rows, empty, tableId = "table", emptyId = "empty") {
  const t = $(tableId);
  t.replaceChildren();
  t.hidden = !rows.length;
  $(emptyId).hidden = !!rows.length;
  txt(emptyId, empty);
  if (!rows.length) return scrollHint(t.parentElement);
  const h = t.createTHead().insertRow();
  head.forEach((v) => {
    const c = el("th", v);
    c.scope = "col";
    h.append(c);
  });
  const b = t.createTBody();
  rows.forEach((vals) => {
    const r = b.insertRow();
    vals.forEach((v) => r.append(el("td", v)));
  });
  scrollHint(t.parentElement);
}
function cards(rows) {
  const box = $("cards");
  box.replaceChildren();
  for (const [label, v, info] of rows) {
    const c = el("div", null, "card");
    c.append(el("span", label), el("strong", v), el("small", info));
    box.append(c);
  }
}
function details(rows, id = "details") {
  const box = $(id);
  box.replaceChildren();
  rows.forEach(([k, v]) => {
    const d = el("div");
    d.append(el("dt", k), el("dd", v ?? "—"));
    box.append(d);
  });
}
function renderWindow(w) {
  $("windowPanel").hidden = !w;
  if (!w) return;
  const rate = n => fmt(n) + " tok/s";
  txt("windowCount", fmt(w.requests, 0) + (w.requests === 1 ? " request" : " requests"));
  details([
    ["During active requests", rate(w.active_tokens_per_second)],
    ["Including idle gaps", rate(w.elapsed_tokens_per_second)],
    ["Output tokens", fmt(w.completion_tokens, 0)],
    ["Median time to first token", ms(w.ttft_median_ms)],
    ["p95 time to first token", ms(w.ttft_p95_ms)],
    ["Peak requests in progress", fmt(w.peak_outstanding, 0)]
  ], "windowDetails");
  txt("windowNote", "Successful requests only. Active time includes queueing and counts overlaps once." +
    (w.requests < 20 ? " With fewer than 20 requests, p95 is the slowest first token." : ""));
  const m = w.mean_ms, phases = [["Queue", m.queue], ["Dispatch to first token", m.dispatch_to_first],
    ["First token to finish", m.first_to_end]];
  const total = phases.reduce((sum, [, value]) => sum + value, 0);
  txt("meanTime", ms(total));
  const bar = $("phaseBar");
  bar.replaceChildren();
  for (const [, value] of phases) {
    const segment = el("i");
    segment.style.width = (100 * value / total) + "%";
    bar.append(segment);
  }
  details(phases.map(([name, value]) => [name, ms(value)]), "phaseLegend");
}
function renderLearner(l) {
  $("learnerPanel").hidden = !l;
  if (!l) return;
  const modes = {active: "Learning", paused: "Paused", unavailable: "Unavailable", evaluating: "Frozen evaluation"};
  const policies = {reference: "Reference", learned: "Learned", canary: "Limited rollout", frozen: "Frozen"};
  txt("learnerMode", modes[l.mode]);
  if (l.mode === "unavailable") {
    const blockers = {
      capacity: ["Only one slot", "Use a worker with two or more slots"],
      joining: ["Joining is enabled", "Disable joining to learn group sizes"],
      worker_identity: ["Worker identity missing", "Restart with a verified worker"],
      library_missing: ["Learning library missing", "On Linux run ironmule native build --help"],
      library_invalid: ["Library check failed", "Run ironmule native check"],
      superseded: ["Another worker saved newer state", "Restart this server to resume"],
      review_state: ["Review history unavailable", "Check state directory access"]
    };
    const [reason, next] = blockers[l.blocker] || ["Learner could not start", "Check the server log"];
    details([["Serving policy", "Reference"], ["Reason", reason], ["Next step", next]], "learnerDetails");
    return;
  }
  const candidate = l.candidate === "qualifying" && present(l.triplets) && present(l.triplets_needed)
    ? fmt(l.triplets, 0) + " of " + fmt(l.triplets_needed, 0) + " checks" : l.candidate;
  const rows = [
    ["Serving policy", policies[l.strategy]], ["Real transitions", fmt(l.transitions, 0)],
    ["Latest candidate", candidate], ["Last Dream status", l.dream],
    ["Dream steps in budget window", fmt(l.dream_steps_hour, 0)],
    ["Promotions / withdrawals", fmt(l.promotions, 0) + " / " + fmt(l.withdrawals, 0)]
  ];
  const source = {new: "New", restored: "Restored", reset: "Checkpoint set aside"};
  if (l.waiting_for_observation) rows.push(["Next Dream attempt", "After new measured traffic"]);
  if (source[l.started_from]) rows.push(["Memory at startup", source[l.started_from]]);
  if (l.review_error) rows.push(["Qualification paused", "Review history unavailable"]);
  if (l.save_error) rows.push(["Checkpoint", "Could not save"]);
  if (l.journal_error) rows.push(["Experience journal", "Could not write"]);
  details(rows, "learnerDetails");
}
function renderPlacement(p) {
  $("placementPanel").hidden = !p;
  if (!p) return;
  const phases = {
    waiting_for_idle: "Waiting for idle time", waiting_for_spare_capacity: "Waiting for spare capacity",
    waiting_for_refresh: "Waiting to refresh", recalibrating: "Recalibrating", measuring: "Measuring routes",
    training: "Training the controller", qualified: "Learned routing active", reference: "Shortest queue retained",
    reference_after_failed_measurements: "Measurement failed", withdrawn_after_latency_drift: "Latency changed",
    withdrawn_after_worker_failure: "Worker unavailable", paused: "Learning paused"
  };
  const methods = {shortest_queue: "Shortest queue", latency_model: "Latency model",
    reward_policy: "Reward policy", preferred_worker_full: "Preferred worker full"};
  txt("placementPhase", p.probing ? "Running idle probes" : phases[p.phase]);
  const rows = [
    ["Current policy", methods[p.method]],
    ["Measured cases", present(p.target_trials) ? fmt(p.paired_trials, 0) + " / " + fmt(p.target_trials, 0) : null],
    ["Estimated idle time remaining", present(p.remaining_idle_seconds) ? fmt(p.remaining_idle_seconds, 0) + " s" : null],
    ["Interrupted probes", fmt(p.interruptions, 0)], ["Last request", p.last_worker], ["Routing decision", methods[p.last_reason]]
  ];
  details(rows, "placementDetails");
}
function renderAdmission(a, workers) {
  $("admissionPanel").hidden = !a;
  if (!a) return;
  const names = {waiting: "Waiting for local observations", testing: "Testing a budget", deferred: "Trial deferred",
    withdrawn: "Budget withdrawn after a slowdown", qualified: "Budget qualified", retained_incumbent: "Previous budget retained"};
  const reasons = {unchanged_execution: "Execution did not change", quality: "Quality check failed",
    throughput_margin: "Throughput margin missed", first_token_regression: "First-token latency increased",
    incomplete_holdout: "Holdout incomplete", invalid_measurement: "Invalid measurement"};
  const last = a.last || {}, target = last.selection || {}, rows = [];
  txt("admissionTitle", workers > 1 ? "Prompt admission tuning · first worker" : "Prompt admission tuning");
  txt("admissionState", a.enabled ? (names[a.status] || "Status unavailable") : "Off");
  if (present(a.observations)) rows.push(["Eligible local request batches", fmt(a.observations, 0)]);
  if (present(a.rules)) rows.push(["Qualified rules", fmt(a.rules, 0)]);
  const shape = [present(target.concurrency) ? fmt(target.concurrency, 0) + " parallel requests" : null,
    present(target.max_tokens) ? fmt(target.max_tokens, 0) + " output-token limit" : null,
    present(target.samples) ? fmt(target.samples, 0) + " observed batches" : null].filter(Boolean);
  if (shape.length) rows.push(["Trial workload", shape.join(" · ")]);
  if (present(a.budget_hits)) rows.push(["Budget applications", fmt(a.budget_hits, 0)]);
  if (last.proposal) {
    const method = last.proposal.method === "linucb" ? "LinUCB" : "Initial budget search";
    rows.push(["Trial selection", method + " · " + fmt(last.proposal.observations, 0) + " prior trials"]);
  }
  const budgetName = n => n === 0 ? "Engine default" : fmt(n, 0) + " tokens";
  if (present(last.incumbent_budget)) rows.push(["Incumbent admission budget", budgetName(last.incumbent_budget)]);
  if (present(last.candidate_budget)) rows.push(["Candidate admission budget", budgetName(last.candidate_budget)]);
  if (last.status && names[last.status]) rows.push(["Last trial", names[last.status]]);
  if (last.reason) rows.push(["Trial deferred", reasons[last.reason] || last.reason]);
  const findings = (last.reasons || []).map(code => reasons[code]).filter(Boolean);
  if (findings.length) rows.push(["Holdout checks", findings.join(" · ")]);
  if (a.remaining_cooldown_s > 0) rows.push(["Next eligible in", fmt(a.remaining_cooldown_s, 0) + " s"]);
  details(rows, "admissionDetails");
}

function chart(values) {
  points = values.filter(present);
  const c = $("plot"),
    w = c.clientWidth,
    h = c.clientHeight,
    d = window.devicePixelRatio || 1;
  if (w < 1 || h < 1) return;
  c.width = w * d;
  c.height = h * d;
  const g = c.getContext("2d");
  g.scale(d, d);
  const base = h - 19;
  g.strokeStyle = "#416357";
  g.lineWidth = 1;
  [0.12, 0.45, 0.78].forEach((k) => {
    g.beginPath();
    g.moveTo(0, base * k);
    g.lineTo(w, base * k);
    g.stroke();
  });
  txt(
    "plotLabel",
    points.length > 1
      ? points.length + " observed samples"
      : points.length
        ? "1 observed sample"
        : "Awaiting samples"
  );
  if (!points.length) return;
  const max = Math.max(...points, 1),
    plot = points.map((n, i) => [
      points.length === 1 ? w / 2 : 3 + (i * (w - 6)) / (points.length - 1),
      base - ((base - 5) * n) / max
    ]);
  g.beginPath();
  plot.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y)));
  g.lineWidth = 2.3;
  g.strokeStyle = "#9ff2ad";
  g.stroke();
  const [x, y] = plot.at(-1);
  g.beginPath();
  g.arc(x, y, 3.5, 0, 2 * Math.PI);
  g.fillStyle = "#c6ffd2";
  g.fill();
}
const stateNames = {
  incomplete: "Incomplete",
  measured: "Measured",
  partial: "Partially measured",
  preparing: "Preparing",
  idle: "Idle",
  running: "Running",
  detached: "No server",
  not_ready: "Not ready",
  complete: "Finished",
  error: "Error",
  timeout: "Timed out",
  unavailable: "Unavailable"
};
function status(state, stale = false) {
  const name = !connected
    ? "Disconnected"
    : paused
      ? "Updates paused"
      : stale
        ? "Awaiting update"
        : stateNames[state] || "Unknown";
  txt("stateText", name);
  $("state").dataset.tone =
    !connected || stale
      ? "warn"
      : {
          running: "good",
          complete: "good",
          incomplete: "warn",
          measured: "good",
          partial: "warn",
          error: "bad",
          timeout: "bad",
          unavailable: "warn",
          not_ready: "warn"
        }[state] || "";
  if (name !== lastState) {
    txt("announce", name);
    lastState = name;
  }
}
function draw() {
  if (!data) return;
  const r = data.runtime,
    b = data.benchmark;
  if (b.status === "running" || b.status === "preparing") sawBenchmark = true;
  const isBench = sharedWatch ||
    (chosen || (sawBenchmark || r.status === "detached" ? "benchmark" : "runtime")) === "benchmark";
  $("runtimeTab").hidden = sharedWatch;
  $("runtimeTab").setAttribute("aria-current", isBench ? "false" : "page");
  $("benchTab").setAttribute("aria-current", isBench ? "page" : "false");
  $("chat").hidden = r.status === "detached";
  $("provider").hidden = true;
  const deployment = isBench && b.kind === "deployment";
  $("paired").hidden = !deployment;
  const tpot = isBench && !!b.tpot_definition;
  $("timingNote").hidden = !tpot || !b.runs?.length;
  $("loadPanel").hidden = !tpot || !b.paired_loads?.length;
  renderPlacement(isBench ? null : r.placement);
  renderAdmission(isBench ? null : r.admission_learning, r.workers);
  renderWindow(isBench ? null : r.window);
  renderLearner(isBench ? null : r.learning);
  $("widthNotice").hidden = true;
  if (!isBench) {
    const width = r.width_agent;
    const notice = width?.context === "unavailable"
      ? "The worker lost its context. Check worker recovery before sending more requests."
      : width?.context === "restoring"
        ? "The width change failed. Restoring the previous context."
        : width?.save_error
          ? "The width agent could not save its checkpoint. Check free space and state directory permissions."
          : null;
    if (notice) {
      txt("widthNotice", notice);
      $("widthNotice").hidden = false;
    }
    status(width?.context === "unavailable" ? "not_ready" : r.status);
    txt("title", "Inference");
    txt(
      "context",
      [r.model, r.engine, r.device].filter(Boolean).join("  /  ") ||
        (r.status === "detached" ? "No inference server is attached" : "No loaded model reported")
    );
    const rows = r.samples || [],
      last = rows.at(-1) || {};
    txt("rateLabel", "Last completion throughput");
    txt("rate", fmt(last.tokens_per_second));
    txt("scope", "Completion tokens per second, including queue and prompt time.");
    chart(rows.map((v) => v.tokens_per_second));
    cards([
      ["Time to first token", fmt(last.ttft_ms), "ms · last request"],
      ["Completed", fmt(r.completed, 0), "requests this session"],
      ["In flight", fmt(r.active, 0), fmt(r.queued, 0) + " queued"]
    ]);
    txt("tableTitle", "Request history");
    txt("rowCount", rows.length + " recent");
    table(
      ["Completed at", "Input tokens", "Output tokens", "Throughput", "First token", "Queue", "Dispatch to first", "First to finish"],
      rows
        .slice()
        .reverse()
        .map((s) => [
          at(s.at),
          fmt(s.prompt_tokens, 0),
          fmt(s.completion_tokens, 0),
          fmt(s.tokens_per_second) + " tok/s",
          fmt(s.ttft_ms) + " ms",
          ...[s.queue_ms, s.dispatch_to_first_ms, s.first_to_end_ms].map((v) => present(v) ? fmt(v) + " ms" : "—")
        ]),
      r.status === "detached"
        ? "Open the inference server’s /live page to watch serving requests."
        : "Completed requests will appear here with their measured timings."
    );
    txt("detailTitle", r.workers > 1 ? "Controller · first worker" : "Controller");
    txt(
      "detailBadge",
      r.gate === true ? "Quality gate passed" : r.gate === false ? "Quality gate failed" : ""
    );
    const decision = (r.decisions || []).at(-1);
    const phases = { serving: "Serving", switching: "Switching width", trial: "Trial running",
      restoring: "Restoring context", recovering: "Collecting fresh traffic", unavailable: "Context lost" };
    const memory = { restored: "Restored", traffic_only: "Traffic only", disabled: "Off",
      new: "Fresh start", rejected: "Rejected checkpoint" };
    const action = decision?.action === "rebuild_failed" ? "Rebuild failed" : decision?.action;
    details([
      ...(r.config ? [["Reported configuration", r.config]] : []),
      ...(r.width_selection ? [["Width at startup", r.width_selection]] : []),
      ...(width ? [
        ["Width agent", phases[width.context] || "Last response"],
        ["Memory at start", memory[width.persistence]],
        ["Observed requests", present(width.requests) ? fmt(width.requests, 0) : null],
        ...(width.save_error ? [["Checkpoint", "Save failed"]] : [])
      ] : []),
      ...(decision ? [["Latest width decision", [action, decision.to].filter(Boolean).join(" → ")],
                       ["Decision time", at(decision.at)]] : []),
      ...(r.engine ? [["Engine", r.engine]] : []),
      ...(r.planner ? [["Planner", r.planner]] : []),
      ["Failed requests", fmt(r.failed, 0)],
      ...(r.schedule_order ? [["Queue order", r.schedule_order.toUpperCase()]] : []),
      ...(present(r.group_capacity) ? [["Worker group limit", fmt(r.group_capacity, 0)]] : []),
      ...(present(r.schedule_width) && r.schedule_width !== r.group_capacity
        ? [["Policy width limit", fmt(r.schedule_width, 0)]] : []),
      ...(present(r.live_windows) ? [["Observed workload windows", fmt(r.live_windows, 0)]] : []),
      ...(present(r.decision_us) ? [["Mean scheduler decision", fmt(r.decision_us) + " µs"]] : [])
    ]);
  } else {
    const rows = b.runs || [],
      last = rows.at(-1) || {},
      stamp = Date.parse(b.updated_at || ""),
      stale =
        ["running", "preparing"].includes(b.status) &&
        (!Number.isFinite(stamp) || Math.abs(data.observed_at * 1000 - stamp) > 120000);
    const provider = b.provider || {};
    const eventStamp = Date.parse(provider.updated_at || "");
    if (provider.name && (provider.phase || provider.event || Number.isFinite(eventStamp))) {
      const phases = [...new Set([provider.phase, provider.event].filter(Boolean))];
      const detail = [provider.name, ...phases];
      if (Number.isFinite(eventStamp)) detail.push("Last provider update " + new Date(eventStamp).toLocaleString());
      txt("provider", detail.join(" · "));
      $("provider").hidden = false;
    }
    const preparing = !rows.length && b.status === "running" && (provider.phase || provider.event)
      && (!b.stage || b.stage === "preflight" || b.stage === "initializing");
    status(preparing ? "preparing" : b.status, stale);
    const prefill = b.kind === "prefill";
    txt("title", prefill ? "Prompt processing" : deployment ? "Deployment comparison" : "Engine comparison");
    txt("context", [b.model, deployment ? "IronMule GGUF Q4_K_M vs vLLM AWQ" : null, b.device].filter(Boolean).join("  /  ") || "No benchmark model reported");
    txt("rateLabel", "Latest measured throughput");
    txt("rate", fmt(last.tokens_per_second));
    txt(
      "scope",
      last.engine
        ? [engineName(last.engine), present(last.concurrency) ? last.concurrency + " concurrent" : null]
            .filter(Boolean)
            .join(" · ")
        : "Waiting for a completed workload."
    );
    chart(rows.map((v) => v.tokens_per_second));
    cards([
      ["Median first token", fmt(last.ttft_median_ms), "ms · latest workload"],
      ["P95 first token", fmt(last.ttft_p95_ms), "ms · latest workload"],
      [
        "Holdout quality",
        last.quality ? last.quality.passed + " / " + last.quality.total : "—",
        "passed / assessed · latest workload"
      ]
    ]);
    txt("tableTitle", "Measured workloads");
    txt("rowCount", fmt(b.run_count, 0) + " completed");
    table(
      [prefill ? "Prompt processing" : "Engine", "Repeat", "Concurrency", "tok/s", "TTFT p50", "TTFT p95",
        ...(tpot ? ["TPOT p50", "TPOT p95", "Coverage"] : []), "Holdout"],
      rows
        .slice()
        .reverse()
        .map((v) => [
          engineName(v.engine),
          present(v.repeat) ? fmt(v.repeat + 1, 0) : "—",
          fmt(v.concurrency, 0),
          fmt(v.tokens_per_second),
          ms(v.ttft_median_ms),
          ms(v.ttft_p95_ms),
          ...(tpot ? [ms(v.tpot_median_ms), ms(v.tpot_p95_ms),
            present(v.tpot_observed_requests) ? v.tpot_observed_requests + " / " + v.requests : "—"] : []),
          v.quality ? v.quality.passed + " / " + v.quality.total : "—"
        ]),
      b.status === "idle"
        ? "No benchmark has reported progress in this state directory."
        : b.status === "unavailable"
          ? "The benchmark progress report could not be read."
          : "Workloads appear as each engine finishes measuring them."
    );
    if (!$("loadPanel").hidden) {
      const gaps = b.paired_loads.some(v => present(v.first_gap_p95_ratio) || present(v.max_gap_p95_ratio));
      $("gapNote").hidden = !gaps;
      table(["Compared with", "Concurrency", "tok/s", "req/s", "TTFT p50", "TTFT p95", "TPOT p50", "TPOT p95",
          ...(gaps ? ["First gap p95", "Longest gap p95"] : [])],
        b.paired_loads.map(v => [
          engineName(v.opponent), fmt(v.concurrency, 0), ratio(v.throughput_ratio), ratio(v.request_rate_ratio),
          ratio(v.ttft_median_ratio), ratio(v.ttft_p95_ratio), ratio(v.tpot_median_ratio), ratio(v.tpot_p95_ratio),
          ...(gaps ? [ratio(v.first_gap_p95_ratio), ratio(v.max_gap_p95_ratio)] : [])
        ]), "", "loadTable", "loadEmpty");
    }
    if (deployment) {
      table(["Repeat", "Concurrency", "tok/s ratio", "req/s ratio", "TTFT p95 ratio", "Holdout · GGUF / AWQ", "Equal output work"],
        (b.pairs || []).map(pair => [
          present(pair.repeat) ? fmt(pair.repeat + 1, 0) : "—", fmt(pair.concurrency, 0),
          ratio(pair.tokens_per_second_ratio), ratio(pair.requests_per_second_ratio), ratio(pair.ttft_p95_ratio),
          pair.gguf_correct + "/" + pair.quality_total + " · " + pair.awq_correct + "/" + pair.quality_total,
          pair.equal_work === true ? "Yes" : pair.equal_work === false ? "No" : "—"
        ]), "Paired ratios appear after both deployments complete matching requests and quality checks.", "pairedTable", "pairedEmpty");
    }
    txt("detailTitle", "Run status");
    txt(
      "detailBadge",
      b.updated_at && Number.isFinite(stamp) ? "Updated " + new Date(stamp).toLocaleString() : ""
    );
    details([
      ["Stage", b.stage || provider.phase || provider.event],
      ["Current engine", engineName(b.engine)],
      ["Concurrency", fmt(b.concurrency, 0)],
      ...(deployment ? [["Comparison", "Different weight formats"]] : [["Qualification", (b.verdict || "").replaceAll("_", " ") || null]]),
      ["Error", (b.error_code || "").replaceAll("_", " ") || null],
      ["Repeat", present(b.repeat) ? fmt(b.repeat + 1, 0) : "—"],
      ...(b.failed_engine ? [["Last failing engine", [engineName(b.failed_engine), b.failed_stage].filter(Boolean).join(" · ")]] : []),
      ...(b.learning ? [["Local learning", b.learning.replaceAll("_", " ")]] : []),
      ...(deployment ? (b.failed_stage ? [["Failed stage", b.failed_stage.replaceAll("_", " ")]] : [])
        : [["Verdict details", (b.reasons || []).map((reason) => reason.replaceAll("_", " ")).join(" · ") || null]])
    ]);
  }
}
async function poll() {
  clearTimeout(timer);
  if (paused || busy || locked) return;
  busy = true;
  const abort = new AbortController(),
    watch = setTimeout(() => abort.abort(), 5000);
  try {
    const response = await fetch(sharedWatch ? "data" : "/v1/ironmule/live", {
      credentials: sharedWatch ? "omit" : "same-origin",
      cache: "no-store",
      signal: abort.signal,
      headers: !sharedWatch && key ? { Authorization: "Bearer " + key } : {}
    });
    if (!sharedWatch && response.status === 401) {
      locked = true;
      connected = false;
      status("unavailable");
      $("auth").hidden = false;
      notice("Sign in to view this server’s live measurements.");
      return;
    }
    if (!response.ok) throw Error();
    const d = await response.json();
    if (d.schema !== "ironmule.live.v1") throw Error();
    data = d;
    connected = true;
    notice("");
    $("auth").hidden = true;
    txt("clock", at(d.observed_at));
    draw();
  } catch {
    connected = false;
    notice(
      data
        ? "Connection interrupted. Showing the last received measurements."
        : "Unable to reach the monitor. Reconnecting…"
    );
    txt("stateText", "Disconnected");
    $("state").dataset.tone = "warn";
  } finally {
    clearTimeout(watch);
    busy = false;
    if (!paused && !locked) timer = setTimeout(poll, 2000);
  }
}
$("runtimeTab").onclick = () => {
  location.hash = "inference";
};
$("benchTab").onclick = () => {
  location.hash = "benchmarks";
};
window.addEventListener("hashchange", () => {
  chosen = requestedView();
  draw();
});
$("refresh").onclick = () => {
  paused = !paused;
  $("refresh").setAttribute("aria-pressed", String(!paused));
  txt("refresh", paused ? "Resume updates" : "Pause updates");
  draw();
  if (paused) clearTimeout(timer);
  else poll();
};
$("auth").onsubmit = (e) => {
  e.preventDefault();
  key = $("key").value;
  $("key").value = "";
  locked = false;
  poll();
};
window.addEventListener("resize", () => {
  chart(points);
  document.querySelectorAll(".table-shelf").forEach(scrollHint);
});
poll();
</script></body></html>"""
