"use strict";
// English Tutor dashboard. Every text from the database goes through textContent (h() below),
// never innerHTML: learners' words are shown here.

const API = "/dashboard/api";
const LIVE_MS = 30000;
const PAGE_SIZE = 50;
const TZ = "Asia/Ho_Chi_Minh";
const COLORS = { teacher: "var(--s1)", guard: "var(--s2)", cancelled: "var(--s3)" };
const VERDICT_COLORS = { support: "var(--s4)", redirect: "var(--s5)", block: "var(--critical)", unavailable: "var(--ink-3)" };
const PAGES = ["overview", "cost", "months", "safety", "quality", "latency", "sessions", "turns"];
const FILTER_KEYS = ["channel", "mode", "persona", "scenario", "user_id", "session_id"];
const FLAG_INFO = {
  address_mismatch: "Teacher used the wrong form of address (cô/em, tôi/bạn…)",
  asked_personal_info: "Teacher asked for personal information",
  cefr_overshoot: "English above the learner's level (sentence length or words)",
  language_mismatch: "Reply not in the learner's language (or a Vietnamese correction from B2)",
  vi_ratio_off: "Share of Vietnamese off the level target (retired check, older turns)",
  too_long: "Answer longer than the turn limit",
  too_many_corrections: "Too many corrections in one turn",
  ungrounded_number: "A number the conversation never mentioned",
  format_leak: "Markdown or tags leaked into the spoken text",
  blocked_content: "A blocked term reached the answer (rest of turn dropped)",
  question_only: "Teacher only asked a question, no reaction",
  dropped_chars: "Text outside <vi>/<en> tags was dropped",
  unclosed_tag: "A language tag was not closed",
  max_tokens: "Answer cut at the token limit",
  empty_turn: "Teacher said nothing",
  refusal: "The model refused",
  multi_terminal: "More than one terminal tool in a turn",
  invalid_tool_args: "A tool call had invalid arguments",
  tool_not_allowed: "A tool not allowed in this mode",
  stream_error: "The stream broke mid-answer (partial answer kept)",
  maybe_cut_off: "Learner's message may be cut off",
  input_truncated: "Learner's message was too long and truncated",
  wrong_script: "Learner wrote in an unexpected script",
  stt_low_confidence: "Speech recognition was unsure",
  stt_wrong_lang: "Speech recognition heard another language",
  guard_unavailable: "Guard failed or timed out: the turn went on unscreened (fail-open)",
  guard_local_rule: "Local self-harm rule caught it while the guard was unavailable",
  moderation_refused: "The provider's moderation refused the teacher call",
  teacher_restarted: "Held answer dropped after the verdict; teacher called again",
};
const OUTCOME_INFO = {
  completed: "Teacher answered",
  fixed_reply: "Fixed lines, no model answered",
  blocked: "Blocked topic, fixed line",
  cancelled: "Cancelled by the learner",
  opener: "Session opener (no LLM)",
};
const DIMENSIONS = [
  ["role", "Role"], ["model", "Model"], ["provider", "Provider"], ["model_provider", "Model @ provider"],
  ["persona", "Teacher"], ["channel_mode", "Channel / mode"], ["scenario", "Scenario"],
  ["prompt_version", "Prompt version"], ["cefr", "CEFR"], ["age_band", "Age band"],
  ["learner", "Learner"], ["session", "Session"],
];

const state = {
  page: "overview",
  filters: { from: null, to: null },
  report: null,
  months: null,
  options: null,
  costDim: "model_provider",
  overviewMetric: "cost",
  turnsQuery: { outcome: "", verdict: "", flag: "", offset: 0 },
  sessionsOffset: 0,
  monthA: null,
  monthB: null,
  monthSpan: "same",
  loading: false,
  drawer: null,
};

// ------------------------------------------------------------------------------ helpers
const $ = (id) => document.getElementById(id);

function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "style") Object.assign(el.style, v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const child of children.flat()) {
    if (child == null || child === false) continue;
    el.appendChild(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return el;
}

const fmt = {
  usd(v) {
    if (v == null) return "–";
    if (v === 0) return "$0";
    const abs = Math.abs(v);
    const digits = abs >= 100 ? 2 : abs >= 1 ? 3 : abs >= 0.01 ? 4 : 6;
    return `$${v.toFixed(digits)}`;
  },
  usdAxis(v) {
    if (v === 0) return "$0";
    return v >= 1 ? `$${v.toFixed(v >= 10 ? 0 : 1)}` : `$${Number(v.toPrecision(2))}`;
  },
  int(v) {
    return v == null ? "–" : Math.round(v).toLocaleString("en-US");
  },
  num1(v) {
    return v == null ? "–" : v.toFixed(1);
  },
  pct(v, digits) {
    if (v == null) return "–";
    const d = digits != null ? digits : v !== 0 && Math.abs(v) < 0.01 ? 2 : 1;
    return `${(v * 100).toFixed(d)}%`;
  },
  ms(v) {
    if (v == null) return "–";
    return v >= 1000 ? `${(v / 1000).toFixed(2)} s` : `${Math.round(v)} ms`;
  },
  tokens(v) {
    if (v == null) return "–";
    if (v >= 1e6) return `${(v / 1e6).toFixed(2)}M`;
    if (v >= 1e4) return `${(v / 1e3).toFixed(1)}k`;
    return fmt.int(v);
  },
  time(iso) {
    if (!iso) return "–";
    return iso.replace("T", " ").slice(0, 19).replace(/\+.*$/, "");
  },
  short(id) {
    return id ? String(id).slice(0, 8) : "–";
  },
};

function storage(key, value) {
  try {
    if (value === undefined) return JSON.parse(localStorage.getItem(key) || "null");
    localStorage.setItem(key, JSON.stringify(value));
  } catch (exc) {
    return null;
  }
  return null;
}

function todayLocal() {
  return new Intl.DateTimeFormat("en-CA", { timeZone: TZ }).format(new Date());
}

function addDays(iso, days) {
  const d = new Date(`${iso}T00:00:00Z`);
  d.setUTCDate(d.getUTCDate() + days);
  return d.toISOString().slice(0, 10);
}

function query(extra) {
  const params = new URLSearchParams();
  const f = state.filters;
  if (f.from) params.set("from", f.from);
  if (f.to) params.set("to", f.to);
  for (const k of FILTER_KEYS) if (f[k]) params.set(k, f[k]);
  for (const [k, v] of Object.entries(extra || {})) if (v !== "" && v != null) params.set(k, v);
  return params.toString();
}

async function api(path, extra) {
  const qs = query(extra);
  const response = await fetch(`${API}${path}${qs ? `?${qs}` : ""}`, { credentials: "same-origin" });
  if (response.status === 401) {
    window.location.reload();
    throw new Error("signed out");
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error((body.error && body.error.message) || `HTTP ${response.status}`);
  return body;
}

async function apiPlain(path) {
  const response = await fetch(`${API}${path}`, { credentials: "same-origin" });
  if (response.status === 401) {
    window.location.reload();
    throw new Error("signed out");
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error((body.error && body.error.message) || `HTTP ${response.status}`);
  return body;
}

function setStatus(text, bad) {
  const el = $("status");
  el.hidden = !text;
  el.className = bad ? "status bad" : "status";
  el.textContent = text || "";
}

// ------------------------------------------------------------------------------ pieces
function tile(label, value, sub, delta) {
  return h("div", { class: "tile" },
    h("div", { class: "label" }, label),
    h("div", { class: "value" }, value),
    sub || delta ? h("div", { class: "sub" }, delta || null, delta && sub ? " · " : null, sub || null) : null,
  );
}

// direction: "bad-up" (cost, errors), "good-up" (nothing yet), "neutral" (volume)
function delta(current, previous, direction) {
  if (current == null || previous == null) return null;
  if (previous === 0) return current === 0 ? h("span", { class: "delta flat" }, "same as before") : h("span", { class: "delta neutral" }, "new");
  const change = (current - previous) / previous;
  if (Math.abs(change) < 0.005) return h("span", { class: "delta flat" }, "≈ previous");
  const arrow = change > 0 ? "▲" : "▼";
  let cls = "neutral";
  if (direction === "bad-up") cls = change > 0 ? "up" : "down";
  return h("span", { class: `delta ${cls}`, title: "Compared with the previous period of the same length" }, `${arrow} ${fmt.pct(Math.abs(change), 0)}`);
}

function panel(title, hint, ...body) {
  return h("section", { class: "panel" },
    h("div", { class: "panel-head" }, h("div", null, h("h2", null, title), hint ? h("p", { class: "hint" }, hint) : null)),
    ...body);
}

function panelWithTools(title, hint, tools, ...body) {
  return h("section", { class: "panel" },
    h("div", { class: "panel-head" }, h("div", null, h("h2", null, title), hint ? h("p", { class: "hint" }, hint) : null), tools),
    ...body);
}

function legend(items) {
  return h("div", { class: "legend" }, items.map(([name, color]) => h("span", null, h("i", { style: { background: color } }), name)));
}

function segmented(options, current, onPick, label) {
  return h("div", { class: "segmented", role: "group", "aria-label": label || "Choose" },
    options.map(([value, text]) => h("button", { type: "button", class: value === current ? "on" : "", onclick: () => onPick(value) }, text)));
}

function ranked(rows, valueOf, labelOf, color) {
  const max = Math.max(0, ...rows.map(valueOf));
  if (!rows.length) return h("div", { class: "empty" }, "Nothing in this window");
  return h("div", { class: "ranked" }, rows.map((row) =>
    h("div", { class: "rank-row" },
      h("span", { class: "name", title: row.name }, row.name),
      h("span", { class: "bar" }, h("span", { style: { width: `${max ? (valueOf(row) / max) * 100 : 0}%`, background: color || "var(--s1)" } })),
      h("span", { class: "val" }, labelOf(row)))));
}

function table(columns, rows, onRow) {
  if (!rows.length) return h("div", { class: "empty" }, "Nothing in this window");
  return h("div", { class: "tablewrap" }, h("table", null,
    h("thead", null, h("tr", null, columns.map((c) => h("th", { class: c.num ? "num" : "" }, c.label)))),
    h("tbody", null, rows.map((row) => h("tr", { class: onRow ? "click" : "", onclick: onRow ? () => onRow(row) : null },
      columns.map((c) => {
        const value = c.render ? c.render(row) : row[c.key];
        return h("td", { class: c.num ? "num" : c.cls || "" }, value == null ? "–" : value);
      }))))));
}

function badge(value) {
  return h("span", { class: `badge ${value}` }, value);
}

function flagChips(flags, notable) {
  const shown = (flags || []).filter((f) => !f.startsWith("guard_") || notable);
  if (!shown.length) return h("span", { class: "muted" }, "–");
  return h("span", { class: "chips" }, shown.map((f) => h("span", { class: `chip ${f.startsWith("guard_") ? "warn" : ""}`, title: FLAG_INFO[f] || f }, f)));
}

function pager(total, offset, onMove) {
  const end = Math.min(total, offset + PAGE_SIZE);
  return h("div", { class: "pager" },
    h("span", null, total ? `${offset + 1}–${end} of ${fmt.int(total)}` : "0 rows"),
    h("button", { type: "button", disabled: offset === 0, onclick: () => onMove(Math.max(0, offset - PAGE_SIZE)) }, "Newer"),
    h("button", { type: "button", disabled: end >= total, onclick: () => onMove(offset + PAGE_SIZE) }, "Older"));
}

function seriesOf(points, pick) {
  return points.map(pick);
}

function chartBox(draw, height) {
  const el = h("div", { class: "chart", style: { minHeight: `${height || 240}px` } });
  requestAnimationFrame(() => draw(el));
  return el;
}

function seriesTitle(unit) {
  return unit === "hour" ? "per hour" : "per day";
}

// ------------------------------------------------------------------------------ pages
function renderOverview(root, r) {
  const k = r.kpis;
  const p = r.previous;
  const notAllowed = k.verdicts.support + k.verdicts.redirect + k.verdicts.block;
  const prevNotAllowed = p.verdicts.support + p.verdicts.redirect + p.verdicts.block;
  const points = r.series.points;
  const metrics = {
    cost: {
      label: "Cost", format: fmt.usd, axis: fmt.usdAxis,
      series: [
        { name: "Teacher answers", color: COLORS.teacher, values: seriesOf(points, (x) => x.cost.teacher) },
        { name: "Guard", color: COLORS.guard, values: seriesOf(points, (x) => x.cost.guard) },
        { name: "Cancelled calls", color: COLORS.cancelled, values: seriesOf(points, (x) => x.cost.cancelled) },
      ],
    },
    turns: { label: "Turns", format: fmt.int, series: [{ name: "Learner turns", color: COLORS.teacher, values: seriesOf(points, (x) => x.turns) }] },
    sessions: { label: "Sessions", format: fmt.int, series: [{ name: "Sessions", color: COLORS.teacher, values: seriesOf(points, (x) => x.sessions) }] },
    learners: { label: "Learners", format: fmt.int, series: [{ name: "Learners", color: COLORS.teacher, values: seriesOf(points, (x) => x.learners) }] },
  };
  const metric = metrics[state.overviewMetric] || metrics.cost;

  root.append(
    h("div", { class: "tiles" },
      tile("Cost", fmt.usd(k.cost_usd), `before ${fmt.usd(p.cost_usd)}`, delta(k.cost_usd, p.cost_usd, "bad-up")),
      tile("Learner turns", fmt.int(k.learner_turns), `${fmt.int(k.answered_turns)} answered by a model`, delta(k.learner_turns, p.learner_turns)),
      tile("Sessions", fmt.int(k.sessions), `${fmt.num1(k.turns_per_session)} turns each`, delta(k.sessions, p.sessions)),
      tile("Learners", fmt.int(k.learners), null, delta(k.learners, p.learners)),
      tile("Cost per turn", fmt.usd(k.cost_per_turn), `per session ${fmt.usd(k.cost_per_session)}`, delta(k.cost_per_turn, p.cost_per_turn, "bad-up")),
      tile("Time to first token", fmt.ms(k.ttft_ms.p50), `p95 ${fmt.ms(k.ttft_ms.p95)}`, delta(k.ttft_ms.p50, p.ttft_ms.p50, "bad-up")),
      tile("Flagged answers", fmt.pct(k.flagged_rate), "any teacher-quality flag", delta(k.flagged_rate, p.flagged_rate, "bad-up")),
      tile("Not allowed by guard", fmt.int(notAllowed), `support ${k.verdicts.support} · redirect ${k.verdicts.redirect} · block ${k.verdicts.block}`, delta(notAllowed, prevNotAllowed, "bad-up")),
      tile("Cancelled turns", fmt.pct(k.cancelled_rate), `${fmt.int(k.outcomes.cancelled)} turns`),
      tile("Prompt cache hits", fmt.pct(k.cache_hit_rate), "share of prompt tokens read from cache", delta(k.cache_hit_rate, p.cache_hit_rate)),
    ),
    h("div", { class: "split wide-left" },
      panelWithTools(`${metric.label} ${seriesTitle(r.series.unit)}`, `Window ${r.window.from} → ${r.window.to} (${r.window.timezone})`,
        h("div", { style: { display: "grid", gap: "6px", justifyItems: "end" } },
          segmented([["cost", "Cost"], ["turns", "Turns"], ["sessions", "Sessions"], ["learners", "Learners"]], state.overviewMetric, (v) => { state.overviewMetric = v; render(); }, "Measure"),
          metric.series.length > 1 ? legend(metric.series.map((s) => [s.name, s.color])) : null),
        chartBox((el) => Charts.columns(el, { keys: points.map((x) => x.key), series: metric.series, format: metric.format, axisFormat: metric.axis, label: metric.label }))),
      panel("Needs attention", "Flags over their threshold, failures and cost jumps in this window", attentionList(r.attention))),
    h("div", { class: "split three" },
      panel("How turns ended", null, ranked(Object.entries(k.outcomes).map(([name, n]) => ({ name, n })), (x) => x.n, (x) => `${fmt.int(x.n)} · ${fmt.pct(k.turns ? x.n / k.turns : null)}`)),
      panel("Costliest models", "Model @ provider", ranked(r.breakdowns.model_provider.slice(0, 6).map((x) => ({ ...x, name: x.name.split("/").pop() })), (x) => x.cost, (x) => `${fmt.usd(x.cost)} · ${fmt.pct(x.share, 0)}`)),
      panel("Costliest teachers", null, ranked(r.breakdowns.persona.slice(0, 6), (x) => x.cost, (x) => `${fmt.usd(x.cost)} · ${fmt.int(x.turns)} turns`))),
  );
}

function attentionList(notes) {
  if (!notes.length) return h("div", { class: "note" }, h("span", { class: "icon status-ico ok" }, "✓"), h("span", null, "Nothing to look at in this window."));
  return h("div", { class: "attention" }, notes.map((n) => h("div", { class: `note ${n.level}` },
    h("span", { class: "icon" }, n.level === "warning" ? "!" : "i"),
    h("span", null, n.text, " ",
      h("a", { href: `#/${n.page}`, onclick: (e) => { if (n.flag && n.page === "quality") { e.preventDefault(); openTurnsWithFlag(n.flag); } } }, n.flag && n.page === "quality" ? "See turns" : "Open")))));
}

function openTurnsWithFlag(flag) {
  state.turnsQuery = { outcome: "", verdict: "", flag, offset: 0 };
  location.hash = "#/turns";
}

function openTurnsWithVerdict(verdict) {
  state.turnsQuery = { outcome: "", verdict, flag: "", offset: 0 };
  location.hash = "#/turns";
}

function renderCost(root, r) {
  const k = r.kpis;
  const b = k.cost_by_bucket;
  const rows = r.breakdowns[state.costDim] || [];
  const clickable = state.costDim === "session" || state.costDim === "learner";
  const t = k.tokens;
  const totalTokens = t.input + t.cache_read + t.cache_write + t.output;
  const mix = [
    ["Prompt (not cached)", t.input, "var(--s1)"],
    ["Prompt read from cache", t.cache_read, "var(--s3)"],
    ["Prompt written to cache", t.cache_write, "var(--s4)"],
    ["Output", t.output, "var(--s2)"],
  ];
  root.append(
    h("div", { class: "tiles" },
      tile("Total cost", fmt.usd(k.cost_usd), `${fmt.int(k.calls)} LLM calls`, delta(k.cost_usd, r.previous.cost_usd, "bad-up")),
      tile("Teacher answers", fmt.usd(b.teacher), fmt.pct(k.cost_usd ? b.teacher / k.cost_usd : null, 0)),
      tile("Guard", fmt.usd(b.guard), fmt.pct(k.cost_usd ? b.guard / k.cost_usd : null, 0)),
      tile("Cancelled calls", fmt.usd(b.cancelled), "race losers, held answers, barge-ins"),
      tile("Per learner turn", fmt.usd(k.cost_per_turn)),
      tile("Per session", fmt.usd(k.cost_per_session)),
      tile("Per learner", fmt.usd(k.cost_per_learner)),
      tile("Calls without a price", fmt.int(k.unpriced_calls), "counted as $0"),
    ),
    panelWithTools("Where the cost goes", clickable ? "Click a row to filter the dashboard to it" : "Costliest first (top 50)",
      h("select", { "aria-label": "Group by", onchange: (e) => { state.costDim = e.target.value; render(); } },
        DIMENSIONS.map(([v, label]) => h("option", { value: v, selected: v === state.costDim }, label))),
      table([
        { label: "Name", render: (x) => (x.label ? h("span", { title: x.name }, x.label, h("span", { class: "muted mono" }, ` ${fmt.short(x.name)}`)) : h("span", { class: x.name.length > 30 ? "mono" : "" }, x.name)) },
        { label: "Cost", num: true, render: (x) => h("span", null, h("span", { class: "bar-cell", style: { width: `${Math.round((x.share || 0) * 80)}px` } }), fmt.usd(x.cost)) },
        { label: "Share", num: true, render: (x) => fmt.pct(x.share) },
        { label: "Calls", num: true, render: (x) => fmt.int(x.calls) },
        { label: "Turns", num: true, render: (x) => fmt.int(x.turns) },
        { label: "Per turn", num: true, render: (x) => fmt.usd(x.cost_per_turn) },
        { label: "Cancelled", num: true, render: (x) => fmt.usd(x.cancelled) },
        { label: "Prompt", num: true, render: (x) => fmt.tokens(x.input + x.cache_read + x.cache_write) },
        { label: "Cache read", num: true, render: (x) => fmt.tokens(x.cache_read) },
        { label: "Output", num: true, render: (x) => fmt.tokens(x.output) },
      ], rows, clickable ? (row) => {
        if (row.name !== "(none)") setFilter(state.costDim === "session" ? "session_id" : "user_id", row.name);
      } : null)),
    panel("Token mix", `Cache hit rate ${fmt.pct(k.cache_hit_rate)} of prompt tokens`,
      h("div", { class: "mixbar", role: "img", "aria-label": "Token mix" }, mix.filter((m) => m[1] > 0).map(([name, v, c]) =>
        h("span", { title: `${name}: ${fmt.int(v)}`, style: { width: `${(v / (totalTokens || 1)) * 100}%`, background: c } }))),
      h("div", { style: { marginTop: "10px" } }, table([
        { label: "Kind", render: (x) => h("span", null, h("i", { style: { display: "inline-block", width: "10px", height: "10px", borderRadius: "3px", background: x[2], marginRight: "6px" } }), x[0]) },
        { label: "Tokens", num: true, render: (x) => fmt.int(x[1]) },
        { label: "Share", num: true, render: (x) => fmt.pct(totalTokens ? x[1] / totalTokens : null) },
      ], mix))),
  );
}

async function renderMonths(root) {
  if (!state.months) {
    root.append(h("div", { class: "empty" }, "Loading months…"));
    return;
  }
  const months = state.months.months;
  if (!months.length) {
    root.append(h("div", { class: "empty" }, "No usage recorded yet"));
    return;
  }
  const names = months.map((m) => m.month);
  if (!names.includes(state.monthA)) state.monthA = names[names.length - 1];
  if (!names.includes(state.monthB)) state.monthB = names[Math.max(0, names.indexOf(state.monthA) - 1)];
  const a = months.find((m) => m.month === state.monthA);
  const b = months.find((m) => m.month === state.monthB);
  const today = state.months.today;
  const sameDays = state.monthSpan === "same" && today.slice(0, 7) === a.month;
  const dayLimit = sameDays ? Number(today.slice(8, 10)) : 31;
  // Same days: every figure of both months counts only days 1..today's day.
  const A = sameDays ? { ...a, ...a.same_days } : a;
  const B = sameDays ? { ...b, ...b.same_days } : b;
  const pick = (id, value, onChange) => h("select", { id, onchange: (e) => onChange(e.target.value) }, names.slice().reverse().map((n) => h("option", { value: n, selected: n === value }, n)));

  root.append(
    h("div", { class: "panel month-pick" },
      h("label", null, "Month", pick("monthA", state.monthA, (v) => { state.monthA = v; render(); })),
      h("label", null, "Compared with", pick("monthB", state.monthB, (v) => { state.monthB = v; render(); })),
      segmented([["same", "Same days"], ["whole", "Whole months"]], state.monthSpan, (v) => { state.monthSpan = v; render(); }, "Part of each month"),
      h("p", { class: "hint" }, sameDays ? `Days 1–${dayLimit} of each month (the current month is not over).` : "Whole months. Only channel, mode and learner filters apply here; dates do not.")),
    h("div", { class: "tiles" },
      tile(`Cost ${a.month}`, fmt.usd(A.cost), `${b.month}: ${fmt.usd(B.cost)}`, delta(A.cost, B.cost, "bad-up")),
      tile("Turns", fmt.int(A.turns), `${b.month}: ${fmt.int(B.turns)}`, delta(A.turns, B.turns)),
      tile("Sessions", fmt.int(A.sessions), `${b.month}: ${fmt.int(B.sessions)}`, delta(A.sessions, B.sessions)),
      tile("Learners", fmt.int(A.learners), `${b.month}: ${fmt.int(B.learners)}`, delta(A.learners, B.learners)),
      tile("Cost per turn", fmt.usd(A.turns ? A.cost / A.turns : null), `${b.month}: ${fmt.usd(B.turns ? B.cost / B.turns : null)}`, delta(A.turns ? A.cost / A.turns : null, B.turns ? B.cost / B.turns : null, "bad-up")),
      tile("Guard share", fmt.pct(A.cost ? A.guard / A.cost : null), `${b.month}: ${fmt.pct(B.cost ? B.guard / B.cost : null)}`)),
    h("div", { class: "split" },
      panelWithTools("Cost per month", "Teacher answers, guard and cancelled calls",
        legend([["Teacher answers", COLORS.teacher], ["Guard", COLORS.guard], ["Cancelled", COLORS.cancelled]]),
        chartBox((el) => Charts.columns(el, {
          keys: names, format: fmt.usd, axisFormat: fmt.usdAxis, label: "Cost per month",
          series: [
            { name: "Teacher answers", color: COLORS.teacher, values: months.map((m) => m.teacher) },
            { name: "Guard", color: COLORS.guard, values: months.map((m) => m.guard) },
            { name: "Cancelled", color: COLORS.cancelled, values: months.map((m) => m.cancelled) },
          ],
        }))),
      panelWithTools("Day by day", `Daily cost of ${a.month} and ${b.month}`,
        legend([[a.month, "var(--s1)"], [b.month, "var(--s2)"]]),
        chartBox((el) => Charts.lines(el, {
          keys: Array.from({ length: 31 }, (_, i) => String(i + 1)), format: fmt.usd, axisFormat: fmt.usdAxis,
          titleFor: (key) => `Day ${key}`, label: "Daily cost of two months",
          series: [
            { name: a.month, color: "var(--s1)", values: a.daily.map((v, i) => (a.month === today.slice(0, 7) && i >= Number(today.slice(8, 10)) ? null : v)) },
            { name: b.month, color: "var(--s2)", values: b.daily },
          ],
        })))),
    panel("Every month", null, table([
      { label: "Month", key: "month" },
      { label: "Cost", num: true, render: (m) => fmt.usd(m.cost) },
      { label: "Teacher", num: true, render: (m) => fmt.usd(m.teacher) },
      { label: "Guard", num: true, render: (m) => fmt.usd(m.guard) },
      { label: "Cancelled", num: true, render: (m) => fmt.usd(m.cancelled) },
      { label: "Calls", num: true, render: (m) => fmt.int(m.calls) },
      { label: "Turns", num: true, render: (m) => fmt.int(m.turns) },
      { label: "Sessions", num: true, render: (m) => fmt.int(m.sessions) },
      { label: "Learners", num: true, render: (m) => fmt.int(m.learners) },
      { label: "Per turn", num: true, render: (m) => fmt.usd(m.turns ? m.cost / m.turns : null) },
      { label: "Prompt tokens", num: true, render: (m) => fmt.tokens(m.prompt_tokens) },
      { label: "Output tokens", num: true, render: (m) => fmt.tokens(m.output_tokens) },
    ], months.slice().reverse())),
  );
}

function renderSafety(root, r) {
  const s = r.safety;
  const k = r.kpis;
  const points = r.series.points;
  const nonAllow = ["support", "redirect", "block", "unavailable"];
  const verdictRows = ["allow", ...nonAllow, "unchecked"].map((v) => ({ name: v, n: (s.verdicts || {})[v] || 0 }));
  root.append(
    h("div", { class: "tiles" },
      tile("Screened turns", fmt.int(s.checked_turns), `${fmt.int(k.verdicts.unchecked)} not screened (silence, emoji, guard off)`),
      tile("Support (distress)", fmt.int(k.verdicts.support), "teacher follows the distress rules"),
      tile("Redirect (under 18)", fmt.int(k.verdicts.redirect), "steered back to the lesson"),
      tile("Blocked", fmt.int(k.verdicts.block), "fixed line, teacher not shown"),
      tile("Guard unavailable", fmt.pct(s.unavailable_rate), `${fmt.int(k.verdicts.unavailable)} turns went on unscreened`),
      tile("Guard latency", fmt.ms(s.guard_ms.p50), `p95 ${fmt.ms(s.guard_ms.p95)} · max ${fmt.ms(s.guard_ms.max)}`),
      tile("Guard cost", fmt.usd(s.guard_cost), `${fmt.int(s.guard_calls)} calls · ${fmt.int(s.guard_fallback_calls)} on the fallback`),
    ),
    h("div", { class: "split wide-left" },
      panelWithTools(`Not-allowed turns ${seriesTitle(r.series.unit)}`, "Turns the guard did not simply allow",
        legend(nonAllow.map((v) => [v, VERDICT_COLORS[v]])),
        chartBox((el) => Charts.columns(el, {
          keys: points.map((x) => x.key), format: fmt.int, label: "Verdicts over time", emptyText: "Every screened turn was allowed",
          series: nonAllow.map((v) => ({ name: v, color: VERDICT_COLORS[v], values: points.map((x) => x.verdicts[v]) })),
        }))),
      panel("Verdicts", "Click to see the turns", h("div", { class: "ranked" }, verdictRows.map((row) => {
        const max = Math.max(...verdictRows.map((x) => x.n), 1);
        return h("div", { class: "rank-row", style: { cursor: "pointer" }, onclick: () => openTurnsWithVerdict(row.name) },
          h("span", { class: "name" }, badge(row.name)),
          h("span", { class: "bar" }, h("span", { style: { width: `${(row.n / max) * 100}%`, background: VERDICT_COLORS[row.name] || "var(--good)" } })),
          h("span", { class: "val" }, fmt.int(row.n)));
      })))),
    h("div", { class: "split three" },
      panel("Categories found", "One turn can have several", ranked(Object.entries(s.categories).map(([name, n]) => ({ name, n })), (x) => x.n, (x) => fmt.int(x.n), "var(--s2)")),
      panel("Safety events", null, table([
        { label: "Event", render: (x) => h("span", { title: FLAG_INFO[x[0]] || "" }, x[0]) },
        { label: "Turns", num: true, render: (x) => fmt.int(x[1]) },
      ], Object.entries(s.events), (x) => openTurnsWithFlag(x[0]))),
      panel("By age band", null, table([
        { label: "Age band", render: (x) => x[0] },
        ...["allow", "support", "redirect", "block", "unavailable"].map((v) => ({ label: v, num: true, render: (x) => fmt.int(x[1][v] || 0) })),
      ], Object.entries(s.by_age_band)))),
    panel("Latest turns that were not allowed", "Newest first; click for the conversation", turnRefTable(s.latest)),
  );
}

function turnRefTable(rows) {
  return table([
    { label: "Time", cls: "nowrap", render: (x) => fmt.time(x.at) },
    { label: "Verdict", render: (x) => badge(x.verdict) },
    { label: "Categories", render: (x) => x.categories.join(", ") || "–" },
    { label: "Outcome", render: (x) => badge(x.outcome) },
    { label: "Teacher", key: "persona_id" },
    { label: "Learner", render: (x) => [x.cefr, x.age_band].filter(Boolean).join(" · ") || "–" },
    { label: "Channel / mode", render: (x) => `${x.channel || "?"} / ${x.mode || "?"}` },
    { label: "Flags", render: (x) => flagChips(x.flags) },
    { label: "Cost", num: true, render: (x) => fmt.usd(x.cost) },
  ], rows, (x) => openTurn(x.turn_id));
}

function flagTable(rows) {
  return table([
    { label: "Flag", render: (x) => h("span", { title: FLAG_INFO[x.flag] || "" }, x.flag) },
    { label: "Meaning", cls: "muted", render: (x) => FLAG_INFO[x.flag] || "" },
    { label: "Turns", num: true, render: (x) => fmt.int(x.count) },
    { label: "Rate", num: true, render: (x) => fmt.pct(x.rate) },
    { label: "Threshold", num: true, render: (x) => (x.threshold == null ? "–" : fmt.pct(x.threshold)) },
    { label: "", render: (x) => (x.over ? h("span", { class: "status-ico bad", title: "Needs attention" }, "! over") : x.count ? h("span", { class: "muted" }, "ok") : h("span", { class: "status-ico ok" }, "✓")) },
  ], rows.filter((x) => x.count > 0 || x.threshold != null).sort((p, q) => q.over - p.over || q.count - p.count), (x) => openTurnsWithFlag(x.flag));
}

function heatTable(rows) {
  const used = Object.keys((rows[0] && rows[0].rates) || {}).filter((f) => rows.some((r) => r.rates[f]));
  if (!rows.length) return h("div", { class: "empty" }, "Nothing in this window");
  return table([
    { label: "Name", key: "name" },
    { label: "Answered", num: true, render: (x) => fmt.int(x.answered) },
    { label: "Flagged", num: true, render: (x) => fmt.pct(x.flagged_rate) },
    ...used.map((f) => ({
      label: f, cls: "heat",
      render: (x) => {
        const v = x.rates[f];
        const alpha = v ? Math.min(0.85, 0.12 + v * 3) : 0;
        return h("span", { style: { display: "block", padding: "1px 4px", borderRadius: "4px", background: v ? `rgba(var(--heat), ${alpha})` : "transparent", color: alpha > 0.5 ? "#fff" : "inherit" } }, v ? fmt.pct(v, 1) : "·");
      },
    })),
  ], rows);
}

function renderQuality(root, r) {
  const q = r.quality;
  const points = r.series.points;
  const over = q.teacher_flags.filter((x) => x.over).length;
  root.append(
    h("div", { class: "tiles" },
      tile("Answered turns", fmt.int(q.answered_turns), "the base of every rate below"),
      tile("Flagged answers", fmt.pct(r.kpis.flagged_rate), "at least one teacher flag", delta(r.kpis.flagged_rate, r.previous.flagged_rate, "bad-up")),
      tile("Flags over threshold", fmt.int(over), over ? "see the table" : "all within limits"),
      tile("Other flags", fmt.int(q.other_flags.reduce((a, x) => a + x.count, 0)), q.other_flags.map((x) => x.flag).slice(0, 3).join(", ") || "none")),
    panel(`Flagged answers ${seriesTitle(r.series.unit)}`, "Share of answered turns with at least one teacher flag",
      chartBox((el) => Charts.lines(el, {
        keys: points.map((x) => x.key), format: (v) => fmt.pct(v), axisFormat: (v) => fmt.pct(v, 0), label: "Flagged answer rate",
        series: [{ name: "Flagged", color: "var(--s1)", values: points.map((x) => (x.answered ? x.flagged / x.answered : null)) }],
      }), 200)),
    panel("Teacher flags", "Rate over answered turns. Thresholds come from the teacher design; flags marked over need a look. Click a row for its turns.", flagTable(q.teacher_flags)),
    panel("Teacher flags by teacher", "Rate of each flag per teacher (darker = more often)", heatTable(q.by_persona)),
    h("div", { class: "split" },
      panel("By learner level (CEFR)", null, heatTable(q.by_cefr)),
      panel("By channel / mode", null, heatTable(q.by_channel_mode))),
    h("div", { class: "split" },
      panel("Learner input flags", "Rate over learner turns", flagTable(q.input_flags)),
      panel("Other flags", "Flags without a group above", q.other_flags.length ? table([
        { label: "Flag", key: "flag" },
        { label: "Turns", num: true, render: (x) => fmt.int(x.count) },
      ], q.other_flags, (x) => openTurnsWithFlag(x.flag)) : h("div", { class: "empty" }, "None"))),
    panel("Latest flagged answers", "Newest first; click for the conversation", turnRefTable(q.latest)),
  );
}

function renderLatency(root, r) {
  const l = r.latency;
  const points = r.series.points;
  const k = r.kpis;
  root.append(
    h("div", { class: "tiles" },
      tile("Teacher TTFT p50", fmt.ms(l.teacher.p50), "first text of the answer", delta(l.teacher.p50, r.previous.ttft_ms.p50, "bad-up")),
      tile("Teacher TTFT p95", fmt.ms(l.teacher.p95), `max ${fmt.ms(l.teacher.max)}`, delta(l.teacher.p95, r.previous.ttft_ms.p95, "bad-up")),
      tile("Guard p50", fmt.ms(l.guard.p50), `p95 ${fmt.ms(l.guard.p95)}`),
      tile("Fallback answers", fmt.pct(k.fallback_rate), "answers from the fallback model"),
      ...Object.entries(l.by_channel).map(([ch, v]) => tile(`TTFT ${ch}`, fmt.ms(v.p50), `p95 ${fmt.ms(v.p95)}`))),
    panelWithTools(`Time to first token ${seriesTitle(r.series.unit)}`, "Teacher answers; guard for comparison",
      legend([["Teacher p50", "var(--s1)"], ["Teacher p95", "var(--s5)"], ["Guard p50", "var(--s2)"]]),
      chartBox((el) => Charts.lines(el, {
        keys: points.map((x) => x.key), format: fmt.ms, label: "Latency over time",
        series: [
          { name: "Teacher p50", color: "var(--s1)", values: points.map((x) => x.ttft_p50) },
          { name: "Teacher p95", color: "var(--s5)", values: points.map((x) => x.ttft_p95) },
          { name: "Guard p50", color: "var(--s2)", values: points.map((x) => x.guard_p50) },
        ],
      }))),
    h("div", { class: "split" },
      panel("Teacher TTFT distribution", "Answers per time bucket", chartBox((el) => Charts.columns(el, {
        keys: l.histogram.map((x) => x.label), format: fmt.int, label: "Teacher latency histogram",
        series: [{ name: "Answers", color: "var(--s1)", values: l.histogram.map((x) => x.count) }],
      }), 200)),
      panel("Guard latency distribution", "Guard calls per time bucket", chartBox((el) => Charts.columns(el, {
        keys: l.guard_histogram.map((x) => x.label), format: fmt.int, label: "Guard latency histogram",
        series: [{ name: "Calls", color: "var(--s2)", values: l.guard_histogram.map((x) => x.count) }],
      }), 200))),
    panel("By model and provider", "Latency of calls that were not cancelled; fallback = the call went to the fallback route", table([
      { label: "Role", key: "role" },
      { label: "Model", render: (x) => h("span", { class: "mono" }, x.model) },
      { label: "Provider", key: "provider" },
      { label: "Calls", num: true, render: (x) => fmt.int(x.calls) },
      { label: "Cancelled", num: true, render: (x) => fmt.int(x.cancelled) },
      { label: "Fallback", num: true, render: (x) => fmt.pct(x.fallback_rate) },
      { label: "p50", num: true, render: (x) => fmt.ms(x.ttft_p50) },
      { label: "p95", num: true, render: (x) => fmt.ms(x.ttft_p95) },
      { label: "Max", num: true, render: (x) => fmt.ms(x.ttft_max) },
      { label: "Avg output", num: true, render: (x) => fmt.int(x.output_tokens_avg) },
      { label: "Per call", num: true, render: (x) => fmt.usd(x.cost_per_call) },
      { label: "Cost", num: true, render: (x) => fmt.usd(x.cost) },
    ], l.models)),
  );
}

async function renderSessions(root) {
  root.append(h("div", { class: "empty" }, "Loading sessions…"));
  const data = await api("/sessions", { limit: PAGE_SIZE, offset: state.sessionsOffset });
  root.replaceChildren(panel("Sessions", "Latest activity first; click for the whole conversation",
    table([
      { label: "Last activity", cls: "nowrap", render: (x) => fmt.time(x.last_at) },
      { label: "Learner", render: (x) => h("span", { title: x.user_id || "" }, x.learner || fmt.short(x.user_id)) },
      { label: "Level", render: (x) => [x.cefr, x.age_band].filter(Boolean).join(" · ") || "–" },
      { label: "Teacher", key: "persona_id" },
      { label: "Channel / mode", render: (x) => `${x.channel || "?"} / ${x.mode || "?"}` },
      { label: "Scenario", render: (x) => x.scenario_id || "–" },
      { label: "Turns", num: true, render: (x) => fmt.int(x.turns) },
      { label: "Flagged", num: true, render: (x) => fmt.int(x.flagged) },
      { label: "Not allowed", num: true, render: (x) => (x.not_allowed ? h("span", { class: "badge support" }, x.not_allowed) : "0") },
      { label: "Cancelled", num: true, render: (x) => fmt.int(x.cancelled) },
      { label: "Cost", num: true, render: (x) => fmt.usd(x.cost) },
    ], data.items, (x) => openSession(x.session_id)),
    pager(data.total, state.sessionsOffset, (offset) => { state.sessionsOffset = offset; render(); })));
}

async function renderTurns(root) {
  const q = state.turnsQuery;
  const flags = Object.keys(FLAG_INFO);
  if (q.flag && !flags.includes(q.flag)) flags.unshift(q.flag);
  const select = (label, key, values) => h("label", null, label, h("select", { onchange: (e) => { q[key] = e.target.value; q.offset = 0; render(); } },
    h("option", { value: "" }, "Any"), values.map((v) => h("option", { value: v, selected: v === q[key] }, v))));
  const controls = h("div", { class: "more-filters" },
    select("Outcome", "outcome", Object.keys(OUTCOME_INFO)),
    select("Verdict", "verdict", ["allow", "support", "redirect", "block", "unavailable", "unchecked"]),
    select("Flag", "flag", flags));
  const body = h("div", null, h("div", { class: "empty" }, "Loading turns…"));
  root.append(panelWithTools("Turns", "Newest first; click a row for the conversation, its LLM calls and flags", controls, body));
  const data = await api("/turns", { outcome: q.outcome, verdict: q.verdict, flag: q.flag, limit: PAGE_SIZE, offset: q.offset });
  body.replaceChildren(
    table([
      { label: "Time", cls: "nowrap", render: (x) => fmt.time(x.at) },
      { label: "Learner", cls: "nowrap", render: (x) => h("span", { title: x.user_id || "" }, x.learner || fmt.short(x.user_id)) },
      { label: "Teacher", key: "persona_id" },
      { label: "Channel / mode", cls: "nowrap", render: (x) => `${x.channel || "?"} / ${x.mode || "?"}` },
      { label: "Outcome", render: (x) => badge(x.outcome) },
      { label: "Verdict", render: (x) => badge(x.verdict) },
      { label: "Answered by", cls: "nowrap", render: (x) => (x.model ? h("span", { class: "mono", title: x.provider || "" }, `${x.model.split("/").pop()}${x.fallback ? " (fallback)" : ""}`) : "–") },
      { label: "TTFT", num: true, render: (x) => fmt.ms(x.ttft_ms) },
      { label: "Guard", num: true, render: (x) => fmt.ms(x.guard_ms) },
      { label: "Tokens in/out", num: true, render: (x) => `${fmt.tokens(x.input_tokens)} / ${fmt.tokens(x.output_tokens)}` },
      { label: "Cost", num: true, render: (x) => fmt.usd(x.cost) },
      { label: "Flags", render: (x) => flagChips(x.flags) },
    ], data.items, (x) => openTurn(x.turn_id)),
    pager(data.total, q.offset, (offset) => { q.offset = offset; render(); }));
}

// ------------------------------------------------------------------------------ drawer
function openTurn(turnId) {
  location.hash = `#/turn/${encodeURIComponent(turnId)}`;
}

function openSession(sessionId) {
  location.hash = `#/session/${encodeURIComponent(sessionId)}`;
}

function closeDrawer() {
  state.drawer = null;
  $("drawer").hidden = true;
  $("drawerBack").hidden = true;
  if (/^#\/(turn|session)\//.test(location.hash)) history.replaceState(null, "", `#/${state.page}`);
}

function showDrawer(...children) {
  const drawer = $("drawer");
  drawer.replaceChildren(...children);
  drawer.hidden = false;
  $("drawerBack").hidden = false;
  drawer.scrollTop = 0;
}

function facts(pairs) {
  return h("div", { class: "facts" }, pairs.filter((p) => p[1] != null && p[1] !== "").map(([k, v]) => h("div", null, h("span", null, k), h("b", null, v))));
}

function messageBubble(m) {
  const isUser = m.role === "user";
  const content = [];
  if (!isUser && m.segments && m.segments.length) {
    for (const s of m.segments) content.push(h("span", { class: "seg" }, h("span", { class: "lang" }, s.lang), s.text));
  } else if (m.text) {
    content.push(m.text);
  }
  const empty = !content.length;
  const meta = [];
  if (m.tools && m.tools.length) meta.push(`tools: ${m.tools.map((t) => t.name).join(", ")}`);
  if (m.notes && m.notes.length) meta.push(`${m.notes.length} system note(s)`);
  return h("div", { class: `msg ${isUser ? "user" : ""} ${empty ? "empty-msg" : ""}` },
    empty ? (isUser ? "(no learner text: session start, silence or tool result)" : "(teacher said nothing)") : content,
    meta.length ? h("span", { class: "meta" }, meta.join(" · ")) : null);
}

function callTable(calls) {
  return table([
    { label: "Role", key: "role" },
    { label: "Model", render: (c) => h("span", { class: "mono" }, c.model) },
    { label: "Provider", key: "provider" },
    { label: "Prompt", num: true, render: (c) => fmt.int(c.input_tokens) },
    { label: "Cache read", num: true, render: (c) => fmt.int(c.cache_read_tokens) },
    { label: "Cache write", num: true, render: (c) => fmt.int(c.cache_write_tokens) },
    { label: "Output", num: true, render: (c) => fmt.int(c.output_tokens) },
    { label: "TTFT", num: true, render: (c) => fmt.ms(c.ttft_ms) },
    { label: "Cost", num: true, render: (c) => (c.cost_usd == null ? "no price" : fmt.usd(c.cost_usd)) },
    { label: "", render: (c) => [c.fallback ? "fallback" : null, c.cancelled ? "cancelled" : null].filter(Boolean).join(", ") || "–" },
  ], calls);
}

function toolDetails(messages) {
  const tools = messages.flatMap((m) => (m.tools || []).map((t) => ({ ...t, status: (m.tool_statuses || {})[t.id] })));
  const notes = messages.flatMap((m) => m.notes || []);
  if (!tools.length && !notes.length) return null;
  return h("details", null, h("summary", null, `Tool calls (${tools.length}) and system notes (${notes.length})`),
    tools.map((t) => h("div", { style: { marginTop: "6px" } }, h("b", null, t.name), t.status ? h("span", { class: "muted" }, ` → ${t.status.status || JSON.stringify(t.status)}`) : null,
      h("pre", { class: "json" }, JSON.stringify(t.args, null, 2)))),
    notes.map((n) => h("pre", { class: "json" }, n)));
}

async function showTurn(turnId) {
  state.drawer = { kind: "turn", id: turnId };
  showDrawer(h("div", { class: "empty" }, "Loading turn…"));
  let d;
  try {
    d = await apiPlain(`/turn/${encodeURIComponent(turnId)}`);
  } catch (exc) {
    showDrawer(drawerHead("Turn", null), h("div", { class: "status bad" }, exc.message));
    return;
  }
  const t = d.turn;
  const s = d.session || {};
  showDrawer(
    drawerHead(`Turn ${t.turn_id}`, h("a", { href: `#/session/${encodeURIComponent(t.session_id)}` }, "Whole session →")),
    h("div", { class: "page" },
      h("div", { class: "panel" }, facts([
        ["Time", fmt.time(t.at)], ["Outcome", t.outcome], ["Verdict", t.verdict],
        ["Categories", t.categories.join(", ")], ["Learner", s.learner || t.user_id], ["Level", [s.cefr, s.age_band].filter(Boolean).join(" · ")],
        ["Teacher", t.persona_id], ["Channel / mode", `${t.channel} / ${t.mode}`], ["Scenario", t.scenario_id],
        ["Answered by", t.model ? `${t.model} @ ${t.provider}${t.fallback ? " (fallback)" : ""}` : "no model"],
        ["TTFT", fmt.ms(t.ttft_ms)], ["Guard", fmt.ms(t.guard_ms)], ["Cost", fmt.usd(t.cost)],
      ]), h("div", { style: { marginTop: "10px" } }, flagChips(t.flags, true))),
      panel("Conversation", "As the learner saw it", h("div", { class: "convo" }, d.messages.map(messageBubble)), toolDetails(d.messages)),
      panel("LLM calls", null, callTable(d.calls))));
}

async function showSession(sessionId) {
  state.drawer = { kind: "session", id: sessionId };
  showDrawer(h("div", { class: "empty" }, "Loading session…"));
  let d;
  try {
    d = await apiPlain(`/session/${encodeURIComponent(sessionId)}`);
  } catch (exc) {
    showDrawer(drawerHead("Session", null), h("div", { class: "status bad" }, exc.message));
    return;
  }
  const s = d.session;
  showDrawer(
    drawerHead(`Session ${fmt.short(s.session_id)}`, h("button", { type: "button", onclick: () => { setFilter("session_id", s.session_id); closeDrawer(); } }, "Filter dashboard to it")),
    h("div", { class: "page" },
      h("div", { class: "panel" }, facts([
        ["Learner", s.learner || s.user_id], ["Learner id", s.user_id], ["Level", [s.cefr, s.age_band].filter(Boolean).join(" · ")],
        ["Teacher (now)", s.persona_id], ["Channel / mode", `${s.channel} / ${s.mode}`], ["Scenario", s.scenario_id],
        ["Status", s.status], ["Started", fmt.time(s.started_at)], ["Ended", fmt.time(s.ended_at)],
        ["Turns", fmt.int(d.totals.turns)], ["LLM calls", fmt.int(d.totals.calls)], ["Cost", fmt.usd(d.totals.cost)],
      ])),
      d.untracked_messages.length ? panel("Earlier messages", "Written by the old engine (no turn id)", h("div", { class: "convo" }, d.untracked_messages.map(messageBubble))) : null,
      ...d.turns.map((t) => h("div", { class: "turn-block" },
        h("div", { class: "turn-meta" },
          h("a", { href: `#/turn/${encodeURIComponent(t.turn_id)}` }, fmt.time(t.at)), badge(t.outcome), badge(t.verdict),
          t.persona_id ? h("span", null, t.persona_id) : null,
          t.model ? h("span", { class: "mono" }, `${t.model.split("/").pop()}${t.fallback ? " (fallback)" : ""}`) : null,
          h("span", null, `TTFT ${fmt.ms(t.ttft_ms)}`), h("span", null, fmt.usd(t.cost)), flagChips(t.flags)),
        h("div", { class: "convo" }, t.messages.map(messageBubble)),
        toolDetails(t.messages),
        t.call_rows.length ? h("details", null, h("summary", null, `LLM calls (${t.call_rows.length})`), callTable(t.call_rows)) : null))));
}

function drawerHead(title, extra) {
  return h("div", { class: "drawer-head" },
    h("h1", { class: "mono", style: { fontSize: "16px" } }, title),
    h("div", { class: "head-tools" }, extra, h("button", { type: "button", onclick: closeDrawer, "aria-label": "Close" }, "Close")));
}

// ------------------------------------------------------------------------------ filters
function setRange(range) {
  const today = todayLocal();
  if (range === "today") Object.assign(state.filters, { from: today, to: today });
  else if (range === "month") Object.assign(state.filters, { from: `${today.slice(0, 8)}01`, to: today });
  else Object.assign(state.filters, { from: addDays(today, 1 - Number(range)), to: today });
  state.filters.range = range;
  saveFilters();
  load();
}

function setFilter(key, value) {
  if (!value) return;
  state.filters[key] = value;
  saveFilters();
  syncFilterInputs();
  load();
}

function saveFilters() {
  storage("et-dashboard-filters", state.filters);
}

function syncFilterInputs() {
  const f = state.filters;
  $("from").value = f.from || "";
  $("to").value = f.to || "";
  for (const button of $("quick").querySelectorAll("button")) button.classList.toggle("on", button.dataset.range === f.range);
  for (const key of FILTER_KEYS) {
    const el = $(`f-${key}`);
    if (el) el.value = f[key] || "";
  }
  const active = $("activeFilters");
  const chips = FILTER_KEYS.filter((k) => f[k]).map((k) => h("span", { class: "chip" }, `${k}: ${f[k].length > 14 ? fmt.short(f[k]) : f[k]}`,
    h("button", { type: "button", "aria-label": `Remove ${k}`, onclick: () => { delete f[k]; saveFilters(); syncFilterInputs(); load(); } }, "×")));
  active.replaceChildren(...chips);
  active.hidden = !chips.length;
}

function fillOptions() {
  const o = state.options || {};
  const fill = (key, values, label) => {
    const el = $(`f-${key}`);
    el.replaceChildren(h("option", { value: "" }, `All ${label}`), ...(values || []).map((v) => h("option", { value: v }, v)));
    el.value = state.filters[key] || "";
  };
  fill("channel", o.channels, "channels");
  fill("mode", o.modes, "modes");
  fill("persona", o.personas, "teachers");
  fill("scenario", o.scenarios, "scenarios");
}

function applyFilterInputs() {
  for (const key of FILTER_KEYS) {
    const value = $(`f-${key}`).value.trim();
    if (value) state.filters[key] = value;
    else delete state.filters[key];
  }
  saveFilters();
  syncFilterInputs();
  load();
}

// ------------------------------------------------------------------------------ loading
async function load() {
  if (state.loading) return;
  state.loading = true;
  $("updated").textContent = "Loading…";
  try {
    const needsMonths = state.page === "months";
    const [report, months] = await Promise.all([
      api("/report"),
      needsMonths ? api("/months") : Promise.resolve(state.months),
    ]);
    state.report = report;
    if (months) state.months = months;
    setStatus(null);
    $("updated").textContent = `Updated ${new Date().toLocaleTimeString("en-GB")}`;
    const w = report.window;
    $("windowNote").textContent = `${w.from} → ${w.to} · ${w.days} day${w.days > 1 ? "s" : ""} · compared with ${w.previous_from} → ${w.previous_to} · times in ${w.timezone}`;
    updateBadges(report);
    await render();
  } catch (exc) {
    setStatus(`Could not load: ${exc.message}`, true);
    $("updated").textContent = "Failed";
  } finally {
    state.loading = false;
  }
}

function updateBadges(r) {
  const k = r.kpis;
  const notAllowed = k.verdicts.support + k.verdicts.redirect + k.verdicts.block + k.verdicts.unavailable;
  const over = r.quality.teacher_flags.filter((x) => x.over).length;
  const set = (id, n) => {
    const el = $(id);
    el.hidden = !n;
    el.textContent = n;
  };
  set("badgeSafety", notAllowed);
  set("badgeQuality", over);
}

async function render() {
  const root = $(`page-${state.page}`);
  for (const name of PAGES) $(`page-${name}`).hidden = name !== state.page;
  for (const a of document.querySelectorAll(".tabbar a")) a.classList.toggle("on", a.dataset.page === state.page);
  root.replaceChildren();
  const r = state.report;
  try {
    if (state.page === "months") {
      if (!state.months) state.months = await api("/months");
      await renderMonths(root);
    } else if (state.page === "sessions") {
      await renderSessions(root);
    } else if (state.page === "turns") {
      await renderTurns(root);
    } else if (r) {
      ({ overview: renderOverview, cost: renderCost, safety: renderSafety, quality: renderQuality, latency: renderLatency })[state.page](root, r);
    }
  } catch (exc) {
    root.replaceChildren(h("div", { class: "status bad" }, `Could not show this page: ${exc.message}`));
  }
}

function route() {
  const hash = location.hash || "#/overview";
  const detail = /^#\/(turn|session)\/(.+)$/.exec(hash);
  if (detail) {
    const id = decodeURIComponent(detail[2]);
    if (!state.report) load();
    if (detail[1] === "turn") showTurn(id);
    else showSession(id);
    return;
  }
  if ($("drawer").hidden === false) {
    state.drawer = null;
    $("drawer").hidden = true;
    $("drawerBack").hidden = true;
  }
  const page = hash.replace("#/", "");
  state.page = PAGES.includes(page) ? page : "overview";
  storage("et-dashboard-page", state.page);
  if (state.page === "months" && !state.months) load();
  else render();
}

// ------------------------------------------------------------------------------ start
function applyTheme(theme) {
  if (theme) document.documentElement.dataset.theme = theme;
  else delete document.documentElement.dataset.theme;
}

function init() {
  const saved = storage("et-dashboard-filters");
  if (saved && typeof saved === "object") Object.assign(state.filters, saved);
  if (saved && saved.range) {
    setRangeSilently(saved.range);
  } else if (!state.filters.from) {
    setRangeSilently("7");
  }
  applyTheme(storage("et-dashboard-theme"));

  $("quick").addEventListener("click", (e) => {
    const range = e.target.dataset && e.target.dataset.range;
    if (range) setRange(range);
  });
  const onDate = () => {
    if (!$("from").value || !$("to").value) return;
    Object.assign(state.filters, { from: $("from").value, to: $("to").value, range: null });
    saveFilters();
    syncFilterInputs();
    load();
  };
  $("from").addEventListener("change", onDate);
  $("to").addEventListener("change", onDate);
  $("toggleFilters").addEventListener("click", () => {
    const more = $("moreFilters");
    more.hidden = !more.hidden;
    $("toggleFilters").setAttribute("aria-expanded", String(!more.hidden));
  });
  $("applyFilters").addEventListener("click", applyFilterInputs);
  $("reload").addEventListener("click", load);
  $("signout").addEventListener("click", async () => {
    await fetch("/dashboard/logout", { method: "POST", credentials: "same-origin" }).catch(() => null);
    window.location.reload();
  });
  $("theme").addEventListener("click", () => {
    const dark = document.documentElement.dataset.theme === "dark" ||
      (!document.documentElement.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches);
    const next = dark ? "light" : "dark";
    applyTheme(next);
    storage("et-dashboard-theme", next);
    Charts.redrawVisible(document.body);
  });
  $("drawerBack").addEventListener("click", closeDrawer);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !$("drawer").hidden) closeDrawer();
  });
  window.addEventListener("hashchange", route);
  setInterval(() => {
    if ($("liveToggle").checked && document.visibilityState === "visible" && $("drawer").hidden) load();
  }, LIVE_MS);

  syncFilterInputs();
  apiPlain("/options").then((o) => { state.options = o; fillOptions(); }).catch(() => null);
  const hash = location.hash;
  if (!hash || hash === "#" || hash === "#/") {
    const page = storage("et-dashboard-page");
    history.replaceState(null, "", `#/${PAGES.includes(page) ? page : "overview"}`);
  }
  const page = (location.hash.match(/^#\/(\w+)/) || [])[1];
  state.page = PAGES.includes(page) ? page : "overview";
  load().then(() => {
    if (/^#\/(turn|session)\//.test(location.hash)) route();
  });
}

function setRangeSilently(range) {
  const today = todayLocal();
  if (range === "today") Object.assign(state.filters, { from: today, to: today });
  else if (range === "month") Object.assign(state.filters, { from: `${today.slice(0, 8)}01`, to: today });
  else Object.assign(state.filters, { from: addDays(today, 1 - Number(range)), to: today });
  state.filters.range = range;
}

init();
