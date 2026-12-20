"""Styling and small HTML components for the Streamlit app."""
from __future__ import annotations

import html

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
  --bg: #0A0B0F; --side: #0D0F14; --panel: #12141B; --panel-2: #171A22; --line: #1F232D;
  --line-2: #2A2F3B; --text: #E8EAF0; --muted: #8A90A2; --faint: #5D6375;
  --accent: #5B6CFF; --accent-soft: rgba(91,108,255,.14);
  --green: #3DD68C; --red: #FF6369; --amber: #F5B544;
}
html, body, .stApp, .stApp *:not([data-testid="stIconMaterial"]):not(.material-symbols-rounded) { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
.stApp { background: var(--bg); color: var(--text); }
[data-testid="stHeader"] { background: transparent; height: 0; }
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stAppDeployButton"],
[data-testid="stToolbar"] { display: none !important; }
.block-container { padding: 2.2rem 2.4rem 3rem; max-width: 1440px; }
p, li, label, .stMarkdown { color: var(--text); }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] { background: var(--side); border-right: 1px solid var(--line); }
section[data-testid="stSidebar"] .block-container, section[data-testid="stSidebar"] > div { padding-top: 1.2rem; }
.brand { display:flex; align-items:center; gap:10px; padding: 4px 4px 18px; }
.brand-mark { width:34px; height:34px; border-radius: 2px; background: var(--accent);
  display:flex; align-items:center; justify-content:center; }
.brand-name { font-weight:600; font-size:15px; line-height:1.1; color: var(--text); }
.brand-sub { font-size:12px; color: var(--muted); }
.nav-label { font-size:11px; font-weight:600; letter-spacing:.08em; color: var(--faint);
  text-transform: uppercase; margin: 14px 4px 6px; }
section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 2px; width: 100%; }
section[data-testid="stSidebar"] [data-testid="stRadioOption"] {
  padding: 8px 10px; border-radius: 2px; margin: 0; width: 100%; cursor: pointer; }
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child { display: none; }
section[data-testid="stSidebar"] [data-testid="stRadioOption"] p { color: var(--muted); font-size: 14px; font-weight: 500; }
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover { background: var(--panel); }
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {
  background: var(--panel-2); box-shadow: inset 2px 0 0 var(--accent); }
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p { color: var(--text); }
section[data-testid="stSidebar"] [data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 4px; background: transparent; }
section[data-testid="stSidebar"] [data-testid="stExpander"] summary p { font-size: 13px; color: var(--muted); }

/* ---------- page header ---------- */
.page-head h1 { font-size: 26px; font-weight: 600; letter-spacing: -0.02em; margin: 0; padding: 0; color: var(--text); }
.page-head p { color: var(--muted); font-size: 14px; margin: 4px 0 20px; }

/* ---------- cards ---------- */
[class*="st-key-card"] { background: var(--panel); border: 1px solid var(--line); border-radius: 6px;
  padding: 18px 20px 20px; }
.card-title { display:flex; align-items:center; justify-content:space-between; margin-bottom: 4px; }
.card-title span { font-size: 12px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: var(--muted); }
.card-title em { font-style: normal; font-size: 12px; color: var(--faint); }

.kpi { background: var(--panel); border: 1px solid var(--line); border-radius: 6px; padding: 16px 18px; height: 100%; }
.kpi-label { font-size: 12px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: var(--muted); }
.kpi-value { font-size: 30px; font-weight: 600; letter-spacing: -0.02em; margin-top: 8px; color: var(--text); }
.kpi-sub { font-size: 12.5px; color: var(--faint); margin-top: 2px; }

/* ---------- feed / list rows ---------- */
.feed { max-height: 560px; overflow-y: auto; }
.row { display:flex; gap: 12px; align-items:flex-start; padding: 12px 2px; border-bottom: 1px solid var(--line); }
.row:last-child { border-bottom: 0; }
.row-time { font-variant-numeric: tabular-nums; font-size: 12px; color: var(--faint); min-width: 38px; padding-top: 2px; }
.row-body { flex: 1; font-size: 13.5px; line-height: 1.45; color: var(--text); }
.row-meta { font-size: 12px; color: var(--muted); margin-top: 3px; }
.tag { display:inline-block; font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 3px; margin-bottom: 4px; }
.tag.opp { color: var(--green); background: rgba(61,214,140,.12); }
.tag.warn { color: var(--red); background: rgba(255,99,105,.12); }
.tag.info { color: var(--muted); background: rgba(138,144,162,.12); }
.tag.accent { color: #AEB7FF; background: var(--accent-soft); }
.empty { color: var(--faint); font-size: 13.5px; padding: 18px 2px; }

/* ---------- widgets ---------- */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
  background: var(--accent); color: #fff; border: 0; border-radius: 4px; font-weight: 500;
  padding: .5rem 1rem; }
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
  background: #6E7DFF; color: #fff; }
.stButton > button:disabled { background: var(--panel-2); color: var(--faint); }
.stDownloadButton > button { background: var(--panel-2); border: 1px solid var(--line-2); }
.stDownloadButton > button:hover { background: var(--line); }
[data-baseweb="select"] > div, [data-baseweb="input"], .stTextInput input, .stTextArea textarea,
.stNumberInput input, .stDateInput input {
  background: var(--panel-2) !important; border-color: var(--line) !important; border-radius: 4px !important; }
.stTabs [role="tablist"] { gap: 4px; background: var(--panel-2); padding: 4px; border-radius: 4px;
  width: fit-content; border: 0 !important; box-shadow: none !important; }
.stTabs [role="tablist"]::after, .stTabs [role="tablist"]::before { display: none !important; }
.stTabs [data-testid="stTab"] { border-radius: 2px; padding: 6px 14px; height: auto; background: transparent;
  border: 0 !important; }
.stTabs [data-testid="stTab"] p { font-size: 13.5px; color: var(--muted); margin: 0; }
.stTabs [data-testid="stTab"][aria-selected="true"] { background: var(--line); }
.stTabs [data-testid="stTab"][aria-selected="true"] p { color: var(--text); }
.stTabs .react-aria-SelectionIndicator, .stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] { display: none !important; }
.stTabs > div:first-child, .stTabs > div > div:first-child { border-bottom: 0 !important; box-shadow: none !important; }
[data-testid="stFileUploaderDropzone"] { background: var(--panel-2); border: 1px dashed var(--line-2); border-radius: 4px; }
[data-testid="stProgress"] > div > div > div > div { background: var(--accent); }
[data-testid="stImage"] img, video { border-radius: 4px; }
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 4px; overflow: hidden; }
[data-testid="stAlert"] { border-radius: 4px; }
hr { border-color: var(--line); }
/* ---------- light main area (sidebar and cards stay dark) ---------- */
.stApp, [data-testid="stMain"], [data-testid="stAppViewContainer"] { background: #FFFFFF; }
[data-testid="stMain"] { color: #14161C; }
[data-testid="stMain"] p, [data-testid="stMain"] li, [data-testid="stMain"] label,
[data-testid="stMain"] .stMarkdown { color: #14161C; }
[data-testid="stMain"] [data-testid="stCaptionContainer"], [data-testid="stMain"] [data-testid="stCaptionContainer"] p { color: #5A6070; }
[data-testid="stMain"] [data-testid="stAlert"] p { color: #14161C; }
.page-head h1 { color: #0E1016; }
.page-head p { color: #5A6070; }
[class*="st-key-card"], .kpi { box-shadow: 0 1px 2px rgba(16,18,24,.10), 0 4px 14px rgba(16,18,24,.08); }
/* inside dark cards: light text again */
[data-testid="stMain"] [class*="st-key-card"], [data-testid="stMain"] [class*="st-key-card"] p,
[data-testid="stMain"] [class*="st-key-card"] li, [data-testid="stMain"] [class*="st-key-card"] label,
[data-testid="stMain"] [class*="st-key-card"] .stMarkdown,
[data-testid="stMain"] [class*="st-key-card"] [data-testid="stAlert"] p { color: var(--text); }
[data-testid="stMain"] [class*="st-key-card"] [data-testid="stCaptionContainer"],
[data-testid="stMain"] [class*="st-key-card"] [data-testid="stCaptionContainer"] p { color: var(--muted); }
[data-testid="stMain"] .stTabs [data-testid="stTab"] p { color: var(--muted); }
[data-testid="stMain"] .stTabs [data-testid="stTab"][aria-selected="true"] p { color: var(--text); }
[data-testid="stMain"] .stButton > button p, [data-testid="stMain"] .stDownloadButton > button p { color: #fff; }
</style>
"""

BRAND = """
<div class="brand">
  <div><div class="brand-name">Play Vision</div><div class="brand-sub">Film analysis</div></div>
</div>
"""

KIND_LABEL = {
    "coverage_shell": "Coverage", "light_box": "Light box", "loaded_box": "Loaded box",
    "blitz_look": "Pressure look", "blitz": "Blitz", "snap": "Snap", "run_lane": "Run lane",
    "open_receiver": "Open receiver", "int_window": "INT window", "soft_spot": "Coverage hole",
    "int_opportunity": "INT chance", "catch_window": "Catch window",
}
SEV_CLASS = {"opportunity": "opp", "warning": "warn", "info": "info"}


def esc(s) -> str:
    return html.escape(str(s))


def page_header(title: str, subtitle: str = "") -> str:
    return f'<div class="page-head"><h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>'


def card_title(title: str, right: str = "") -> str:
    return f'<div class="card-title"><span>{esc(title)}</span><em>{esc(right)}</em></div>'


def kpi(label: str, value, sub: str = "") -> str:
    return (f'<div class="kpi"><div class="kpi-label">{esc(label)}</div>'
            f'<div class="kpi-value">{esc(value)}</div><div class="kpi-sub">{esc(sub)}</div></div>')


def feed(items: list[dict], empty: str = "Insights show up here as the play develops.") -> str:
    """items: dicts with time_s, kind, severity, side, message."""
    if not items:
        return f'<div class="empty">{esc(empty)}</div>'
    rows = []
    for it in items:
        cls = SEV_CLASS.get(it.get("severity"), "info")
        label = KIND_LABEL.get(it.get("kind"), str(it.get("kind", "")).replace("_", " ").title())
        side = it.get("side", "")
        side_txt = {"offense": "For the offense", "defense": "For the defense", "both": "Both sides"}.get(side, "")
        rows.append(
            f'<div class="row"><div class="row-time">{float(it.get("time_s", 0)):.1f}s</div>'
            f'<div class="row-body"><span class="tag {cls}">{esc(label)}</span><br>{esc(it.get("message", ""))}'
            f'<div class="row-meta">{esc(side_txt)}</div></div></div>')
    return '<div class="feed">' + "".join(rows) + "</div>"


def clip_rows(df) -> str:
    if df is None or len(df) == 0:
        return '<div class="empty">No clips yet. Analyze a play to start your film library.</div>'
    rows = []
    for r in df.itertuples():
        meta = " · ".join(str(x) for x in (r.kind, r.team, (f"vs {r.opponent}" if r.opponent else None))
                          if x and str(x) != "None" and str(x) != "nan")
        shell = {"cover0": "Cover 0", "1high": "1-high", "2high": "2-high"}.get(r.shell, "")
        rows.append(f'<div class="row"><div class="row-body">{esc(r.label)}<div class="row-meta">{esc(meta)}</div></div>'
                    + (f'<div><span class="tag accent">{esc(shell)}</span></div>' if shell else '') + '</div>')
    return "".join(rows)


def bar_chart(series, color: str = "#5B6CFF", height: int = 280, horizontal: bool = False):
    """Themed Altair bar chart (labels never clipped, no Streamlit chart chrome)."""
    import altair as alt
    import pandas as pd
    df = pd.DataFrame({"label": [str(i) for i in series.index], "value": list(series.values)})
    lab_kw = dict(labelColor="#8A90A2", labelLimit=220, labelFontSize=12, domain=False, ticks=False, labelPadding=8)
    lab = alt.Axis(**lab_kw)
    val = alt.Axis(labelColor="#5D6375", grid=True, gridColor="#1F232D", domain=False, ticks=False, labelFontSize=11,
                   tickMinStep=1)
    if horizontal:
        enc = dict(y=alt.Y("label:N", sort="-x", title=None, axis=lab), x=alt.X("value:Q", title=None, axis=val))
        mark = alt.Chart(df).mark_bar(color=color, cornerRadiusEnd=1, height={"band": 0.62})
    else:
        enc = dict(x=alt.X("label:N", sort=None, title=None, axis=alt.Axis(labelAngle=0, **lab_kw)),
                   y=alt.Y("value:Q", title=None, axis=val))
        mark = alt.Chart(df).mark_bar(color=color, cornerRadiusEnd=1, width={"band": 0.55})
    tip = [alt.Tooltip("label:N", title=" "), alt.Tooltip("value:Q", title="Value")]
    return (mark.encode(**enc, tooltip=tip).properties(height=height)
            .configure(background="transparent").configure_view(strokeWidth=0)
            .configure_axis(labelFont="Inter", titleFont="Inter"))


def scatter_chart(df, x: str, y: str, color: str = "#F5B544", height: int = 300):
    import altair as alt
    ax = dict(labelColor="#5D6375", grid=True, gridColor="#1F232D", domain=False, ticks=False, titleColor="#8A90A2",
              titleFontWeight=500)
    return (alt.Chart(df).mark_circle(size=90, color=color, opacity=0.75)
            .encode(x=alt.X(f"{x}:Q", title="Yards along field", axis=alt.Axis(**ax), scale=alt.Scale(zero=False)),
                    y=alt.Y(f"{y}:Q", title="Yards across field", axis=alt.Axis(**ax), scale=alt.Scale(zero=False)),
                    tooltip=["message:N"])
            .properties(height=height).configure(background="transparent").configure_view(strokeWidth=0))


# ---------------------------------------------------------------- synced player controls
# These run inside Streamlit component iframes (same origin) and drive the <video> that
# st.video renders on the page, so seeking uses Streamlit's own media server.
_SYNC_JS = r"""
function findVideo(cb){
  let tries = 0;
  (function look(){
    let vids = [];
    try { vids = Array.from(window.parent.document.querySelectorAll('video')); } catch(e) {}
    const v = vids.find(x => x.offsetParent !== null) || vids[0];
    if (v) cb(v); else if (tries++ < 60) setTimeout(look, 250);
  })();
}
function fmt(t){ t = Math.max(0, t||0); const m = Math.floor(t/60), s = Math.floor(t%60); return m + ':' + String(s).padStart(2,'0'); }
"""

_BASE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
* { box-sizing: border-box; font-family: 'Inter', -apple-system, sans-serif; }
body { margin: 0; background: transparent; color: #E8EAF0; }
</style>
"""


def timeline_html(items: list[dict]) -> str:
    """Clickable / draggable purple scrub bar with insight markers."""
    import json
    data = json.dumps([{"t": float(i.get("time_s", 0)), "sev": i.get("severity", "info"),
                        "msg": str(i.get("message", ""))[:140]} for i in items])
    return _BASE_CSS + """
<style>
.bar { display:flex; align-items:center; gap:12px; padding: 6px 2px; user-select:none; }
.btn { width:34px; height:34px; border-radius:4px; background:#5B6CFF; border:0; color:#fff; cursor:pointer;
       display:flex; align-items:center; justify-content:center; flex:none; }
.btn:hover { background:#6E7DFF; }
.track { position:relative; flex:1; height:30px; cursor:pointer; }
.rail { position:absolute; left:0; right:0; top:12px; height:6px; background:#1F232D; border-radius:2px; }
.fill { position:absolute; left:0; top:12px; height:6px; width:0; background:#5B6CFF; border-radius:2px; }
.knob { position:absolute; top:7px; width:16px; height:16px; margin-left:-8px; background:#fff; border-radius:50%;
        box-shadow:0 0 0 3px rgba(91,108,255,.35); left:0; }
.mk { position:absolute; top:3px; width:3px; height:9px; margin-left:-1px; border-radius:1px; opacity:.9; }
.mk:hover { height:12px; top:0; }
.time { font-size:12.5px; color:#8A90A2; font-variant-numeric: tabular-nums; min-width:86px; text-align:right; }
.tip { position:absolute; bottom:34px; transform:translateX(-50%); background:#171A22; border:1px solid #2A2F3B;
       color:#E8EAF0; font-size:12px; padding:6px 8px; border-radius:4px; white-space:nowrap; max-width:420px;
       overflow:hidden; text-overflow:ellipsis; display:none; pointer-events:none; }
</style>
<div class="bar">
  <button class="btn" id="pp" title="Play / pause"><svg width="14" height="14" viewBox="0 0 24 24" fill="#fff" id="ico"><path d="M7 4v16l13-8z"/></svg></button>
  <div class="track" id="track"><div class="rail"></div><div class="fill" id="fill"></div><div id="mks"></div>
    <div class="knob" id="knob"></div><div class="tip" id="tip"></div></div>
  <div class="time" id="time">0:00 / 0:00</div>
</div>
<script>""" + _SYNC_JS + """
const ITEMS = """ + data + """;
const COL = {opportunity:'#3DD68C', warning:'#FF6369', info:'#8A90A2'};
const track = document.getElementById('track'), fill = document.getElementById('fill'),
      knob = document.getElementById('knob'), timeEl = document.getElementById('time'),
      mks = document.getElementById('mks'), tip = document.getElementById('tip'), ico = document.getElementById('ico');
findVideo(v => {
  const dur = () => v.duration && isFinite(v.duration) ? v.duration : 0;
  function draw(){
    const d = dur(), f = d ? v.currentTime / d : 0;
    fill.style.width = (f*100) + '%'; knob.style.left = (f*100) + '%';
    timeEl.textContent = fmt(v.currentTime) + ' / ' + fmt(d);
    ico.innerHTML = v.paused ? '<path d="M7 4v16l13-8z"/>' : '<path d="M6 4h4v16H6zM14 4h4v16h-4z"/>';
  }
  function markers(){
    const d = dur(); if (!d) return; mks.innerHTML = '';
    ITEMS.forEach(it => {
      const m = document.createElement('div'); m.className = 'mk';
      m.style.left = Math.min(100, it.t / d * 100) + '%'; m.style.background = COL[it.sev] || COL.info;
      m.onmouseenter = () => { tip.textContent = fmt(it.t) + '  ' + it.msg; tip.style.left = m.style.left; tip.style.display = 'block'; };
      m.onmouseleave = () => tip.style.display = 'none';
      m.onclick = e => { e.stopPropagation(); v.currentTime = Math.max(0, it.t - 0.5); v.play(); };
      mks.appendChild(m);
    });
  }
  function seekAt(x){ const r = track.getBoundingClientRect(); const f = Math.min(1, Math.max(0, (x - r.left) / r.width));
                      if (dur()) { v.currentTime = f * dur(); draw(); } }
  let drag = false;
  track.addEventListener('mousedown', e => { drag = true; seekAt(e.clientX); });
  window.addEventListener('mousemove', e => { if (drag) seekAt(e.clientX); });
  window.addEventListener('mouseup', () => drag = false);
  document.getElementById('pp').onclick = () => v.paused ? v.play() : v.pause();
  ['timeupdate','play','pause','seeked','loadedmetadata','durationchange'].forEach(ev => v.addEventListener(ev, draw));
  v.addEventListener('loadedmetadata', markers); v.addEventListener('durationchange', markers);
  markers(); draw();
  (function loop(){ if (!v.paused) draw(); requestAnimationFrame(loop); })();
});
</script>
"""


def synced_feed_html(items: list[dict]) -> str:
    """Insight list that follows the video: current insights light up, click one to jump there."""
    import json
    data = json.dumps([{"t": float(i.get("time_s", 0)), "sev": i.get("severity", "info"), "kind": i.get("kind", ""),
                        "label": KIND_LABEL.get(i.get("kind"), str(i.get("kind", "")).replace("_", " ").title()),
                        "msg": str(i.get("message", "")), "side": i.get("side", "")} for i in items])
    return _BASE_CSS + """
<style>
.list { height: 100%; overflow-y: auto; padding-right: 4px; }
.row { display:flex; gap:12px; padding:11px 8px; border-bottom:1px solid #1F232D; cursor:pointer; border-radius:2px;
       opacity:.45; transition: opacity .2s, background .2s; }
.row:hover { background:#171A22; opacity:.9; }
.row.seen { opacity:.8; }
.row.now { opacity:1; background:#171A22; box-shadow: inset 2px 0 0 #5B6CFF; }
.t { font-size:12px; color:#5D6375; min-width:40px; padding-top:2px; font-variant-numeric: tabular-nums; }
.b { flex:1; font-size:13.5px; line-height:1.45; }
.tag { display:inline-block; font-size:11px; font-weight:600; padding:2px 7px; border-radius:3px; margin-bottom:4px; }
.opportunity { color:#3DD68C; background:rgba(61,214,140,.12); } .warning { color:#FF6369; background:rgba(255,99,105,.12); }
.info { color:#8A90A2; background:rgba(138,144,162,.12); }
.meta { font-size:12px; color:#8A90A2; margin-top:3px; }
.empty { color:#5D6375; font-size:13.5px; padding:16px 2px; }
</style>
<div class="list" id="list"></div>
<script>""" + _SYNC_JS + """
const ITEMS = """ + data + """;
const SIDE = {offense:'For the offense', defense:'For the defense', both:'Both sides'};
const list = document.getElementById('list');
if (!ITEMS.length) list.innerHTML = '<div class="empty">No insights for this clip.</div>';
const rows = ITEMS.map(it => {
  const r = document.createElement('div'); r.className = 'row';
  r.innerHTML = '<div class="t">' + it.t.toFixed(1) + 's</div><div class="b"><span class="tag ' + it.sev + '">' +
    it.label + '</span><br>' + it.msg.replace(/</g,'&lt;') + '<div class="meta">' + (SIDE[it.side]||'') + '</div></div>';
  list.appendChild(r); return r;
});
findVideo(v => {
  rows.forEach((r, i) => r.onclick = () => { v.currentTime = Math.max(0, ITEMS[i].t - 0.5); v.play(); });
  let lastNow = -1;
  function sync(){
    const t = v.currentTime; let now = -1;
    ITEMS.forEach((it, i) => {
      const seen = it.t <= t + 0.05, active = seen && t - it.t < 3;
      rows[i].classList.toggle('seen', seen); rows[i].classList.toggle('now', active);
      if (active) now = i;
    });
    if (now !== lastNow && now >= 0) { rows[now].scrollIntoView({block:'nearest', behavior:'smooth'}); }
    lastNow = now;
  }
  ['timeupdate','seeked'].forEach(ev => v.addEventListener(ev, sync)); sync();
});
</script>
"""
