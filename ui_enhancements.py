"""Presentation-only UI enhancements for the AURELIS Streamlit app.

This module deliberately contains no model, inference, data, API, or persistence logic.
"""
from __future__ import annotations

import streamlit as st


_SECTION_LINKS = [
    ("⌂", "Overview", "aurelis-overview"),
    ("⇧", "Upload & analysis", "aurelis-upload"),
    ("◎", "Explainability", "aurelis-explainability"),
    ("▦", "Calibration", "aurelis-calibration"),
    ("⇩", "Reports", "aurelis-reports"),
    ("✳", "Research tools", "aurelis-research"),
]


def render_ui_foundation() -> None:
    """Inject the visual system and optional browser-only interactions."""
    theme = st.session_state.get("aurelis_theme", "light")
    st.markdown(_BASE_CSS, unsafe_allow_html=True)
    st.markdown(_theme_css(theme), unsafe_allow_html=True)
    # Browser-only polish: progress bar, command palette, image zoom, and reveal effects.
    # The rest of the page remains fully usable if the embedded script is blocked.
    st.components.v1.html(_INTERACTION_SCRIPT, height=0, width=0, scrolling=False)


def _theme_css(theme: str) -> str:
    if theme == "dark":
        return """
        <style>
        .stApp {
          --au-bg: #111315;
          --au-surface: #191d20;
          --au-surface-2: #202529;
          --au-ink: #f3f1eb;
          --au-muted: #b3b7b4;
          --au-line: rgba(239,235,222,.13);
          --au-accent: #c5ad79;
          --au-accent-strong: #e0c895;
          --au-shadow: 0 18px 48px rgba(0,0,0,.25);
          background:
            radial-gradient(ellipse at 12% 4%, rgba(154,128,79,.13), transparent 33%),
            radial-gradient(ellipse at 92% 18%, rgba(73,103,113,.10), transparent 28%),
            var(--au-bg) !important;
          color: var(--au-ink);
        }
        [data-testid="stAppViewContainer"], [data-testid="stHeader"] { background: transparent !important; }
        [data-testid="stSidebar"] { background: #171a1d !important; border-right: 1px solid var(--au-line); }
        [data-testid="stSidebar"] * { color: var(--au-ink); }
        .stMarkdown, .stText, label, p, li, h1, h2, h3, h4, [data-testid="stCaptionContainer"] { color: var(--au-ink); }
        [data-testid="stMetric"], [data-testid="stVerticalBlockBorderWrapper"], .aurelis-overview-card {
          background: linear-gradient(145deg, rgba(255,255,255,.055), rgba(255,255,255,.018)) !important;
          border-color: var(--au-line) !important;
        }
        [data-testid="stDataFrame"], [data-testid="stTable"] { background: #181d20; border-color: var(--au-line); }
        [data-testid="stFileUploader"] section { background: rgba(255,255,255,.035) !important; border-color: rgba(197,173,121,.45) !important; }
        [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input, [data-testid="stSelectbox"] div[data-baseweb="select"] {
          background: var(--au-surface-2) !important; color: var(--au-ink) !important; border-color: var(--au-line) !important;
        }
        .aurelis-topnav { background: rgba(24,28,31,.88) !important; border-color: var(--au-line) !important; }
        .aurelis-topnav a, .aurelis-side-link { color: var(--au-ink) !important; }
        .aurelis-hero-glow { opacity: .45; }
        </style>
        """
    return """
    <style>
    .stApp {
      --au-bg: #f5f2ea;
      --au-surface: rgba(255,255,255,.82);
      --au-surface-2: #fffefa;
      --au-ink: #202522;
      --au-muted: #6c736d;
      --au-line: rgba(35,43,37,.12);
      --au-accent: #8b744b;
      --au-accent-strong: #665334;
      --au-shadow: 0 18px 48px rgba(53,48,35,.075);
      background:
        radial-gradient(ellipse at 10% 3%, rgba(195,170,116,.20), transparent 34%),
        radial-gradient(ellipse at 95% 16%, rgba(154,180,159,.15), transparent 29%),
        var(--au-bg) !important;
      color: var(--au-ink);
    }
    [data-testid="stAppViewContainer"], [data-testid="stHeader"] { background: transparent !important; }
    [data-testid="stSidebar"] { background: rgba(250,248,241,.92) !important; border-right: 1px solid var(--au-line); }
    </style>
    """


_BASE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { color-scheme: light; }
html { scroll-behavior: smooth; scroll-padding-top: 110px; }
.stApp, .stApp * { font-family: 'DM Sans', Inter, 'Segoe UI', sans-serif; }
.main .block-container { max-width: 1440px; padding-top: 1.35rem; padding-bottom: 6rem; animation: aurelis-page-enter .55s ease both; }
@keyframes aurelis-page-enter { from { opacity:0; transform:translateY(9px); } to { opacity:1; transform:translateY(0); } }
[data-testid="stSidebar"] { min-width: 238px; }
[data-testid="stSidebar"] > div { padding-top: 1.3rem; }
h1, h2, h3, h4 { font-family: Manrope, Inter, sans-serif !important; letter-spacing: -.035em !important; color: var(--au-ink) !important; }
h1 { font-size: clamp(2.65rem, 5vw, 4.45rem) !important; line-height: 1.02 !important; font-weight: 800 !important; margin-bottom: .15rem !important; }
h2 { font-size: clamp(1.5rem, 2.3vw, 2rem) !important; font-weight: 750 !important; margin-top: .5rem !important; }
h3 { font-size: 1.15rem !important; font-weight: 700 !important; }
p, li, label, [data-testid="stCaptionContainer"] { line-height: 1.65; }
[data-testid="stCaptionContainer"] { color: var(--au-muted) !important; }
hr { border-color: var(--au-line) !important; margin: 1.8rem 0 !important; }
[data-testid="stMetric"] {
  background: var(--au-surface) !important; border: 1px solid var(--au-line) !important;
  border-radius: 18px !important; padding: 1rem 1.05rem !important;
  box-shadow: var(--au-shadow); transition: transform .22s ease, box-shadow .22s ease;
}
[data-testid="stMetric"]:hover { transform: translateY(-3px); box-shadow: 0 20px 44px rgba(30,35,29,.12); }
[data-testid="stMetricLabel"] { color: var(--au-muted) !important; font-size: .82rem !important; }
[data-testid="stMetricValue"] { font-family: Manrope, sans-serif !important; font-weight: 750 !important; color: var(--au-ink) !important; }
[data-testid="stVerticalBlockBorderWrapper"] {
  border: 1px solid var(--au-line) !important; border-radius: 20px !important;
  background: var(--au-surface) !important; box-shadow: var(--au-shadow);
}
.stButton button, .stDownloadButton button, [data-testid="stPopover"] button {
  border-radius: 12px !important; border: 1px solid var(--au-line) !important;
  font-weight: 650 !important; transition: transform .18s ease, box-shadow .18s ease, background .18s ease !important;
}
.stButton button:hover, .stDownloadButton button:hover {
  transform: translateY(-2px); box-shadow: 0 10px 22px rgba(45,45,35,.12) !important;
}
.stButton button:focus-visible, a:focus-visible, input:focus-visible, button:focus-visible {
  outline: 3px solid var(--au-accent) !important; outline-offset: 3px !important;
}
[data-testid="stFileUploader"] section {
  border: 1.5px dashed rgba(139,116,75,.58) !important; border-radius: 18px !important;
  background: linear-gradient(135deg, rgba(205,187,146,.12), rgba(157,183,163,.10)) !important;
  transition: border-color .2s ease, transform .2s ease, background .2s ease !important;
  padding: 1.2rem !important;
}
[data-testid="stFileUploader"] section:hover {
  border-color: var(--au-accent) !important; transform: translateY(-2px);
  background: linear-gradient(135deg, rgba(205,187,146,.20), rgba(157,183,163,.15)) !important;
}
[data-testid="stExpander"] {
  border: 1px solid var(--au-line) !important; border-radius: 16px !important;
  background: var(--au-surface) !important; overflow: hidden; box-shadow: 0 6px 22px rgba(35,40,32,.035);
}
[data-testid="stExpander"] summary { font-weight: 650 !important; padding: .75rem 1rem !important; }
[data-testid="stDataFrame"], [data-testid="stTable"] {
  border: 1px solid var(--au-line) !important; border-radius: 16px !important; overflow: hidden;
}
[data-testid="stAlert"] { border-radius: 14px !important; border-width: 1px !important; }
[data-testid="stImage"] img { border-radius: 16px !important; cursor: zoom-in; transition: transform .22s ease, box-shadow .22s ease; }
[data-testid="stImage"] img:hover { transform: translateY(-2px); box-shadow: var(--au-shadow); }
[data-testid="stTabs"] button { font-weight: 650 !important; }
.aurelis-brandline { color: var(--au-accent) !important; letter-spacing: .18em; text-transform: uppercase; font-size: .68rem; font-weight: 800; }
.aurelis-hero-copy { color: var(--au-muted); font-size: 1.02rem; max-width: 760px; margin: .5rem 0 1rem; }
.aurelis-hero-pills { display:flex; gap:.55rem; flex-wrap:wrap; margin:.85rem 0 1.05rem; }
.aurelis-pill { border:1px solid var(--au-line); background:var(--au-surface); color:var(--au-muted); border-radius:999px; padding:.34rem .72rem; font-size:.72rem; font-weight:700; letter-spacing:.03em; }
.aurelis-breadcrumb { color:var(--au-muted); font-size:.76rem; letter-spacing:.04em; margin:.1rem 0 .75rem; }
.aurelis-topnav {
  position: sticky; top: 2.85rem; z-index: 99; display:flex; align-items:center; gap:.35rem;
  padding:.55rem .65rem; margin:.7rem 0 1.1rem; border:1px solid var(--au-line);
  border-radius:16px; background:rgba(250,248,241,.88); backdrop-filter:blur(18px);
  box-shadow:0 8px 25px rgba(40,45,35,.06); overflow-x:auto; scrollbar-width:none;
}
.aurelis-topnav::-webkit-scrollbar { display:none; }
.aurelis-topnav a, .aurelis-topnav button {
  color:var(--au-ink); text-decoration:none; white-space:nowrap; font-size:.79rem; font-weight:700;
  border:0; background:transparent; padding:.55rem .78rem; border-radius:10px; transition:background .18s ease,color .18s ease;
}
.aurelis-topnav a:hover, .aurelis-topnav a[aria-current="location"] { color:var(--au-accent-strong); background:rgba(175,151,105,.15); }
.aurelis-topnav a::after { content:""; display:block; height:2px; width:0; background:var(--au-accent); transition:width .2s ease; }
.aurelis-topnav a:hover::after, .aurelis-topnav a[aria-current="location"]::after { width:100%; }
.aurelis-topnav .aurelis-command-trigger { margin-left:auto; border:1px solid var(--au-line); background:var(--au-surface); }
.aurelis-side-title { font-family:Manrope,sans-serif; font-weight:800; font-size:1rem; letter-spacing:-.03em; padding:.2rem .35rem .65rem; }
.aurelis-side-link { display:flex; gap:.65rem; align-items:center; padding:.58rem .68rem; border-radius:11px; color:var(--au-ink); text-decoration:none; font-size:.84rem; font-weight:650; margin:.12rem 0; transition:background .18s ease, transform .18s ease; }
.aurelis-side-link:hover { background:rgba(175,151,105,.15); transform:translateX(3px); }
.aurelis-side-icon { display:inline-grid; place-items:center; width:1.55rem; height:1.55rem; border-radius:8px; background:rgba(175,151,105,.16); }
.aurelis-overview-grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:.8rem; margin:.65rem 0 1.05rem; }
.aurelis-overview-card {
  display:block; min-height:132px; padding:1rem 1.05rem; border:1px solid var(--au-line);
  border-radius:18px; color:var(--au-ink) !important; text-decoration:none !important;
  background:var(--au-surface); box-shadow:var(--au-shadow);
  transition:transform .22s ease, box-shadow .22s ease, border-color .22s ease;
}
.aurelis-overview-card:hover { transform:translateY(-4px); border-color:rgba(139,116,75,.5); box-shadow:0 22px 45px rgba(40,40,32,.11); }
.aurelis-card-icon { font-size:1.2rem; color:var(--au-accent); }
.aurelis-card-title { display:block; font-family:Manrope,sans-serif; font-weight:800; margin:.4rem 0 .18rem; }
.aurelis-card-copy { display:block; color:var(--au-muted); font-size:.76rem; line-height:1.5; }
.aurelis-stepper { display:grid; grid-template-columns:repeat(3,1fr); gap:.75rem; margin:.7rem 0 1rem; }
.aurelis-step { display:flex; gap:.7rem; align-items:center; padding:.78rem .9rem; background:var(--au-surface); border:1px solid var(--au-line); border-radius:14px; }
.aurelis-step-number { display:grid; place-items:center; flex:none; width:1.9rem; height:1.9rem; border-radius:50%; background:rgba(175,151,105,.18); color:var(--au-accent-strong); font-weight:800; }
.aurelis-step strong { display:block; font-size:.83rem; }
.aurelis-step small { display:block; color:var(--au-muted); font-size:.7rem; }
.aurelis-section-anchor { height:1px; scroll-margin-top:112px; }
.aurelis-quick-tour { border:1px solid var(--au-line); border-radius:15px; padding:.7rem .9rem; background:var(--au-surface); }
.aurelis-quick-tour ol { margin:.3rem 0 .2rem 1.2rem; }
.aurelis-ui-muted { color:var(--au-muted); }
#aurelis-scroll-progress { position:fixed; top:0; left:0; width:0; height:3px; z-index:100000; background:linear-gradient(90deg,#8b744b,#b8a276,#8ea895); box-shadow:0 0 10px rgba(139,116,75,.35); }
#aurelis-backtop, #aurelis-command-fab {
  position:fixed; right:1.1rem; z-index:99998; border:1px solid var(--au-line);
  border-radius:999px; background:var(--au-surface-2); color:var(--au-ink); box-shadow:0 12px 30px rgba(0,0,0,.15);
  padding:.72rem .95rem; font-weight:750; cursor:pointer; transition:transform .2s ease, opacity .2s ease;
}
#aurelis-backtop { bottom:1.2rem; opacity:0; pointer-events:none; }
#aurelis-backtop.is-visible { opacity:1; pointer-events:auto; }
#aurelis-command-fab { bottom:4.65rem; }
#aurelis-backtop:hover, #aurelis-command-fab:hover { transform:translateY(-3px); }
#aurelis-command-overlay, #aurelis-image-overlay {
  position:fixed; inset:0; z-index:100001; display:none; align-items:flex-start; justify-content:center;
  padding:12vh 1rem 2rem; background:rgba(15,18,17,.62); backdrop-filter:blur(9px);
}
#aurelis-command-overlay.is-open, #aurelis-image-overlay.is-open { display:flex; }
#aurelis-command-panel {
  width:min(620px,96vw); max-height:70vh; overflow:auto; background:var(--au-surface-2);
  color:var(--au-ink); border:1px solid var(--au-line); border-radius:20px; padding:1rem;
  box-shadow:0 30px 90px rgba(0,0,0,.3);
}
#aurelis-command-panel input { width:100%; padding:.9rem 1rem; border:1px solid var(--au-line); border-radius:12px; background:var(--au-surface); color:var(--au-ink); font:inherit; }
.aurelis-command-item { width:100%; text-align:left; display:block; padding:.8rem .9rem; margin:.3rem 0; border:1px solid transparent; border-radius:11px; background:transparent; color:var(--au-ink); cursor:pointer; font:inherit; }
.aurelis-command-item:hover, .aurelis-command-item:focus-visible { background:rgba(175,151,105,.14); border-color:var(--au-line); outline:none; }
#aurelis-image-overlay { align-items:center; padding:1rem; }
#aurelis-image-panel { width:min(1100px,96vw); max-height:92vh; background:var(--au-surface-2); color:var(--au-ink); border:1px solid var(--au-line); border-radius:18px; padding:.75rem; display:flex; flex-direction:column; gap:.55rem; }
#aurelis-image-tools { display:flex; align-items:center; justify-content:space-between; gap:.5rem; flex-wrap:wrap; }
#aurelis-image-tools button { border:1px solid var(--au-line); background:var(--au-surface); color:var(--au-ink); padding:.45rem .7rem; border-radius:9px; cursor:pointer; }
#aurelis-image-stage { height:min(72vh,760px); overflow:hidden; display:grid; place-items:center; background:rgba(120,120,120,.08); border-radius:12px; cursor:grab; }
#aurelis-image-stage img { max-width:100%; max-height:100%; object-fit:contain; transform-origin:center; user-select:none; }
.aurelis-reveal { opacity:0; transform:translateY(14px); transition:opacity .55s ease, transform .55s ease; }
.aurelis-reveal.is-in { opacity:1; transform:translateY(0); }
@media (max-width: 950px) {
  .aurelis-overview-grid { grid-template-columns:repeat(2,minmax(0,1fr)); }
  .aurelis-topnav { top:2.6rem; }
}
@media (max-width: 640px) {
  .main .block-container { padding-left:1rem; padding-right:1rem; padding-top:.85rem; }
  h1 { font-size:2.45rem !important; }
  .aurelis-overview-grid { grid-template-columns:1fr 1fr; gap:.55rem; }
  .aurelis-overview-card { min-height:122px; padding:.75rem; }
  .aurelis-card-copy { font-size:.7rem; }
  .aurelis-stepper { grid-template-columns:1fr; gap:.45rem; }
  .aurelis-topnav { top:2.55rem; border-radius:12px; }
  .aurelis-topnav a { padding:.5rem .58rem; font-size:.73rem; }
  #aurelis-command-fab { right:.7rem; bottom:4.4rem; }
  #aurelis-backtop { right:.7rem; bottom:.8rem; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { scroll-behavior:auto !important; animation-duration:.01ms !important; animation-iteration-count:1 !important; transition-duration:.01ms !important; }
  .aurelis-reveal { opacity:1 !important; transform:none !important; }
}
</style>
"""


_INTERACTION_SCRIPT = r"""
<!doctype html><html><head><style>html,body{margin:0;padding:0;overflow:hidden}</style></head><body>
<script>
(function () {
  function installAurelisInteractions() {
    var doc;
    try { doc = window.parent.document; } catch (e) { return; }
    if (!doc || !doc.body) return;

    if (!doc.getElementById("aurelis-scroll-progress")) {
      var progress = doc.createElement("div");
      progress.id = "aurelis-scroll-progress";
      doc.body.appendChild(progress);
    }
    if (!doc.getElementById("aurelis-backtop")) {
      var topButton = doc.createElement("button");
      topButton.id = "aurelis-backtop";
      topButton.type = "button";
      topButton.textContent = "↑ Top";
      topButton.setAttribute("aria-label", "Back to top");
      topButton.addEventListener("click", function () { doc.defaultView.scrollTo({top:0,behavior:"smooth"}); });
      doc.body.appendChild(topButton);
    }
    if (!doc.getElementById("aurelis-command-fab")) {
      var fab = doc.createElement("button");
      fab.id = "aurelis-command-fab";
      fab.type = "button";
      fab.textContent = "⌘  Quick jump";
      fab.setAttribute("aria-label", "Open quick navigation command palette");
      doc.body.appendChild(fab);
    }
    if (!doc.getElementById("aurelis-command-overlay")) {
      var overlay = doc.createElement("div");
      overlay.id = "aurelis-command-overlay";
      overlay.innerHTML = '<div id="aurelis-command-panel" role="dialog" aria-modal="true" aria-label="Quick navigation"><div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:.65rem"><strong>Quick navigation</strong><button type="button" id="aurelis-command-close" aria-label="Close" style="border:0;background:transparent;font-size:1.25rem;cursor:pointer">×</button></div><input id="aurelis-command-search" type="search" placeholder="Search a section…" autocomplete="off"><div id="aurelis-command-items"></div><div style="font-size:.72rem;opacity:.65;margin-top:.6rem">Press Esc to close · Ctrl/⌘ K to open</div></div>';
      doc.body.appendChild(overlay);
    }
    if (!doc.getElementById("aurelis-image-overlay")) {
      var imageOverlay = doc.createElement("div");
      imageOverlay.id = "aurelis-image-overlay";
      imageOverlay.innerHTML = '<div id="aurelis-image-panel" role="dialog" aria-modal="true" aria-label="Image viewer"><div id="aurelis-image-tools"><strong>Image viewer</strong><span><button id="aurelis-zoom-out" type="button">−</button> <button id="aurelis-zoom-in" type="button">+</button> <button id="aurelis-zoom-reset" type="button">Reset</button> <button id="aurelis-image-close" type="button">Close</button></span></div><div id="aurelis-image-stage"><img id="aurelis-viewer-image" alt="Expanded research image"></div><small style="opacity:.65">Scroll to zoom · drag to pan</small></div>';
      doc.body.appendChild(imageOverlay);
    }

    var navItems = [
      ["Overview", "aurelis-overview"], ["Upload & analysis", "aurelis-upload"],
      ["Explainability", "aurelis-explainability"], ["Calibration", "aurelis-calibration"],
      ["Reports", "aurelis-reports"], ["Research tools", "aurelis-research"]
    ];
    var list = doc.getElementById("aurelis-command-items");
    if (list && !list.dataset.ready) {
      navItems.forEach(function (item) {
        var button = doc.createElement("button");
        button.className = "aurelis-command-item";
        button.type = "button";
        button.textContent = item[0];
        button.dataset.target = item[1];
        button.addEventListener("click", function () {
          var target = doc.getElementById(item[1]);
          if (target) target.scrollIntoView({behavior:"smooth",block:"start"});
          doc.getElementById("aurelis-command-overlay").classList.remove("is-open");
        });
        list.appendChild(button);
      });
      list.dataset.ready = "1";
    }

    function openCommand() {
      var overlay = doc.getElementById("aurelis-command-overlay");
      overlay.classList.add("is-open");
      var input = doc.getElementById("aurelis-command-search");
      input.value = "";
      input.focus();
      filterCommands("");
    }
    function filterCommands(value) {
      var query = String(value || "").toLowerCase();
      doc.querySelectorAll(".aurelis-command-item").forEach(function (item) {
        item.style.display = item.textContent.toLowerCase().includes(query) ? "block" : "none";
      });
    }

    var fab = doc.getElementById("aurelis-command-fab");
    if (fab && !fab.dataset.ready) { fab.addEventListener("click", openCommand); fab.dataset.ready = "1"; }
    var navTrigger = doc.getElementById("aurelis-command-trigger");
    if (navTrigger && !navTrigger.dataset.ready) {
      navTrigger.addEventListener("click", function (event) { event.preventDefault(); openCommand(); });
      navTrigger.dataset.ready = "1";
    }
    var close = doc.getElementById("aurelis-command-close");
    if (close && !close.dataset.ready) {
      close.addEventListener("click", function () { doc.getElementById("aurelis-command-overlay").classList.remove("is-open"); });
      close.dataset.ready = "1";
    }
    var commandOverlay = doc.getElementById("aurelis-command-overlay");
    if (commandOverlay && !commandOverlay.dataset.ready) {
      commandOverlay.addEventListener("click", function (event) { if (event.target === commandOverlay) commandOverlay.classList.remove("is-open"); });
      commandOverlay.dataset.ready = "1";
    }
    var search = doc.getElementById("aurelis-command-search");
    if (search && !search.dataset.ready) { search.addEventListener("input", function () { filterCommands(search.value); }); search.dataset.ready = "1"; }

    if (!doc.body.dataset.aurelisKeys) {
      doc.addEventListener("keydown", function (event) {
        if ((event.ctrlKey || event.metaKey) && String(event.key).toLowerCase() === "k") { event.preventDefault(); openCommand(); }
        if (event.key === "Escape") {
          doc.getElementById("aurelis-command-overlay").classList.remove("is-open");
          doc.getElementById("aurelis-image-overlay").classList.remove("is-open");
        }
      });
      doc.body.dataset.aurelisKeys = "1";
    }

    var imageClose = doc.getElementById("aurelis-image-close");
    if (imageClose && !imageClose.dataset.ready) {
      imageClose.addEventListener("click", function () { doc.getElementById("aurelis-image-overlay").classList.remove("is-open"); });
      imageClose.dataset.ready = "1";
    }
    var viewer = doc.getElementById("aurelis-viewer-image");
    var stage = doc.getElementById("aurelis-image-stage");
    if (viewer && !viewer.dataset.ready) {
      var zoom = 1, x = 0, y = 0, dragging = false, startX = 0, startY = 0;
      function draw() { viewer.style.transform = "translate("+x+"px,"+y+"px) scale("+zoom+")"; }
      function reset() { zoom=1; x=0; y=0; draw(); }
      doc.getElementById("aurelis-zoom-in").addEventListener("click",function(){zoom=Math.min(zoom*1.25,5);draw();});
      doc.getElementById("aurelis-zoom-out").addEventListener("click",function(){zoom=Math.max(zoom/1.25,1);if(zoom===1){x=0;y=0;}draw();});
      doc.getElementById("aurelis-zoom-reset").addEventListener("click",reset);
      stage.addEventListener("wheel",function(e){e.preventDefault();zoom=Math.max(1,Math.min(5,zoom*(e.deltaY<0?1.12:.89)));draw();},{passive:false});
      stage.addEventListener("pointerdown",function(e){dragging=true;startX=e.clientX-x;startY=e.clientY-y;stage.setPointerCapture(e.pointerId);stage.style.cursor="grabbing";});
      stage.addEventListener("pointermove",function(e){if(!dragging)return;x=e.clientX-startX;y=e.clientY-startY;draw();});
      stage.addEventListener("pointerup",function(){dragging=false;stage.style.cursor="grab";});
      viewer.dataset.ready = "1";
    }

    var imageOverlayEl = doc.getElementById("aurelis-image-overlay");
    if (imageOverlayEl && !imageOverlayEl.dataset.ready) {
      imageOverlayEl.addEventListener("click",function(e){if(e.target===imageOverlayEl)imageOverlayEl.classList.remove("is-open");});
      imageOverlayEl.dataset.ready="1";
    }
    doc.querySelectorAll('[data-testid="stImage"] img').forEach(function (img) {
      if (img.dataset.aurelisZoomReady) return;
      img.addEventListener("click",function(){
        var large = doc.getElementById("aurelis-viewer-image");
        large.src = img.src;
        large.alt = img.alt || "Expanded research image";
        doc.getElementById("aurelis-image-overlay").classList.add("is-open");
        doc.getElementById("aurelis-zoom-reset").click();
      });
      img.dataset.aurelisZoomReady = "1";
    });

    var progress = doc.getElementById("aurelis-scroll-progress");
    var topButton = doc.getElementById("aurelis-backtop");
    function updateScroll() {
      var root = doc.documentElement;
      var max = root.scrollHeight - root.clientHeight;
      var scrollTop = doc.defaultView.scrollY || root.scrollTop;
      var current = max > 0 ? (scrollTop / max) * 100 : 0;
      progress.style.width = current + "%";
      topButton.classList.toggle("is-visible", scrollTop > 480);
    }
    if (!doc.body.dataset.aurelisScroll) {
      doc.addEventListener("scroll",updateScroll,{passive:true});
      doc.body.dataset.aurelisScroll = "1";
    }
    updateScroll();

    if (!doc.body.dataset.aurelisReveal) {
      var observer = new doc.defaultView.IntersectionObserver(function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) { entry.target.classList.add("is-in"); observer.unobserve(entry.target); }
        });
      },{threshold:.08});
      function observeReveal() {
        doc.querySelectorAll(".main .block-container > div[data-testid], .main .block-container > div > div[data-testid]").forEach(function (el) {
          if (!el.classList.contains("aurelis-reveal")) { el.classList.add("aurelis-reveal"); observer.observe(el); }
        });
      }
      observeReveal();
      new doc.defaultView.MutationObserver(observeReveal).observe(doc.querySelector(".main .block-container") || doc.body,{childList:true,subtree:true});
      doc.body.dataset.aurelisReveal = "1";
    }

    if (!doc.body.dataset.aurelisActiveNav) {
      var anchors = navItems.map(function(item){return doc.getElementById(item[1]);}).filter(Boolean);
      if (anchors.length && doc.defaultView && "IntersectionObserver" in doc.defaultView) {
        var navObserver = new doc.defaultView.IntersectionObserver(function(entries){
          entries.forEach(function(entry){
            if(!entry.isIntersecting)return;
            doc.querySelectorAll(".aurelis-topnav a[data-section]").forEach(function(a){
              if(a.dataset.section===entry.target.id)a.setAttribute("aria-current","location");
              else a.removeAttribute("aria-current");
            });
          });
        },{rootMargin:"-18% 0px -72% 0px"});
        anchors.forEach(function(anchor){navObserver.observe(anchor);});
      }
      doc.body.dataset.aurelisActiveNav = "1";
    }
  }
  installAurelisInteractions();
  var tries = 0;
  var timer = setInterval(function(){installAurelisInteractions();tries+=1;if(tries>12)clearInterval(timer);},650);
})();
</script></body></html>
"""


def render_header() -> None:
    left, right = st.columns([6.5, 1.5], vertical_alignment="center")
    with left:
        st.markdown('<div class="aurelis-brandline">Research workspace · Image intelligence</div>', unsafe_allow_html=True)
        st.title("AURELIS")
        st.subheader("Experimental Chest X-ray Classification")
        st.markdown(
            '<div class="aurelis-hero-copy">A focused workspace for image workflows, model explanations, calibration exploration, and research reporting.</div>'
            '<div class="aurelis-hero-pills"><span class="aurelis-pill">RESEARCH WORKSPACE</span><span class="aurelis-pill">BATCH WORKFLOW</span><span class="aurelis-pill">EXPLAINABILITY</span><span class="aurelis-pill">REPORTING</span></div>',
            unsafe_allow_html=True,
        )
    with right:
        current = st.session_state.get("aurelis_theme", "light")
        label = "☾ Dark mode" if current == "light" else "☼ Light mode"
        if st.button(label, key="aurelis_theme_toggle", use_container_width=True, help="Switch the website appearance"):
            st.session_state["aurelis_theme"] = "dark" if current == "light" else "light"
            st.rerun()
    st.warning("Research use only — not for diagnosis, treatment, or medical triage.")


def render_sidebar_navigation() -> None:
    with st.sidebar:
        st.markdown('<div class="aurelis-side-title">AURELIS / WORKSPACE</div>', unsafe_allow_html=True)
        st.caption("Navigate your research workspace")
        links = "".join(
            '<a class="aurelis-side-link" href="#' + target + '" title="Jump to ' + label + '">'
            '<span class="aurelis-side-icon">' + icon + '</span><span>' + label + '</span></a>'
            for icon, label, target in _SECTION_LINKS
        )
        st.markdown(links, unsafe_allow_html=True)
        st.divider()
        st.caption("Keyboard shortcut")
        st.code("Ctrl / ⌘  +  K", language=None)
        st.caption("Use the quick-jump palette to move between sections.")


def render_breadcrumb() -> None:
    st.markdown(
        '<div class="aurelis-breadcrumb">WORKSPACE&nbsp; / &nbsp;RESEARCH CONSOLE&nbsp; / &nbsp;OVERVIEW</div>',
        unsafe_allow_html=True,
    )


def render_top_navigation() -> None:
    links = "".join(
        '<a href="#' + target + '" data-section="' + target + '" title="Navigate to ' + label + '">' + label + '</a>'
        for _, label, target in _SECTION_LINKS
    )
    st.markdown(
        '<nav class="aurelis-topnav" aria-label="Main navigation">'
        + links
        + '<button type="button" id="aurelis-command-trigger" class="aurelis-command-trigger" title="Quick navigation (Ctrl or Command + K)">⌘K&nbsp; Quick jump</button>'
        + '</nav>',
        unsafe_allow_html=True,
    )


def render_overview_cards() -> None:
    st.markdown('<div id="aurelis-overview" class="aurelis-section-anchor"></div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="aurelis-overview-grid">
          <a class="aurelis-overview-card" href="#aurelis-upload" title="Go to image upload and batch analysis">
            <span class="aurelis-card-icon">⇧</span><span class="aurelis-card-title">Image workspace</span>
            <span class="aurelis-card-copy">Upload images and ZIP batches, then review the experimental outputs.</span>
          </a>
          <a class="aurelis-overview-card" href="#aurelis-explainability" title="Go to visual explanations">
            <span class="aurelis-card-icon">◎</span><span class="aurelis-card-title">Explainability</span>
            <span class="aurelis-card-copy">Explore occlusion sensitivity maps and image-level explanations.</span>
          </a>
          <a class="aurelis-overview-card" href="#aurelis-calibration" title="Go to calibration tools">
            <span class="aurelis-card-icon">▦</span><span class="aurelis-card-title">Calibration lab</span>
            <span class="aurelis-card-copy">Inspect calibration summaries and threshold analysis from uploaded labels.</span>
          </a>
          <a class="aurelis-overview-card" href="#aurelis-reports" title="Go to research report exports">
            <span class="aurelis-card-icon">⇩</span><span class="aurelis-card-title">Research reports</span>
            <span class="aurelis-card-copy">Create and export PDF, CSV, and JSON research summaries.</span>
          </a>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_quick_tour() -> None:
    with st.expander("Start here · Interactive workspace tour", expanded=False):
        st.markdown(
            """
            <div class="aurelis-quick-tour">
              <strong>Welcome to AURELIS</strong>
              <ol>
                <li><b>Upload & analysis</b> — add one or more image files or a ZIP archive.</li>
                <li><b>Explainability</b> — inspect the visual response of the model to occluded image regions.</li>
                <li><b>Calibration</b> — provide labelled prediction rows to explore score calibration and thresholds.</li>
                <li><b>Reports</b> — export the results already generated in this session.</li>
                <li><b>Research tools</b> — access the optional ViT ONNX and representation comparison workflows.</li>
              </ol>
              <span class="aurelis-ui-muted">All outputs remain experimental and are not for medical decision-making.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_workflow_stepper() -> None:
    st.markdown(
        """
        <div class="aurelis-stepper" aria-label="Three-step research workflow">
          <div class="aurelis-step"><span class="aurelis-step-number">1</span><span><strong>Upload</strong><small>Images or ZIP archive</small></span></div>
          <div class="aurelis-step"><span class="aurelis-step-number">2</span><span><strong>Review</strong><small>Experimental outputs</small></span></div>
          <div class="aurelis-step"><span class="aurelis-step-number">3</span><span><strong>Export</strong><small>Research report package</small></span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_anchor(section_id: str) -> None:
    st.markdown(
        '<div id="' + section_id + '" class="aurelis-section-anchor"></div>',
        unsafe_allow_html=True,
    )
