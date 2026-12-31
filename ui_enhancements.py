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
    theme = st.session_state.get("aurelis_theme", "dark")
    st.markdown(_BASE_CSS, unsafe_allow_html=True)
    st.markdown(_theme_css(theme), unsafe_allow_html=True)
    # Brand rotation is lightweight and remains available on the landing page too.
    st.components.v1.html(_BRAND_SCROLL_SCRIPT, height=0, width=0, scrolling=False)
    # Keep the larger workspace-only floating controls out of the initial overview screen.
    if st.session_state.get("aurelis_view", "overview") == "workspace":
        st.components.v1.html(_INTERACTION_SCRIPT, height=0, width=0, scrolling=False)


def _theme_css(theme: str) -> str:
    if theme == "dark":
        return """
        <style>
        :root { color-scheme: dark; }
        .stApp {
          --au-bg: #111315;
          --au-surface: #191d20;
          --au-surface-2: #202529;
          --au-ink: #f3f1eb;
          --au-muted: #b3b7b4;
          --au-line: rgba(239,235,222,.13);
          --au-accent: #9ca6ad;
          --au-accent-strong: #e5e9eb;
          --au-shadow: 0 18px 48px rgba(0,0,0,.25);
          background:
            radial-gradient(ellipse at 12% 4%, rgba(180,188,193,.10), transparent 33%),
            radial-gradient(ellipse at 92% 18%, rgba(120,130,137,.09), transparent 28%),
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
        [data-testid="stFileUploader"] section { background: rgba(255,255,255,.035) !important; border-color: rgba(156,166,173,.42) !important; }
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
    :root { color-scheme: light; }
    .stApp {
      --au-bg: #f3efe6;
      --au-surface: rgba(251,248,240,.88);
      --au-surface-2: #fbf8f0;
      --au-ink: #292d28;
      --au-muted: #77776c;
      --au-line: rgba(75,78,63,.16);
      --au-accent: #89917c;
      --au-accent-strong: #50665a;
      --au-shadow: 0 18px 48px rgba(76,67,48,.075);
      background:
        radial-gradient(ellipse at 10% 3%, rgba(199,183,146,.18), transparent 34%),
        radial-gradient(ellipse at 95% 16%, rgba(139,157,137,.13), transparent 29%),
        var(--au-bg) !important;
      color: var(--au-ink);
    }
    [data-testid="stAppViewContainer"], [data-testid="stHeader"] { background: transparent !important; }
    [data-testid="stSidebar"] { background: rgba(243,239,230,.96) !important; border-right: 1px solid var(--au-line); }
    </style>
    """


_BASE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@400;500;600;700&family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { color-scheme: light dark; }
html { scroll-behavior: smooth; scroll-padding-top: 110px; }
.stApp, .stApp * { font-family: 'DM Sans', Inter, 'Segoe UI', sans-serif; }
.main .block-container { max-width: 1440px; padding-top: 1.35rem; padding-bottom: 6rem; animation: aurelis-page-enter .55s ease both; }
@keyframes aurelis-page-enter { from { opacity:0; transform:translateY(9px); } to { opacity:1; transform:translateY(0); } }
[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"] { display: none !important; }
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
  border: 1.5px dashed rgba(95,108,117,.46) !important; border-radius: 18px !important;
  background: linear-gradient(135deg, rgba(183,190,195,.11), rgba(130,141,149,.08)) !important;
  transition: border-color .2s ease, transform .2s ease, background .2s ease !important;
  padding: 1.2rem !important;
}
[data-testid="stFileUploader"] section:hover {
  border-color: var(--au-accent) !important; transform: translateY(-2px);
  background: linear-gradient(135deg, rgba(183,190,195,.18), rgba(130,141,149,.12)) !important;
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
  border-radius:16px; background:rgba(249,250,250,.90); backdrop-filter:blur(18px);
  box-shadow:0 8px 25px rgba(40,45,35,.06); overflow-x:auto; scrollbar-width:none;
}
.aurelis-topnav::-webkit-scrollbar { display:none; }
.aurelis-topnav a, .aurelis-topnav button {
  color:var(--au-ink); text-decoration:none; white-space:nowrap; font-size:.79rem; font-weight:700;
  border:0; background:transparent; padding:.55rem .78rem; border-radius:10px; transition:background .18s ease,color .18s ease;
}
.aurelis-topnav a:hover, .aurelis-topnav a[aria-current="location"] { color:var(--au-accent-strong); background:rgba(92,104,113,.12); }
.aurelis-topnav a::after { content:""; display:block; height:2px; width:0; background:var(--au-accent); transition:width .2s ease; }
.aurelis-topnav a:hover::after, .aurelis-topnav a[aria-current="location"]::after { width:100%; }
.aurelis-topnav .aurelis-command-trigger { margin-left:auto; border:1px solid var(--au-line); background:var(--au-surface); }
.aurelis-side-title { font-family:Manrope,sans-serif; font-weight:800; font-size:1rem; letter-spacing:-.03em; padding:.2rem .35rem .65rem; }
.aurelis-side-link { display:flex; gap:.65rem; align-items:center; padding:.58rem .68rem; border-radius:11px; color:var(--au-ink); text-decoration:none; font-size:.84rem; font-weight:650; margin:.12rem 0; transition:background .18s ease, transform .18s ease; }
.aurelis-side-link:hover { background:rgba(92,104,113,.12); transform:translateX(3px); }
.aurelis-side-icon { display:inline-grid; place-items:center; width:1.55rem; height:1.55rem; border-radius:8px; background:rgba(92,104,113,.12); }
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

/* Preserve a semantic H1 for assistive technology and Streamlit smoke tests without adding a second visible headline. */
.main [data-testid="stHeading"]:has(h1){position:absolute!important;width:1px!important;height:1px!important;padding:0!important;margin:-1px!important;overflow:hidden!important;clip:rect(0,0,0,0)!important;white-space:nowrap!important;border:0!important}
/* AURELIS editorial redesign: monochrome, asymmetrical, spacious and tactile. */
.main .block-container{max-width:1580px;padding-top:1.25rem;padding-bottom:7rem}
h1,h2,h3,h4{letter-spacing:-.055em!important}h2{margin-top:2.25rem!important;margin-bottom:.8rem!important}
hr{margin:2.35rem 0!important}
.aurelis-topnav{border-radius:5px!important;background:rgba(250,251,251,.9)!important;backdrop-filter:blur(22px);padding:.48rem .65rem}
.aurelis-topnav a,.aurelis-topnav button{border-radius:3px!important;letter-spacing:.015em}
.aurelis-topnav a[aria-current="location"]{background:rgba(92,104,113,.12)!important;color:#222a30!important}
.aurelis-topnav a::after{height:2px;background:#64717a!important}
.aurelis-overview-grid{grid-template-columns:1.22fr .92fr 1.02fr 1.1fr;gap:1rem;align-items:start;margin:1.15rem 0 1.5rem}
.aurelis-overview-card{min-height:150px!important;border-radius:5px!important;padding:1.25rem!important;background:rgba(255,255,255,.76)!important}
.aurelis-overview-card:nth-child(2){margin-top:1.25rem}.aurelis-overview-card:nth-child(4){margin-top:.65rem}
.aurelis-overview-card:hover{transform:translateY(-6px) rotate(-.25deg)!important;border-color:rgba(76,88,97,.4)!important}
.aurelis-card-icon{color:#58656e!important}.aurelis-card-title{letter-spacing:-.035em}
.aurelis-step{border-radius:4px!important;background:rgba(255,255,255,.74)!important}
.aurelis-step-number{border-radius:3px!important;background:#e8ebed!important;color:#303a40!important}
.aurelis-side-link{border-radius:4px!important}.aurelis-side-link:hover{background:rgba(90,101,110,.10)!important;transform:translateX(5px)}
.aurelis-side-icon{border-radius:3px!important;background:#e7eaec!important;color:#303a40!important}
.st-key-aurelis_theme_toggle button {
  min-height:34px!important;padding:.35rem .6rem!important;
  border:1px solid var(--au-line)!important;border-radius:4px!important;
  background:var(--au-surface-2)!important;color:var(--au-ink)!important;
  box-shadow:none!important;font-size:.64rem!important;font-weight:700!important;
  letter-spacing:.11em!important;transition:background .18s ease,border-color .18s ease,transform .18s ease!important;
}
.st-key-aurelis_theme_toggle button:hover {
  border-color:var(--au-accent)!important;transform:translateY(-1px);
  filter:brightness(1.06);
}
.st-key-aurelis_theme_toggle button:focus-visible {
  outline:2px solid var(--au-accent-strong)!important;outline-offset:2px;
}
.st-key-aurelis_demo_open {margin-top:-.28rem}
.stButton button,.stDownloadButton button,[data-testid="stPopover"] button{border-radius:4px!important;position:relative;overflow:hidden}
.stButton button:hover,.stDownloadButton button:hover{box-shadow:0 14px 32px rgba(23,31,36,.13)!important}
.stButton button::before,.stDownloadButton button::before{content:"";position:absolute;inset:0;pointer-events:none;background:radial-gradient(130px circle at var(--mx,50%) var(--my,50%),rgba(255,255,255,.24),transparent 72%);opacity:0;transition:opacity .2s ease}
.stButton button:hover::before,.stDownloadButton button:hover::before{opacity:1}
[data-testid="stMetric"],[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stExpander"],[data-testid="stAlert"]{border-radius:5px!important}
[data-testid="stFileUploader"] section{border-radius:5px!important;background:linear-gradient(120deg,rgba(255,255,255,.75),rgba(229,233,235,.62))!important;border-color:rgba(82,94,102,.4)!important}
[data-testid="stFileUploader"] section:hover{background:linear-gradient(120deg,#fff,#e6eaec)!important;border-color:#68747d!important}
[data-testid="stTabs"] button{border-radius:3px!important}
[data-testid="stDataFrame"],[data-testid="stTable"]{border-radius:5px!important}
#aurelis-scroll-progress{height:2px!important;background:linear-gradient(90deg,#444e55,#aab2b7,#56616a)!important;box-shadow:none!important}
#aurelis-backtop,#aurelis-command-fab{border-radius:4px!important;background:rgba(250,251,251,.94)!important;backdrop-filter:blur(16px)}
.aurelis-reveal{transform:translate3d(0,22px,0) scale(.992)!important;filter:blur(2px);transition:opacity .7s cubic-bezier(.2,.7,.2,1),transform .7s cubic-bezier(.2,.7,.2,1),filter .7s ease!important}
.aurelis-reveal.is-in{transform:translate3d(0,0,0) scale(1)!important;filter:blur(0)}
img[role="button"]:focus-visible,#aurelis-command-panel button:focus-visible,#aurelis-image-panel button:focus-visible,#aurelis-image-stage:focus-visible{outline:3px solid var(--au-accent)!important;outline-offset:3px!important}
@media(max-width:950px){.aurelis-overview-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.aurelis-overview-card:nth-child(2),.aurelis-overview-card:nth-child(4){margin-top:0}}
@media(max-width:640px){.main .block-container{padding-left:.8rem;padding-right:.8rem}.aurelis-overview-grid{gap:.55rem}.aurelis-overview-card{min-height:126px!important;padding:.85rem!important}}
@media(prefers-reduced-motion:reduce){.aurelis-reveal{filter:none!important;transform:none!important}}



/* AURELIS calm vintage / medical research direction */
.main .block-container{max-width:1320px;padding-top:1.15rem;padding-bottom:5rem}
.aurelis-landing-shell{color:var(--au-ink);padding:.1rem 0 1.2rem}
.aurelis-landing-shell .aurelis-overline{display:flex;align-items:center;gap:.7rem;color:var(--au-accent-strong);font:600 .68rem/1.4 "DM Sans",sans-serif;letter-spacing:.18em;text-transform:uppercase}
.aurelis-landing-shell .aurelis-overline:before{content:"";width:28px;height:1px;background:#a39169}
.aurelis-landing-intro{display:grid;grid-template-columns:1fr auto;align-items:end;gap:1.5rem;margin:1.25rem 0 1.2rem}
.aurelis-landing-intro h2{font:500 clamp(2.5rem,5.1vw,4.2rem)/.98 "Cormorant Garamond",Georgia,serif!important;letter-spacing:-.035em!important;margin:0!important;max-width:13ch;color:var(--au-ink)!important}
.aurelis-landing-intro h2 em{font-weight:400;color:#7f8b77}
.aurelis-landing-intro p{max-width:390px;margin:0 0 .35rem;color:var(--au-muted);font-size:.94rem;line-height:1.75}
.aurelis-landing-meta{display:flex;gap:1.4rem;flex-wrap:wrap;padding:.9rem 0;border-top:1px solid var(--au-line);border-bottom:1px solid var(--au-line);color:var(--au-muted);font:600 .65rem/1.5 "DM Sans",sans-serif;letter-spacing:.12em;text-transform:uppercase}
.aurelis-landing-meta span{display:flex;align-items:center;gap:.45rem}
.aurelis-landing-meta b{color:var(--au-accent-strong);font-weight:700}
.aurelis-section-heading{display:flex;align-items:end;justify-content:space-between;gap:1rem;margin:2.1rem 0 .9rem}
.aurelis-section-heading small{color:var(--au-accent-strong);font:600 .65rem/1.5 "DM Sans",sans-serif;letter-spacing:.16em;text-transform:uppercase}
.aurelis-section-heading h3{font:500 clamp(1.9rem,3.3vw,2.7rem)/1 "Cormorant Garamond",Georgia,serif!important;letter-spacing:-.02em!important;margin:.22rem 0 0!important;color:var(--au-ink)!important}
.aurelis-section-heading p{max-width:330px;margin:0;color:var(--au-muted);font-size:.82rem;line-height:1.6}
.aurelis-feature-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.75rem}
.aurelis-feature-card{position:relative;min-height:174px;padding:1.05rem 1.1rem 1rem;border:1px solid var(--au-line);background:linear-gradient(145deg,rgba(255,253,247,.84),rgba(237,233,221,.72));box-shadow:0 8px 24px rgba(72,65,48,.035);overflow:hidden;transition:transform .28s cubic-bezier(.2,.7,.2,1),box-shadow .28s ease,border-color .28s ease;animation:aurelis-soft-arrive .65s both}
.aurelis-feature-card:nth-child(2){animation-delay:.06s}.aurelis-feature-card:nth-child(3){animation-delay:.12s}.aurelis-feature-card:nth-child(4){animation-delay:.18s}.aurelis-feature-card:nth-child(5){animation-delay:.24s}
.aurelis-feature-card:after{content:"";position:absolute;right:-34px;bottom:-56px;width:130px;height:130px;border:1px solid rgba(128,139,117,.18);border-radius:50%;box-shadow:0 0 0 14px rgba(128,139,117,.035),0 0 0 30px rgba(128,139,117,.025);pointer-events:none}
.aurelis-feature-card:hover{transform:translateY(-4px);border-color:rgba(93,113,94,.36);box-shadow:0 18px 38px rgba(72,65,48,.085)}
.aurelis-feature-top{display:flex;align-items:center;justify-content:space-between;margin-bottom:1.05rem}
.aurelis-feature-number{font:600 .66rem/1 "DM Sans",sans-serif;letter-spacing:.12em;color:#8b8065}
.aurelis-feature-symbol{display:grid;place-items:center;width:30px;height:30px;border:1px solid rgba(105,123,103,.25);border-radius:50%;color:#657763;font-size:.92rem}
.aurelis-feature-card h4{font:600 1.55rem/1.05 "Cormorant Garamond",Georgia,serif!important;letter-spacing:-.01em!important;margin:0 0 .45rem!important;color:var(--au-ink)!important}
.aurelis-feature-card p{max-width:35ch;margin:0;color:var(--au-muted);font-size:.78rem;line-height:1.62}
.aurelis-feature-tag{display:inline-block;margin-top:.9rem;color:#657763;font:600 .59rem/1.3 "DM Sans",sans-serif;letter-spacing:.12em;text-transform:uppercase}
.aurelis-why-strip{display:grid;grid-template-columns:1fr 1fr;gap:1.2rem;align-items:center;margin:1.65rem 0 0;padding:1.1rem 1.3rem;border-left:2px solid #9e9270;background:rgba(231,231,218,.38)}
.aurelis-why-strip small{color:var(--au-accent-strong);font:600 .63rem/1.5 "DM Sans",sans-serif;letter-spacing:.16em}
.aurelis-why-strip h3{font:500 1.8rem/1.02 "Cormorant Garamond",Georgia,serif!important;margin:.25rem 0 0!important;color:var(--au-ink)!important}
.aurelis-why-strip p{max-width:55ch;margin:0;color:var(--au-muted);font-size:.8rem;line-height:1.7}
.aurelis-how-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.75rem;margin:.8rem 0 0}
.aurelis-how-step{display:grid;grid-template-columns:32px 1fr;gap:.65rem;padding:.85rem .8rem;border-top:1px solid rgba(91,102,82,.34);background:rgba(250,247,239,.43)}
.aurelis-how-index{font:500 1.15rem/1 "Cormorant Garamond",Georgia,serif;color:#8f876f}
.aurelis-how-step strong{display:block;color:var(--au-ink);font-size:.76rem;font-weight:700;margin:.03rem 0 .28rem}
.aurelis-how-step p{margin:0;color:var(--au-muted);font-size:.7rem;line-height:1.55}
.aurelis-landing-bottom{display:grid;grid-template-columns:1fr auto;align-items:center;gap:1.2rem;margin:2.1rem 0 0;padding:1.25rem 1.4rem;border:1px solid rgba(84,105,87,.24);background:linear-gradient(105deg,rgba(226,229,215,.52),rgba(250,247,239,.9))}
.aurelis-landing-bottom h3{font:500 1.8rem/1 "Cormorant Garamond",Georgia,serif!important;margin:0 0 .28rem!important;color:var(--au-ink)!important}
.aurelis-landing-bottom p{margin:0;color:var(--au-muted);font-size:.78rem;line-height:1.55}
.aurelis-landing-foot{display:flex;justify-content:space-between;gap:1rem;margin-top:1.25rem;color:var(--au-muted);font:600 .61rem/1.5 "DM Sans",sans-serif;letter-spacing:.13em;text-transform:uppercase}
.aurelis-workspace-brand{display:flex;align-items:center;gap:.7rem;margin:.15rem 0 .5rem}
.aurelis-brand-mark{position:relative;isolation:isolate;display:grid;place-items:center;flex:none;width:34px;height:34px;border:1px solid var(--au-line);background:#e7e7dc;color:#526657;font:600 1.25rem/1 "Cormorant Garamond",serif;transform-origin:center;backface-visibility:hidden;will-change:transform;transition:filter .2s ease,box-shadow .2s ease}
.aurelis-brand-mark::after{content:"";position:absolute;inset:-5px;border:1px solid rgba(172,143,91,.55);border-left-color:transparent;border-bottom-color:transparent;border-radius:50%;opacity:0;pointer-events:none;transform:rotate(-25deg)}
.aurelis-brand-mark.is-scrolling-up{animation:aurelis-brand-rotation 1.05s linear infinite;filter:drop-shadow(0 2px 7px rgba(172,143,91,.24))}
.aurelis-brand-mark.is-scrolling-up::after{opacity:1;animation:aurelis-brand-orbit 1.25s linear infinite}
.aurelis-brand-mark:hover{box-shadow:0 0 0 3px rgba(172,143,91,.12),0 5px 14px rgba(47,61,49,.12)}
@keyframes aurelis-brand-rotation{to{transform:rotate(360deg)}}
@keyframes aurelis-brand-orbit{to{transform:rotate(335deg)}}
.aurelis-workspace-brand strong{display:block;color:var(--au-ink);font:700 .8rem/1.2 "DM Sans",sans-serif;letter-spacing:.16em}
.aurelis-workspace-brand small{display:block;margin-top:.2rem;color:var(--au-muted);font:600 .56rem/1.2 "DM Sans",sans-serif;letter-spacing:.13em}
@keyframes aurelis-soft-arrive{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:translateY(0)}}
.stButton button[kind="primary"]{background:#52695a!important;border-color:#52695a!important;color:#fffdf7!important;letter-spacing:.04em!important}
.stButton button[kind="primary"]:hover{background:#405848!important;border-color:#405848!important}
@media(max-width:900px){.aurelis-feature-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.aurelis-how-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:640px){.aurelis-why-strip{grid-template-columns:1fr;gap:.4rem}.aurelis-landing-intro{grid-template-columns:1fr;gap:.7rem}.aurelis-landing-intro h2{font-size:2.65rem!important}.aurelis-landing-meta{gap:.65rem 1rem}.aurelis-feature-grid{grid-template-columns:1fr}.aurelis-feature-card{min-height:140px}.aurelis-section-heading{display:block}.aurelis-section-heading p{margin-top:.45rem}.aurelis-how-grid{grid-template-columns:1fr 1fr;gap:.45rem}.aurelis-landing-bottom{grid-template-columns:1fr}.aurelis-landing-foot{display:block}.aurelis-landing-foot span{display:block;margin-top:.25rem}.aurelis-workspace-brand small{font-size:.5rem}}
@media(prefers-reduced-motion:reduce){.aurelis-feature-card{animation:none!important;transition:none!important}.aurelis-feature-card:hover{transform:none}}


/* AURELIS / full-viewport editorial layout */
.main,
[data-testid="stMain"],
[data-testid="stAppViewContainer"] {
  width:100%!important;
  max-width:none!important;
}
.main .block-container,
[data-testid="stMainBlockContainer"],
[data-testid="stAppViewBlockContainer"] {
  width:100%!important;
  max-width:none!important;
  box-sizing:border-box!important;
  margin:0 auto!important;
  padding:.62rem clamp(1rem,2.1vw,2.3rem) 4rem!important;
}
[data-testid="stHeader"] {
  height:1.8rem!important;
  background:transparent!important;
  box-shadow:none!important;
}
[data-testid="stToolbar"] {top:.2rem!important;right:.9rem!important}
.main .block-container > div[data-testid="stVerticalBlock"] {gap:.72rem!important}
html {scroll-padding-top:88px}
.main .block-container h1 {
  font-family:"Cormorant Garamond",Georgia,serif!important;
  font-size:clamp(3.2rem,5vw,4.8rem)!important;
  font-weight:600!important;
  line-height:.88!important;
  letter-spacing:-.045em!important;
  margin:.3rem 0 .2rem!important;
}
.aurelis-overline {
  display:flex;align-items:center;gap:.7rem;
  color:var(--au-accent-strong);
  font:600 .66rem/1.4 "DM Sans",sans-serif;
  letter-spacing:.18em;text-transform:uppercase;
}
.aurelis-overline:before {content:"";width:30px;height:1px;background:#a39169}
.aurelis-workspace-brand {
  display:flex;align-items:center;gap:.85rem;
  margin:0 0 .65rem;padding:.38rem 0 .85rem;
  border-bottom:1px solid var(--au-line);
}
.aurelis-brand-mark {
  width:42px;height:42px;border-radius:50%;
  border:1px solid rgba(130,117,82,.35);
  background:radial-gradient(circle at 35% 28%,#fbf8ef,#e6e1d2 75%);
  color:#536755;overflow:visible;
  box-shadow:inset 0 0 0 3px rgba(255,255,255,.42),0 4px 12px rgba(65,65,48,.07);
}
.aurelis-brand-image {
  display:block;width:100%;height:100%;padding:2px;
  object-fit:contain;border-radius:50%;pointer-events:none;
}
.aurelis-workspace-brand strong {font-size:.82rem;letter-spacing:.19em}
.aurelis-workspace-brand small {letter-spacing:.15em}

/* The workspace return control has its own high-contrast, intentional treatment. */
.st-key-aurelis_back_to_overview button {
  width:100%!important;min-height:46px!important;
  display:flex!important;align-items:center!important;justify-content:center!important;
  border:1px solid rgba(65,85,67,.45)!important;border-radius:6px!important;
  background:linear-gradient(135deg,#657a65,#465d4d)!important;
  color:#fffdf6!important;
  box-shadow:inset 0 1px 0 rgba(255,255,255,.22),0 7px 18px rgba(58,75,58,.13)!important;
  font:600 .76rem/1.2 "DM Sans",sans-serif!important;
  letter-spacing:.045em!important;
  transition:transform .22s ease,box-shadow .22s ease,filter .22s ease!important;
}
.st-key-aurelis_back_to_overview button * {color:#fffdf6!important}
.st-key-aurelis_back_to_overview button:hover {
  transform:translateY(-2px)!important;
  filter:brightness(1.08);
  box-shadow:inset 0 1px 0 rgba(255,255,255,.28),0 12px 24px rgba(58,75,58,.2)!important;
}
.st-key-aurelis_enter_workspace {display:flex!important;justify-content:center!important}
.st-key-aurelis_enter_workspace button {
  width:min(100%,350px)!important;min-height:54px!important;
  border-radius:6px!important;
  box-shadow:0 10px 24px rgba(65,85,67,.17),inset 0 1px 0 rgba(255,255,255,.22)!important;
  letter-spacing:.08em!important;
}
.stButton button,.stDownloadButton button,[data-testid="stPopover"] button {
  min-height:42px;
  border:1px solid rgba(110,113,91,.27)!important;
  border-radius:6px!important;
  background:linear-gradient(145deg,var(--au-surface-2),var(--au-surface))!important;
  color:var(--au-ink)!important;
  font:600 .76rem/1.25 "DM Sans",sans-serif!important;
  letter-spacing:.025em;
  box-shadow:0 3px 10px rgba(71,65,47,.045);
  transition:transform .2s ease,box-shadow .2s ease,border-color .2s ease,filter .2s ease!important;
}
.stButton button p,.stDownloadButton button p {color:inherit!important}
.stButton button:hover,.stDownloadButton button:hover {
  transform:translateY(-2px);
  border-color:rgba(110,125,91,.55)!important;
  box-shadow:0 10px 22px rgba(57,68,51,.12)!important;
}
.stButton button[kind="primary"] {
  background:linear-gradient(120deg,#657b64,#435b4b)!important;
  border-color:#536b55!important;color:#fffdf7!important;
}
.stButton button[kind="primary"] * {color:#fffdf7!important}
.stButton button[kind="primary"]:hover {filter:brightness(1.08)}
.stButton button:focus-visible,.stDownloadButton button:focus-visible,
.aurelis-topnav a:focus-visible,.aurelis-topnav button:focus-visible {
  outline:3px solid #9e956f!important;outline-offset:3px!important;
}

/* Numbered editorial navigation with clear active, hover and keyboard states. */
.aurelis-topnav {
  position:sticky;top:.45rem;z-index:99;
  counter-reset:aurelis-nav;
  display:flex;align-items:center;gap:.28rem;
  margin:.45rem 0 1.1rem;padding:.48rem;
  border:1px solid rgba(113,113,88,.23)!important;
  border-radius:8px!important;
  background:rgba(250,247,238,.94)!important;
  backdrop-filter:blur(18px);
  box-shadow:0 9px 25px rgba(62,61,45,.075);
}
.aurelis-topnav a {
  position:relative;display:inline-flex;align-items:center;gap:.42rem;
  padding:.66rem .78rem!important;border:1px solid transparent!important;
  border-radius:5px!important;color:var(--au-ink)!important;
  font-size:.73rem!important;font-weight:650!important;letter-spacing:.025em;
  transition:transform .2s ease,background .2s ease,border-color .2s ease!important;
}
.aurelis-topnav a:before {
  counter-increment:aurelis-nav;content:counter(aurelis-nav,decimal-leading-zero);
  color:#9a8965;font:600 .58rem/1 "DM Sans",sans-serif;letter-spacing:.04em;
}
.aurelis-topnav a:after {
  position:absolute;left:.78rem;right:.78rem;bottom:.25rem;
  width:auto!important;height:1px!important;
  background:linear-gradient(90deg,#8c967e,#b19b70)!important;
  transform:scaleX(0);transform-origin:left;transition:transform .22s ease;
}
.aurelis-topnav a:hover,.aurelis-topnav a[aria-current="location"] {
  color:#435a49!important;background:rgba(139,151,124,.13)!important;
  border-color:rgba(106,126,99,.22)!important;transform:translateY(-1px);
}
.aurelis-topnav a:hover:after,.aurelis-topnav a[aria-current="location"]:after {transform:scaleX(1)}
.aurelis-topnav .aurelis-command-trigger {
  margin-left:auto!important;padding:.68rem .92rem!important;
  border:1px solid rgba(72,94,75,.35)!important;border-radius:5px!important;
  background:linear-gradient(135deg,#657a65,#465d4d)!important;
  color:#fffdf6!important;font-size:.7rem!important;letter-spacing:.04em;
}
.aurelis-topnav .aurelis-command-trigger:hover {transform:translateY(-2px);box-shadow:0 8px 18px rgba(58,75,58,.18)}
.aurelis-topnav .aurelis-command-trigger:before {content:none}

/* Feature cards feel like research catalogue plates, not generic dashboard tiles. */
.aurelis-feature-card {
  border-radius:5px;
  background:linear-gradient(145deg,rgba(255,253,247,.94),rgba(235,231,218,.78));
  box-shadow:0 8px 24px rgba(72,65,48,.045),inset 0 1px 0 rgba(255,255,255,.82);
  transition:transform .32s cubic-bezier(.2,.7,.2,1),box-shadow .32s ease,border-color .32s ease;
}
.aurelis-feature-card:before {
  content:"";position:absolute;top:0;left:0;right:0;height:2px;
  background:linear-gradient(90deg,#657b64,#b49c70,transparent 85%);
  transform:scaleX(.14);transform-origin:left;transition:transform .32s ease;
}
.aurelis-feature-card:hover {
  transform:translateY(-5px)!important;
  border-color:rgba(101,123,100,.42);
  box-shadow:0 18px 34px rgba(72,65,48,.105),inset 0 1px 0 rgba(255,255,255,.9);
}
.aurelis-feature-card:hover:before {transform:scaleX(1)}
.aurelis-feature-symbol {transition:transform .3s ease,background .3s ease,color .3s ease}
.aurelis-feature-card:hover .aurelis-feature-symbol {
  transform:rotate(-9deg) scale(1.08);background:rgba(139,151,124,.13);color:#435a49;
}
.aurelis-section-heading {margin-top:2rem}
.aurelis-landing-meta {gap:clamp(.7rem,1.8vw,1.6rem)}
.aurelis-how-step {transition:transform .22s ease,border-color .22s ease,background .22s ease}
.aurelis-how-step:hover {transform:translateY(-2px);border-color:#9b9474;background:rgba(250,247,239,.82)}
@media(max-width:950px) {
  .main .block-container,[data-testid="stMainBlockContainer"],[data-testid="stAppViewBlockContainer"] {
    padding-left:1.2rem!important;padding-right:1.2rem!important;
  }
  .aurelis-topnav {top:.35rem}
}
@media(max-width:640px) {
  .main .block-container,[data-testid="stMainBlockContainer"],[data-testid="stAppViewBlockContainer"] {
    padding:.5rem .72rem 3rem!important;
  }
  .aurelis-workspace-brand {gap:.55rem;padding-bottom:.65rem}
  .aurelis-brand-mark {width:36px;height:36px}
  .aurelis-topnav {gap:.12rem;padding:.35rem;border-radius:6px!important}
  .aurelis-topnav a {gap:.25rem;padding:.58rem .56rem!important;font-size:.68rem!important}
  .aurelis-topnav a:before {font-size:.52rem}
  .aurelis-topnav .aurelis-command-trigger {padding:.58rem .68rem!important;font-size:.65rem!important}
  .st-key-aurelis_back_to_overview button {min-height:42px!important}
}
@media(prefers-reduced-motion:reduce) {
  .stButton button,.stDownloadButton button,.aurelis-topnav a,
  .aurelis-feature-card,.aurelis-feature-symbol,.aurelis-how-step {
    transition:none!important;animation:none!important;transform:none!important;
  }
}

/* Separate page navigation */
.aurelis-nav-kicker {
  color:var(--au-accent-strong);font:600 .62rem/1.4 "DM Sans",sans-serif;
  letter-spacing:.18em;text-transform:uppercase;margin:.15rem 0 .38rem;
}
div[class*="st-key-aurelis_nav_"] button {
  min-height:44px!important;padding:.45rem .3rem!important;
  border-radius:5px!important;font-size:clamp(.62rem,.78vw,.77rem)!important;
  letter-spacing:.015em!important;white-space:normal!important;
  border:1px solid rgba(105,119,96,.3)!important;
  transition:transform .2s ease,box-shadow .2s ease,background .2s ease!important;
}
div[class*="st-key-aurelis_nav_"] button:hover {
  transform:translateY(-2px)!important;
  box-shadow:0 8px 18px rgba(62,74,53,.12)!important;
}
div[class*="st-key-aurelis_nav_"] button[kind="primary"] {
  background:linear-gradient(125deg,#647a63,#435a49)!important;
  border-color:#536b55!important;color:#fffdf6!important;
  box-shadow:0 7px 18px rgba(58,75,58,.15)!important;
}
div[class*="st-key-aurelis_nav_"] button[kind="primary"] * {color:#fffdf6!important}
div[class*="st-key-aurelis_home_open_"] button {
  width:100%;min-height:42px!important;border-radius:5px!important;
  background:linear-gradient(135deg,#647a63,#465d4c)!important;
  border:1px solid #536b55!important;color:#fffdf6!important;
  letter-spacing:.045em!important;
}
div[class*="st-key-aurelis_home_open_"] button * {color:#fffdf6!important}
div[class*="st-key-aurelis_home_open_"] button:hover {
  transform:translateY(-2px);box-shadow:0 10px 22px rgba(58,75,58,.18)!important;
}
.aurelis-launch-card {min-height:190px!important;margin:.3rem 0 .5rem}
@media(max-width:850px) {
  div[class*="st-key-aurelis_nav_"] button {min-height:50px!important;font-size:.66rem!important}
}
@media(max-width:640px) {
  div[class*="st-key-aurelis_nav_"] button {min-height:54px!important;padding:.3rem .15rem!important;font-size:.58rem!important}
  .aurelis-launch-card {min-height:165px!important}
}

/* Seven-tab navigation: Home plus six independent feature routes. */
div[class*="st-key-aurelis_nav_"] button {
  min-height:45px!important;padding:.36rem .18rem!important;
  font-size:clamp(.58rem,.72vw,.75rem)!important;letter-spacing:0!important;
}
@media(max-width:1100px) {
  div[class*="st-key-aurelis_nav_"] button {font-size:.62rem!important}
}
@media(max-width:640px) {
  div[class*="st-key-aurelis_nav_"] button {min-height:58px!important;font-size:.53rem!important;line-height:1.15!important}
}
</style>
"""


_BRAND_SCROLL_SCRIPT = r"""
<!doctype html><html><head><style>html,body{margin:0;padding:0;overflow:hidden}</style></head><body>
<script>
(function () {
  var doc;
  try { doc = window.parent.document; } catch (e) { return; }
  if (!doc || !doc.body || doc.body.dataset.aurelisBrandScroll) return;

  var view = doc.defaultView;
  var lastScrollTop = view.scrollY || doc.documentElement.scrollTop || 0;
  var stopTimer = null;
  var reducedMotion = view.matchMedia &&
    view.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function setBrandSpin(active) {
    doc.querySelectorAll(".aurelis-brand-mark").forEach(function (mark) {
      mark.classList.toggle("is-scrolling-up", Boolean(active) && !reducedMotion);
    });
  }

  doc.addEventListener("scroll", function () {
    var currentScrollTop = view.scrollY || doc.documentElement.scrollTop || 0;
    var delta = currentScrollTop - lastScrollTop;
    if (Math.abs(delta) <= 0.75) return;

    lastScrollTop = currentScrollTop;
    var movingUp = delta < 0;
    if (stopTimer !== null) {
      view.clearTimeout(stopTimer);
      stopTimer = null;
    }
    setBrandSpin(movingUp);
    if (movingUp && !reducedMotion) {
      stopTimer = view.setTimeout(function () {
        setBrandSpin(false);
        stopTimer = null;
      }, 420);
    }
  }, { passive: true });

  doc.body.dataset.aurelisBrandScroll = "1";
})();
</script></body></html>
"""


_INTERACTION_SCRIPT = r"""
<!doctype html><html><head><style>html,body{margin:0;padding:0;overflow:hidden}</style></head><body>
<script>
(function () {
  function installAurelisInteractions() {
    var doc;
    try { doc = window.parent.document; } catch (e) { return; }
    if (!doc || !doc.body) return;
    function preferredScrollBehavior() {
      return doc.defaultView.matchMedia && doc.defaultView.matchMedia("(prefers-reduced-motion: reduce)").matches
        ? "auto" : "smooth";
    }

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
      topButton.addEventListener("click", function () { doc.defaultView.scrollTo({top:0,behavior:preferredScrollBehavior()}); });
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
      overlay.innerHTML = '<div id="aurelis-command-panel" role="dialog" aria-modal="true" aria-label="Quick navigation"><div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:.65rem"><strong>Quick navigation</strong><button type="button" id="aurelis-command-close" aria-label="Close" style="border:0;background:transparent;font-size:1.25rem;cursor:pointer">×</button></div><input id="aurelis-command-search" type="search" aria-label="Search workspace sections" placeholder="Search a section…" autocomplete="off"><div id="aurelis-command-items"></div><div style="font-size:.72rem;opacity:.65;margin-top:.6rem">Press Esc to close · Ctrl/⌘ K to open</div></div>';
      doc.body.appendChild(overlay);
    }
    if (!doc.getElementById("aurelis-image-overlay")) {
      var imageOverlay = doc.createElement("div");
      imageOverlay.id = "aurelis-image-overlay";
      imageOverlay.innerHTML = '<div id="aurelis-image-panel" role="dialog" aria-modal="true" aria-label="Image viewer"><div id="aurelis-image-tools"><strong>Image viewer</strong><span><button id="aurelis-zoom-out" type="button" aria-label="Zoom out">−</button> <button id="aurelis-zoom-in" type="button" aria-label="Zoom in">+</button> <button id="aurelis-zoom-reset" type="button" aria-label="Reset zoom">Reset</button> <button id="aurelis-image-close" type="button" aria-label="Close image viewer">Close</button></span></div><div id="aurelis-image-stage" tabindex="0" aria-label="Image pan and zoom area"><img id="aurelis-viewer-image" alt="Expanded research image"></div><small style="opacity:.65">Scroll to zoom · drag to pan</small></div>';
      doc.body.appendChild(imageOverlay);
    }

    var commandReturnFocus = null;
    var imageReturnFocus = null;
    function installFocusTrap(panel) {
      if (!panel || panel.dataset.focusTrap) return;
      panel.addEventListener("keydown", function (event) {
        if (event.key !== "Tab") return;
        var focusable = Array.prototype.slice.call(panel.querySelectorAll(
          'a[href],button:not([disabled]),input:not([disabled]),select:not([disabled]),textarea:not([disabled]),[tabindex]:not([tabindex="-1"])'
        )).filter(function (element) { return element.offsetParent !== null; });
        if (!focusable.length) return;
        var first = focusable[0], last = focusable[focusable.length - 1];
        if (event.shiftKey && doc.activeElement === first) {
          event.preventDefault(); last.focus();
        } else if (!event.shiftKey && doc.activeElement === last) {
          event.preventDefault(); first.focus();
        }
      });
      panel.dataset.focusTrap = "1";
    }
    installFocusTrap(doc.getElementById("aurelis-command-panel"));
    installFocusTrap(doc.getElementById("aurelis-image-panel"));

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
          if (target) target.scrollIntoView({behavior:preferredScrollBehavior(),block:"start"});
          closeCommand();
        });
        list.appendChild(button);
      });
      list.dataset.ready = "1";
    }

    function closeCommand() {
      var overlay = doc.getElementById("aurelis-command-overlay");
      if (overlay) overlay.classList.remove("is-open");
      if (commandReturnFocus && doc.contains(commandReturnFocus)) commandReturnFocus.focus();
      commandReturnFocus = null;
    }
    function openCommand() {
      commandReturnFocus = doc.activeElement;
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
      close.addEventListener("click", closeCommand);
      close.dataset.ready = "1";
    }
    var commandOverlay = doc.getElementById("aurelis-command-overlay");
    if (commandOverlay && !commandOverlay.dataset.ready) {
      commandOverlay.addEventListener("click", function (event) { if (event.target === commandOverlay) closeCommand(); });
      commandOverlay.dataset.ready = "1";
    }
    var search = doc.getElementById("aurelis-command-search");
    if (search && !search.dataset.ready) { search.addEventListener("input", function () { filterCommands(search.value); }); search.dataset.ready = "1"; }

    if (!doc.body.dataset.aurelisKeys) {
      doc.addEventListener("keydown", function (event) {
        if ((event.ctrlKey || event.metaKey) && String(event.key).toLowerCase() === "k") { event.preventDefault(); openCommand(); }
        if (event.key === "Escape") {
          closeCommand();
          closeImageViewer();
        }
      });
      doc.body.dataset.aurelisKeys = "1";
    }

    function closeImageViewer() {
      var overlay = doc.getElementById("aurelis-image-overlay");
      if (overlay) overlay.classList.remove("is-open");
      if (imageReturnFocus && doc.contains(imageReturnFocus)) imageReturnFocus.focus();
      imageReturnFocus = null;
    }
    function openImageViewer(img) {
      imageReturnFocus = img;
      var large = doc.getElementById("aurelis-viewer-image");
      large.src = img.src;
      large.alt = img.alt || "Expanded research image";
      doc.getElementById("aurelis-image-overlay").classList.add("is-open");
      doc.getElementById("aurelis-zoom-reset").click();
      doc.getElementById("aurelis-image-close").focus();
    }

    var imageClose = doc.getElementById("aurelis-image-close");
    if (imageClose && !imageClose.dataset.ready) {
      imageClose.addEventListener("click", closeImageViewer);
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
      imageOverlayEl.addEventListener("click",function(e){if(e.target===imageOverlayEl)closeImageViewer();});
      imageOverlayEl.dataset.ready="1";
    }
    doc.querySelectorAll('[data-testid="stImage"] img').forEach(function (img) {
      if (img.dataset.aurelisZoomReady) return;
      img.tabIndex = 0;
      img.setAttribute("role", "button");
      img.setAttribute("aria-label", "Open image in zoom viewer");
      img.addEventListener("click", function () { openImageViewer(img); });
      img.addEventListener("keydown", function (event) {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault(); openImageViewer(img);
        }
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
  if (!doc.body.dataset.aurelisMagnetic) {
    doc.addEventListener("pointermove", function(event) {
      var target = event.target && event.target.closest
        ? event.target.closest(".stButton button,.stDownloadButton button,.aurelis-overview-card,.aurelis-side-link,.aurelis-topnav a,[data-testid='stMetric']")
        : null;
      if (!target) return;
      var rect = target.getBoundingClientRect();
      target.style.setProperty("--mx", (event.clientX - rect.left) + "px");
      target.style.setProperty("--my", (event.clientY - rect.top) + "px");
    }, {passive:true});
    doc.body.dataset.aurelisMagnetic = "1";
  }
  installAurelisInteractions();
  var tries = 0;
  var timer = setInterval(function(){installAurelisInteractions();tries+=1;if(tries>12)clearInterval(timer);},650);
})();
</script></body></html>
"""


_THREE_HERO = r'''
<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@400;500;600;700&family=DM+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600;700&display=swap');
:root{color-scheme:light dark}*{box-sizing:border-box}html,body{margin:0;width:100%;height:100%;overflow:hidden;background:transparent;font-family:"Space Grotesk",Inter,"Segoe UI",sans-serif}
.hero-frame{position:relative;width:100%;height:466px;overflow:hidden;border:1px solid rgba(83,86,69,.17);border-radius:14px;background:linear-gradient(112deg,#f7f3e9 0%,#eeeadf 52%,#e7e7dc 100%);isolation:isolate;box-shadow:0 20px 52px rgba(66,59,43,.085)}
.hero-frame:before{content:"";position:absolute;inset:0;z-index:0;background:radial-gradient(circle at 76% 42%,rgba(255,255,255,.95),transparent 34%),linear-gradient(90deg,rgba(255,255,255,.5),transparent 68%);pointer-events:none}
.hero-grid{position:absolute;inset:0;z-index:0;opacity:.14;background-image:linear-gradient(rgba(94,101,80,.12) 1px,transparent 1px),linear-gradient(90deg,rgba(94,101,80,.12) 1px,transparent 1px);background-size:48px 48px;mask-image:linear-gradient(90deg,black,transparent 90%)}
.hero-glow{position:absolute;width:480px;height:480px;right:5%;top:2%;z-index:0;border-radius:50%;background:radial-gradient(circle,rgba(255,255,255,.92),rgba(190,198,204,.14) 50%,transparent 72%);filter:blur(3px);pointer-events:none}
#hero-canvas{position:absolute;inset:0;width:100%;height:100%;display:block;z-index:4;outline:none;touch-action:pan-y;pointer-events:none}
.hero-copy{position:absolute;z-index:2;left:5.5%;top:13%;width:min(58%,690px);pointer-events:none;transform:translate3d(var(--copy-x,0),var(--copy-y,0),0);transition:transform .18s ease-out}
.hero-kicker{display:flex;align-items:center;gap:12px;margin-bottom:24px;color:#69735f;font:600 9px/1.2 "IBM Plex Mono",monospace;letter-spacing:.19em;text-transform:uppercase}
.hero-kicker:before{content:"";width:28px;height:1px;background:#7d878e}
.hero-title{margin:0;color:#292e28;font:600 clamp(3.5rem,7.4vw,6.8rem)/.82 "Cormorant Garamond",Georgia,serif;letter-spacing:-.055em;text-transform:uppercase;max-width:8ch}
.hero-title span{color:#7d8a73}.hero-lead{max-width:355px;margin:23px 0 0;color:#686f62;font:400 13px/1.8 "DM Sans",sans-serif}
.hero-actions{display:flex;align-items:center;gap:15px;margin-top:25px;pointer-events:auto}
.hero-cta{display:inline-flex;align-items:center;gap:19px;padding:13px 17px;border:1px solid #536a59;border-radius:3px;background:#536a59;color:#fbf8f0;font:600 10px/1.2 "DM Sans",sans-serif;letter-spacing:.08em;cursor:pointer;transition:transform .2s ease,background .2s ease,box-shadow .2s ease}
.hero-cta:hover{transform:translateY(-2px);background:#405848;box-shadow:0 10px 24px rgba(58,74,58,.16)}.hero-cta span{font-size:15px}
.hero-hint{color:#707a81;font:600 9px/1.4 "IBM Plex Mono",monospace;letter-spacing:.12em;text-transform:uppercase}
.hero-wordmark{position:absolute;z-index:1;left:3.2%;bottom:2.5%;color:rgba(41,49,55,.065);font-size:clamp(4.1rem,12.4vw,12rem);font-weight:900;letter-spacing:-.105em;line-height:.8;white-space:nowrap;pointer-events:none;transform:translate3d(var(--word-x,0),var(--word-y,0),0)}
.hero-index{position:absolute;z-index:5;right:3.2%;top:6%;color:#626d74;font:600 9px/1.4 "IBM Plex Mono",monospace;letter-spacing:.16em;text-align:right;pointer-events:none}
.hero-index strong{display:block;margin-top:7px;color:#252d32;font-size:17px;font-weight:500;letter-spacing:-.03em}
.hero-foot{position:absolute;z-index:5;right:3.2%;bottom:5%;color:#7b858c;font:600 9px/1.5 "IBM Plex Mono",monospace;letter-spacing:.14em;text-align:right;pointer-events:none}
.hero-cursor{position:absolute;z-index:1;inset:0;pointer-events:none;background:radial-gradient(260px circle at var(--mx,76%) var(--my,42%),rgba(255,255,255,.75),transparent 75%)}
.hero-fallback{position:absolute;right:8%;top:15%;width:35%;height:70%;border:14px solid #aab2b8;border-radius:48%;box-shadow:inset 0 0 0 9px #e3e7e9,0 25px 50px rgba(31,39,45,.16);opacity:.35}

.hero-frame.is-dark{border-color:rgba(225,232,236,.14);background:linear-gradient(112deg,#111619 0%,#1c2328 54%,#242c32 100%)}
.hero-frame.is-dark:before{background:radial-gradient(circle at 76% 42%,rgba(139,151,159,.2),transparent 37%),linear-gradient(90deg,rgba(12,16,19,.55),transparent 68%)}
.hero-frame.is-dark .hero-grid{opacity:.16;background-image:linear-gradient(rgba(220,228,232,.16) 1px,transparent 1px),linear-gradient(90deg,rgba(220,228,232,.16) 1px,transparent 1px)}
.hero-frame.is-dark .hero-title{color:#f2f4f5}
.hero-frame.is-dark .hero-title span{color:#929da5}
.hero-frame.is-dark .hero-kicker,.hero-frame.is-dark .hero-lead,.hero-frame.is-dark .hero-hint{color:#b4bec4}
.hero-frame.is-dark .hero-wordmark{color:rgba(235,240,243,.055)}
.hero-frame.is-dark .hero-index,.hero-frame.is-dark .hero-foot{color:#a0abb2}
.hero-frame.is-dark .hero-index strong{color:#eef1f3}
.hero-frame.is-dark .hero-cta{border-color:#e2e7ea;background:#e2e7ea;color:#151b1f}
.hero-frame.is-dark .hero-cta:hover{background:#fff}
.hero-fallback:after{content:"";position:absolute;left:45%;top:75%;width:150%;height:16px;border-radius:8px;background:#aab2b8;transform:rotate(-8deg)}
@media(max-width:760px){.hero-frame{height:466px;border-radius:18px}.hero-copy{left:6%;top:10%;width:82%}.hero-kicker{margin-bottom:18px;font-size:9px}.hero-title{font-size:clamp(3.1rem,14vw,5.8rem);max-width:7ch}.hero-lead{font-size:12px;max-width:270px;margin-top:17px}.hero-actions{margin-top:17px}.hero-index{top:auto;bottom:15%;right:5%;font-size:8px}.hero-foot{display:none}.hero-wordmark{left:4%;bottom:5%;font-size:clamp(4.2rem,17vw,7rem)}#hero-canvas{opacity:.9}}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{scroll-behavior:auto!important;transition:none!important;animation:none!important}}
</style>
<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"}}</script>
</head><body>
<section class="hero-frame" id="aurelis-hero"><div class="hero-grid"></div><div class="hero-glow"></div><div class="hero-cursor"></div>
<div class="hero-copy" id="hero-copy"><div class="hero-kicker">AURELIS &nbsp; / &nbsp; MEDICAL IMAGE RESEARCH</div>
<h1 class="hero-title">IMAGE<br>INTELLIGENCE<span>.</span></h1>
<p class="hero-lead">A precision-built research workspace for exploring medical imaging, visual explanations and reproducible analysis.</p>
<div class="hero-actions"><button class="hero-cta" id="hero-explore" type="button">EXPLORE CAPABILITIES <span>↘</span></button><span class="hero-hint">SCROLL TO DECONSTRUCT</span></div></div>
<div class="hero-wordmark" id="hero-wordmark">AURELIS</div><div class="hero-index">RESEARCH CONSOLE<strong>01 / 06</strong></div><div class="hero-foot">XRAY SYSTEMS<br>FORM / FUNCTION / LIGHT</div>
<div class="hero-fallback" id="hero-fallback"></div><canvas id="hero-canvas" aria-label="Interactive three-dimensional radiology equipment study" role="img"></canvas></section>
<script type="module">
import * as THREE from "three";
import {RGBELoader} from "three/addons/loaders/RGBELoader.js";
import {RoomEnvironment} from "three/addons/environments/RoomEnvironment.js";
const frame=document.getElementById("aurelis-hero"),canvas=document.getElementById("hero-canvas"),fallback=document.getElementById("hero-fallback");
try{const app=window.parent.document.querySelector(".stApp");const bg=app?window.parent.getComputedStyle(app).getPropertyValue("--au-bg").trim():"";if(bg==="#111315")frame.classList.add("is-dark");}catch(e){}

const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));let renderer,scene,camera,animationId,resizeObserver;
try{
renderer=new THREE.WebGLRenderer({canvas,alpha:true,antialias:true,powerPreference:"high-performance"});
renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,1.7));renderer.setSize(frame.clientWidth,frame.clientHeight,false);
renderer.outputColorSpace=THREE.SRGBColorSpace;renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=1.12;
scene=new THREE.Scene();camera=new THREE.PerspectiveCamera(34,frame.clientWidth/frame.clientHeight,.1,100);camera.position.set(0,.35,8.4);camera.lookAt(.85,0,0);
const pmrem=new THREE.PMREMGenerator(renderer);const room=new RoomEnvironment();scene.environment=pmrem.fromScene(room).texture;room.dispose();
new RGBELoader().load("https://threejs.org/examples/textures/equirectangular/royal_esplanade_1k.hdr",texture=>{texture.mapping=THREE.EquirectangularReflectionMapping;scene.environment=pmrem.fromEquirectangular(texture).texture;texture.dispose();},undefined,()=>{});
scene.add(new THREE.HemisphereLight(0xf7f9fb,0x5c646b,1.15));
const key=new THREE.DirectionalLight(0xffffff,3.2);key.position.set(-3,5,7);scene.add(key);
const rim=new THREE.DirectionalLight(0xcbd5dc,2.6);rim.position.set(5,2,-4);scene.add(rim);
const low=new THREE.DirectionalLight(0xffffff,1.1);low.position.set(0,-4,5);scene.add(low);
const brushed=new THREE.MeshPhysicalMaterial({color:0xb3a98e,metalness:.88,roughness:.22,clearcoat:.8,clearcoatRoughness:.16,envMapIntensity:1.7});
const chrome=new THREE.MeshPhysicalMaterial({color:0xe7dfcc,metalness:.94,roughness:.12,clearcoat:1,envMapIntensity:2});
const graphite=new THREE.MeshPhysicalMaterial({color:0x37443b,metalness:.78,roughness:.28,clearcoat:.5,envMapIntensity:1.4});
const ceramic=new THREE.MeshPhysicalMaterial({color:0xe8e4d8,metalness:.24,roughness:.3,clearcoat:.9,envMapIntensity:1.2});
const glass=new THREE.MeshPhysicalMaterial({color:0x68776c,metalness:.62,roughness:.16,transmission:.08,transparent:true,opacity:.94,envMapIntensity:1.6});
const emissive=new THREE.MeshStandardMaterial({color:0xe9f0f3,emissive:0xe9f0f3,emissiveIntensity:1.8,metalness:.4,roughness:.22});
const equipment=new THREE.Group();equipment.position.set(1.35,0,0);scene.add(equipment);
const gantry=new THREE.Group();equipment.add(gantry);
gantry.add(new THREE.Mesh(new THREE.TorusGeometry(1.22,.19,28,128),brushed));
const frontTrim=new THREE.Mesh(new THREE.TorusGeometry(1.205,.036,18,128),chrome);frontTrim.position.z=.16;gantry.add(frontTrim);
const innerTrim=new THREE.Mesh(new THREE.TorusGeometry(.99,.052,20,128),graphite);innerTrim.position.z=.02;gantry.add(innerTrim);
const bore=new THREE.Mesh(new THREE.CylinderGeometry(1.01,1.01,.35,96,1,true),glass);bore.rotation.x=Math.PI/2;gantry.add(bore);
const rearTrim=new THREE.Mesh(new THREE.TorusGeometry(1.19,.025,16,128),chrome);rearTrim.position.z=-.19;gantry.add(rearTrim);
const crown=new THREE.Mesh(new THREE.BoxGeometry(.62,.17,.52),graphite);crown.position.set(0,1.2,0);gantry.add(crown);
for(const x of [-1.2,1.2]){const housing=new THREE.Mesh(new THREE.BoxGeometry(.25,.5,.48),graphite);housing.position.set(x,.02,0);gantry.add(housing);}
for(let i=0;i<12;i++){const a=i/12*Math.PI*2,pin=new THREE.Mesh(new THREE.SphereGeometry(.025,12,12),i%3===0?emissive:chrome);pin.position.set(Math.cos(a)*1.215,Math.sin(a)*1.215,.225);gantry.add(pin);}
const table=new THREE.Group();equipment.add(table);
const top=new THREE.Mesh(new THREE.BoxGeometry(.84,.105,2.65),ceramic);top.position.set(0,-1.13,1.12);table.add(top);
const rail=new THREE.Mesh(new THREE.BoxGeometry(.72,.09,2.38),graphite);rail.position.set(0,-1.23,1.05);table.add(rail);
const pedestal=new THREE.Mesh(new THREE.BoxGeometry(.52,.62,.58),brushed);pedestal.position.set(0,-1.56,.1);table.add(pedestal);
const foot=new THREE.Mesh(new THREE.BoxGeometry(.9,.1,.72),graphite);foot.position.set(0,-1.88,.1);table.add(foot);
const cassette=new THREE.Group();equipment.add(cassette);
cassette.add(new THREE.Mesh(new THREE.BoxGeometry(.62,.88,.085),graphite));
cassette.add(new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(.64,.9,.09)),chrome));
const film=new THREE.Mesh(new THREE.PlaneGeometry(.48,.68),new THREE.MeshBasicMaterial({color:0xc3cbd0,transparent:true,opacity:.34}));film.position.z=.048;cassette.add(film);
for(let i=0;i<5;i++){const line=new THREE.Mesh(new THREE.BoxGeometry(.34,.012,.008),chrome);line.position.set(0,.23-i*.11,.056);cassette.add(line);}
cassette.position.set(.95,1.42,.36);cassette.rotation.set(.12,-.16,-.24);
const stethoscope=new THREE.Group();equipment.add(stethoscope);
const rubber=new THREE.MeshPhysicalMaterial({color:0x30383e,metalness:.46,roughness:.32,clearcoat:.7});
const path=new THREE.CatmullRomCurve3([new THREE.Vector3(-.36,.48,0),new THREE.Vector3(-.57,.78,0),new THREE.Vector3(-.92,.82,0),new THREE.Vector3(-1.12,.56,0),new THREE.Vector3(-1.06,.08,0),new THREE.Vector3(-.82,-.25,0),new THREE.Vector3(-.34,-.37,0),new THREE.Vector3(.02,-.17,0)]);
stethoscope.add(new THREE.Mesh(new THREE.TubeGeometry(path,88,.035,12,false),rubber));
const arm=new THREE.Mesh(new THREE.CylinderGeometry(.025,.025,.33,16),chrome);arm.position.set(-.38,.58,.02);arm.rotation.z=-.4;stethoscope.add(arm);
const armB=arm.clone();armB.position.x=-.6;armB.rotation.z=.4;stethoscope.add(armB);
const ear=new THREE.Mesh(new THREE.SphereGeometry(.075,20,16),graphite);ear.position.set(-.25,.72,.02);stethoscope.add(ear);
const earB=ear.clone();earB.position.x=-.73;stethoscope.add(earB);
const chest=new THREE.Group(),disc=new THREE.Mesh(new THREE.CylinderGeometry(.18,.18,.09,48),chrome);disc.rotation.x=Math.PI/2;chest.add(disc);
const center=new THREE.Mesh(new THREE.CylinderGeometry(.115,.115,.095,48),graphite);center.rotation.x=Math.PI/2;center.position.z=.04;chest.add(center);
const chestEdge=new THREE.Mesh(new THREE.TorusGeometry(.16,.018,12,48),emissive);chestEdge.position.z=.055;chest.add(chestEdge);
chest.position.set(.05,-.2,.02);stethoscope.add(chest);stethoscope.position.set(1.7,-.92,.52);stethoscope.scale.setScalar(.72);stethoscope.rotation.z=-.2;
const points=[];for(let i=0;i<110;i++){const a=Math.random()*Math.PI*2,r=2.1+Math.random()*1.2;points.push(Math.cos(a)*r,Math.sin(a)*r*.7,(Math.random()-.5)*1.8);}
const pg=new THREE.BufferGeometry();pg.setAttribute("position",new THREE.Float32BufferAttribute(points,3));
const particles=new THREE.Points(pg,new THREE.PointsMaterial({color:0x89917a,size:.018,transparent:true,opacity:.5}));particles.position.x=.95;scene.add(particles);
let tx=0,ty=0,px=0,py=0,explode=0;
frame.addEventListener("pointermove",e=>{const r=frame.getBoundingClientRect();tx=((e.clientX-r.left)/r.width-.5)*2;ty=((e.clientY-r.top)/r.height-.5)*2;frame.style.setProperty("--mx",(e.clientX-r.left)/r.width*100+"%");frame.style.setProperty("--my",(e.clientY-r.top)/r.height*100+"%");});
frame.addEventListener("pointerleave",()=>{tx=0;ty=0;});
function readScroll(){try{const parent=window.parent,rect=window.frameElement.getBoundingClientRect(),p=parent.scrollY||parent.document.documentElement.scrollTop||0,h=parent.innerHeight||700;explode=clamp((h-rect.top-.08*(h+rect.height))/(.78*(h+rect.height)),0,1);}catch(e){explode=0;}
document.getElementById("hero-copy").style.setProperty("--copy-y",(-explode*34)+"px");document.getElementById("hero-wordmark").style.setProperty("--word-y",(explode*24)+"px");}
try{window.parent.addEventListener("scroll",readScroll,{passive:true});window.parent.addEventListener("resize",readScroll);}catch(e){}
readScroll();
document.getElementById("hero-explore").addEventListener("click",()=>{try{const target=window.parent.document.getElementById("aurelis-landing-capabilities");if(target)target.scrollIntoView({behavior:window.matchMedia&&window.matchMedia("(prefers-reduced-motion: reduce)").matches?"auto":"smooth",block:"start"});}catch(e){}});
function resize(){const w=Math.max(1,frame.clientWidth),h=Math.max(1,frame.clientHeight);renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();camera.position.z=w<650?10:8.4;camera.lookAt(w<650?1.1:.85,0,0);}
resizeObserver=new ResizeObserver(resize);resizeObserver.observe(frame);resize();fallback.style.display="none";
const reduceMotion=window.matchMedia&&window.matchMedia("(prefers-reduced-motion: reduce)").matches;
function animate(){if(!reduceMotion)animationId=requestAnimationFrame(animate);px+=(tx-px)*(reduceMotion?1:.045);py+=(ty-py)*(reduceMotion?1:.045);const spin=reduceMotion?0:performance.now()*.00013;
equipment.rotation.y=px*.15+Math.sin(spin)*.045;equipment.rotation.x=-py*.09+Math.sin(spin*.7)*.018;
gantry.rotation.y=px*.11+explode*.26;gantry.position.y=.12+explode*.54;
table.position.z=explode*.58;table.position.y=explode*.18;
cassette.position.x=.95+explode*.7;cassette.position.y=1.42+explode*.35;cassette.rotation.z=-.24-explode*.16;
stethoscope.position.x=1.7+explode*.72;stethoscope.position.y=-.92-explode*.46;stethoscope.rotation.z=-.2+explode*.18;
particles.rotation.z=spin*.16+px*.025;camera.position.x=.85+px*.22;camera.position.y=.35-py*.15+explode*.08;camera.lookAt(.85,0,0);renderer.render(scene,camera);}
animate();
window.addEventListener("beforeunload",()=>{cancelAnimationFrame(animationId);resizeObserver.disconnect();renderer.dispose();pmrem.dispose();});
}catch(error){canvas.style.display="none";fallback.style.display="block";}
</script></body></html>
'''


def render_header() -> None:
    """Render a compact heading for the active workspace."""
    st.title("AURELIS")
    st.subheader("Medical Imaging Research Workspace")
    st.caption("Choose a workflow from the navigation, then review its outputs in one place.")


def render_landing_overview() -> None:
    """Render the home overview and direct launch cards for six independent features."""
    st.title("AURELIS")
    st.markdown(
        '<div class="aurelis-overline">AURELIS &nbsp; / &nbsp; MEDICAL IMAGING INTELLIGENCE</div>'
        '<div class="aurelis-landing-intro">'
        '<h2>Thoughtful tools.<br><em>Clearer image insight.</em></h2>'
        '<p>A focused research environment for chest X-ray analysis, model explainability, calibration, reporting and foundation-model experiments.</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.components.v1.html(_THREE_HERO, height=486, scrolling=False)
    st.markdown(
        '<div class="aurelis-landing-meta">'
        '<span><b>01</b> IMAGE ANALYSIS</span>'
        '<span><b>02</b> MODEL EXPLAINABILITY</span>'
        '<span><b>03</b> CALIBRATION</span>'
        '<span><b>04</b> RESEARCH REPORTS</span>'
        '<span><b>05</b> OFFLINE VIT</span>'
        '<span><b>06</b> FOUNDATION RESEARCH</span>'
        '</div>'
        '<div class="aurelis-section-heading">'
        '<div><small>THE RESEARCH CONSOLE / WORKSPACES</small><h3>Choose one workspace to begin.</h3></div>'
        '<p>Each feature opens on its own page. Controls and outputs stay separate from every other tool.</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    cards = [
        ("upload", "01 / IMAGE WORKSPACE", "Image analysis",
         "Upload individual chest X-rays or ZIP batches, run the model and review processed items.",
         "Single image · Batch · ZIP", "⌁"),
        ("explainability", "02 / MODEL INSIGHT", "Explainability",
         "Generate occlusion sensitivity maps and overlays to inspect how image regions influence model scores.",
         "Heatmap · Overlay · Interpretation", "◉"),
        ("calibration", "03 / SCORE REVIEW", "Calibration lab",
         "Use labelled prediction CSVs to inspect reliability bins, calibration metrics and threshold performance.",
         "CSV · Reliability · Thresholds", "⌗"),
        ("reports", "04 / RESEARCH OUTPUTS", "Research reports",
         "Create PDF, CSV and JSON packages from benchmark artifacts or analysis already completed in this session.",
         "PDF · CSV · JSON", "▤"),
        ("vit", "05 / OFFLINE INFERENCE", "ViT inference",
         "Run a provenance-checked fine-tuned Vision Transformer ONNX model with its matching export metadata.",
         "Image · ONNX · Metadata", "◈"),
        ("research", "06 / FOUNDATION MODELS", "Foundation research",
         "Review MAE/DINO experiment tracks and compare compatible foundation-representation reports.",
         "MAE · DINO · Representation", "✳"),
    ]
    for row_index in range(0, len(cards), 3):
        columns = st.columns(3, gap="medium")
        for column, (page_key, eyebrow, title, description, tags, symbol) in zip(
            columns, cards[row_index:row_index + 3]
        ):
            with column:
                st.markdown(
                    '<article class="aurelis-feature-card aurelis-launch-card">'
                    f'<div class="aurelis-feature-top"><span class="aurelis-feature-number">{eyebrow}</span>'
                    f'<span class="aurelis-feature-symbol">{symbol}</span></div>'
                    f'<h4>{title}</h4><p>{description}</p>'
                    f'<span class="aurelis-feature-tag">{tags}</span></article>',
                    unsafe_allow_html=True,
                )
                if st.button(
                    f"Open {title}  →",
                    key=f"aurelis_home_open_{page_key}",
                    use_container_width=True,
                ):
                    st.session_state["aurelis_page"] = page_key
                    st.rerun()
    st.markdown(
        '<section class="aurelis-why-strip"><div><small>WHY AURELIS</small>'
        '<h3>One console.<br>Six focused workspaces.</h3></div>'
        '<p>Each feature has its own page, controls and results area. The top navigation connects all six workspaces, while Home returns to this overview.</p></section>'
        '<section><div class="aurelis-section-heading"><div><small>THE FLOW / HOW IT WORKS</small>'
        '<h3>A clear, repeatable workflow.</h3></div>'
        '<p>Choose a feature, complete its task, review the output and move to another page only when needed.</p></div>'
        '<div class="aurelis-how-grid">'
        '<div class="aurelis-how-step"><span class="aurelis-how-index">01</span><div><strong>Choose a page</strong><p>Open only the analysis or research tool you need.</p></div></div>'
        '<div class="aurelis-how-step"><span class="aurelis-how-index">02</span><div><strong>Provide input</strong><p>Add the image, labelled CSV or model artifact requested by that tool.</p></div></div>'
        '<div class="aurelis-how-step"><span class="aurelis-how-index">03</span><div><strong>Review results</strong><p>Inspect the output in the same dedicated workspace.</p></div></div>'
        '<div class="aurelis-how-step"><span class="aurelis-how-index">04</span><div><strong>Navigate freely</strong><p>Switch workspaces or return Home from the top bar.</p></div></div>'
        '</div>'
        '<div class="aurelis-landing-foot"><span>MEDICAL IMAGING RESEARCH</span><span>IMAGE / INSIGHT / METHOD</span></div>',
        unsafe_allow_html=True,
    )


def _next_theme(current_theme: str) -> str:
    """Return the next supported appearance mode."""
    return "dark" if current_theme != "dark" else "light"


def _toggle_theme() -> None:
    """Toggle the session-scoped AURELIS appearance preference."""
    current = st.session_state.get("aurelis_theme", "dark")
    st.session_state["aurelis_theme"] = _next_theme(current)


def render_theme_toggle() -> None:
    """Render one compact dark/light switch above the Demo action."""
    current_theme = st.session_state.get("aurelis_theme", "dark")
    label = "☼  LIGHT MODE" if current_theme == "dark" else "◐  DARK MODE"
    st.button(
        label,
        key="aurelis_theme_toggle",
        use_container_width=True,
        on_click=_toggle_theme,
        help="Switch between the dark and light AURELIS appearance.",
    )


def render_breadcrumb() -> None:
    st.markdown(
        '<div class="aurelis-breadcrumb">WORKSPACE&nbsp; / &nbsp;RESEARCH CONSOLE&nbsp; / &nbsp;OVERVIEW</div>',
        unsafe_allow_html=True,
    )


def render_top_navigation() -> None:
    """Render one Home button and six independent feature-page buttons."""
    pages = [
        ("01  Home", "home"),
        ("02  Image analysis", "upload"),
        ("03  Explainability", "explainability"),
        ("04  Calibration", "calibration"),
        ("05  Reports", "reports"),
        ("06  ViT inference", "vit"),
        ("07  Foundation research", "research"),
    ]
    active_page = st.session_state.get("aurelis_page", "home")
    st.markdown(
        '<div class="aurelis-nav-kicker">AURELIS  /  RESEARCH WORKSPACES</div>',
        unsafe_allow_html=True,
    )
    columns = st.columns([0.72, 1.06, 0.94, 0.92, 0.68, 0.88, 1.13], gap="small")
    for column, (label, page_key) in zip(columns, pages):
        with column:
            if st.button(
                label,
                key=f"aurelis_nav_{page_key}",
                type="primary" if active_page == page_key else "secondary",
                use_container_width=True,
            ):
                st.session_state["aurelis_page"] = page_key
                st.rerun()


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
              <span class="aurelis-ui-muted">Follow each stage from image input to model-score interpretation and research report export.</span>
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
