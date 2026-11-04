"""Dark design system injected into the page."""
import streamlit as st


def apply_theme():
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

:root {
  --bg-primary:  #0d1117;
  --bg-card:     #161b22;
  --bg-surface:  #1c2128;
  --accent-blue:   #2f80ed;
  --accent-green:  #27ae60;
  --accent-purple: #8b5cf6;
  --accent-orange: #f59e0b;
  --accent-red:    #ef4444;
  --text-primary: #e6edf3;
  --text-muted:   #8b949e;
  --border:       #30363d;
  --border-light: #21262d;
}

html, body, [class*="css"], .stApp {
  font-family: 'Inter', sans-serif !important;
  background-color: var(--bg-primary) !important;
  color: var(--text-primary) !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
  background-color: var(--bg-card) !important;
  border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] .stMarkdown, [data-testid="stSidebar"] p,
[data-testid="stSidebar"] label, [data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
  color: var(--text-primary) !important;
}

/* ── Sidebar navigation ── */
[data-testid="stSidebar"] [data-testid="stRadio"] {
    margin-top: 6px;
}
[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 8px;
}
[data-testid="stSidebar"] [role="radiogroup"] > label {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 12px;
    padding: 10px 12px;
    transition: all 0.18s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] > label:hover {
    background: rgba(47,128,237,0.08);
    border-color: rgba(47,128,237,0.35);
}
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {
    background: linear-gradient(135deg, rgba(47,128,237,0.2), rgba(26,34,54,0.3));
    border-color: rgba(47,128,237,0.55);
    box-shadow: 0 4px 16px rgba(47,128,237,0.15);
}
[data-testid="stSidebar"] [role="radiogroup"] p {
    font-size: 1.02rem;
    font-weight: 600;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
  gap: 4px;
  background: var(--bg-card);
  border-radius: 12px;
  padding: 6px;
  border: 1px solid var(--border);
}
.stTabs [data-baseweb="tab"] {
  background-color: transparent !important;
  border-radius: 8px;
  padding: 8px 18px;
  border: none !important;
  color: var(--text-muted) !important;
  font-weight: 500;
  font-size: 0.9rem;
  transition: all 0.2s ease;
}
.stTabs [data-baseweb="tab"]:hover {
  background-color: var(--bg-surface) !important;
  color: var(--text-primary) !important;
}
.stTabs [aria-selected="true"] {
  background: linear-gradient(135deg, var(--accent-blue), var(--accent-purple)) !important;
  color: white !important;
  box-shadow: 0 2px 12px rgba(47,128,237,0.35);
}
.stTabs [aria-selected="true"] p, .stTabs [data-baseweb="tab"] p {
  color: inherit !important;
  font-weight: 600;
}

/* ── Buttons ── */
.stButton > button {
  border-radius: 8px;
  border: 1px solid var(--border);
  background-color: var(--bg-surface);
  color: var(--text-primary);
  font-family: 'Inter', sans-serif;
  font-weight: 500;
  font-size: 0.875rem;
  padding: 6px 16px;
  transition: all 0.2s ease;
}
.stButton > button:hover {
  background-color: var(--bg-card);
  border-color: var(--accent-blue);
  color: var(--accent-blue);
  transform: translateY(-1px);
  box-shadow: 0 4px 12px rgba(47,128,237,0.15);
}
.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, var(--accent-blue), var(--accent-purple));
  border: none;
  color: white;
  font-weight: 600;
  letter-spacing: 0.3px;
}
.stButton > button[kind="primary"]:hover {
  background: linear-gradient(135deg, #1a6dd6, #7c3aed);
  transform: translateY(-2px);
  box-shadow: 0 8px 24px rgba(47,128,237,0.35);
  color: white;
}

/* ── Cards ── */
.ui-card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 20px;
  margin-bottom: 12px;
  transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
.ui-card:hover { border-color: var(--accent-blue); box-shadow: 0 4px 16px rgba(47,128,237,0.1); }
.ui-card-selected {
  background: linear-gradient(135deg, rgba(47,128,237,0.08), rgba(139,92,246,0.08));
  border: 2px solid var(--accent-blue);
  box-shadow: 0 4px 16px rgba(47,128,237,0.2);
}
.ui-metric {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px;
  border-left: 3px solid var(--accent-blue);
  transition: transform 0.2s, box-shadow 0.2s;
}
.ui-metric:hover { transform: translateY(-2px); box-shadow: 0 6px 18px rgba(47,128,237,0.15); }
.ui-metric .metric-value { font-size: 1.8rem; font-weight: 700; color: var(--text-primary); }
.ui-metric .metric-label { font-size: 0.78rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.8px; }

/* ── Live metric pulse animation ── */
@keyframes metric-pulse {
  0%   { opacity: 1; }
  50%  { opacity: 0.6; color: var(--accent-blue); }
  100% { opacity: 1; }
}
.live-metric-value { animation: metric-pulse 1.5s ease-in-out 1; }

/* ── Badges ── */
.badge {
  display: inline-block;
  padding: 3px 10px;
  border-radius: 20px;
  font-size: 0.75rem;
  font-weight: 600;
  letter-spacing: 0.3px;
}
.badge-running  { background: rgba(39,174,96,0.15);  color: #27ae60; border: 1px solid rgba(39,174,96,0.3); }
.badge-paused   { background: rgba(245,158,11,0.15); color: #f59e0b; border: 1px solid rgba(245,158,11,0.3); }
.badge-done     { background: rgba(47,128,237,0.15); color: var(--accent-blue); border: 1px solid rgba(47,128,237,0.3); }
.badge-failed   { background: rgba(239,68,68,0.15);  color: var(--accent-red); border: 1px solid rgba(239,68,68,0.3); }
.badge-queued   { background: rgba(139,92,246,0.15); color: var(--accent-purple); border: 1px solid rgba(139,92,246,0.3); }

/* ── Pipeline step bar ── */
.pipeline-bar {
  display: flex;
  align-items: center;
  gap: 0;
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 14px 20px;
  margin-bottom: 20px;
  overflow-x: auto;
  flex-wrap: nowrap;
  box-shadow: 0 2px 12px rgba(0,0,0,0.3);
}
.pipeline-step {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 5px;
  min-width: 90px;
  cursor: pointer;
  padding: 6px 10px;
  border-radius: 10px;
  transition: background 0.2s ease;
  position: relative;
}
.pipeline-step-link {
    text-decoration: none !important;
    color: inherit !important;
}
.pipeline-step:hover { background: var(--bg-surface); }
.step-circle {
  width: 36px; height: 36px;
  border-radius: 50%;
  display: flex; align-items: center; justify-content: center;
  font-size: 0.85rem; font-weight: 700;
  transition: all 0.3s ease;
}
.step-circle.pending  { background: var(--bg-surface); border: 2px solid var(--border); color: var(--text-muted); }
.step-circle.active   {
  background: linear-gradient(135deg, var(--accent-blue), var(--accent-purple));
  color: white;
  box-shadow: 0 0 0 4px rgba(47,128,237,0.2), 0 4px 12px rgba(47,128,237,0.4);
  animation: step-pulse 2s ease-in-out infinite;
}
.step-circle.done     { background: var(--accent-green); color: white; box-shadow: 0 2px 8px rgba(39,174,96,0.35); }
@keyframes step-pulse {
  0%, 100% { box-shadow: 0 0 0 4px rgba(47,128,237,0.2), 0 4px 12px rgba(47,128,237,0.4); }
  50%       { box-shadow: 0 0 0 8px rgba(47,128,237,0.1), 0 4px 20px rgba(47,128,237,0.6); }
}
.step-label {
  font-size: 0.68rem; font-weight: 500;
  color: var(--text-muted);
  text-align: center; white-space: nowrap;
}
.step-label.active { color: var(--accent-blue); font-weight: 700; }
.step-label.done   { color: var(--accent-green); }
.step-connector {
  flex: 1; height: 2px; min-width: 20px;
  background: var(--border);
  margin: 0;
  position: relative;
  top: -14px;
  transition: background 0.4s ease;
}
.step-connector.done { background: linear-gradient(90deg, var(--accent-green), #2dba6e); }
.step-connector.active { background: linear-gradient(90deg, var(--accent-green), var(--accent-blue)); }

.wizard-step-label {
    text-align: center;
    font-size: 0.68rem;
    color: var(--text-muted);
    font-weight: 500;
    margin-top: 4px;
    line-height: 1.15;
    white-space: nowrap;
}
.wizard-step-label.active { color: var(--accent-blue); }
.wizard-step-label.done { color: var(--accent-green); }
.wizard-step-label.pending { color: var(--text-muted); opacity: 0.9; }

/* Interactive wizard header shell */
[class*="st-key-automl_step_hdr_wrap"] {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 12px 24px 10px 24px;
    margin-bottom: 20px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.3);
}
[class*="st-key-automl_step_hdr_wrap"] .step-connector-inline {
    width: 100%;
    height: 2px;
    margin-top: 16px;
    background: var(--border);
    border-radius: 999px;
    transition: background 0.35s ease;
}
[class*="st-key-automl_step_hdr_wrap"] .step-connector-inline.done {
    background: linear-gradient(90deg, var(--accent-green), #2dba6e);
}
[class*="st-key-automl_step_hdr_"] [data-testid="stMarkdown"] {
    margin-top: 0 !important;
    margin-bottom: 0 !important;
}
[class*="st-key-automl_step_hdr_"] [data-testid="stMarkdownContainer"] {
    margin-top: 0 !important;
    margin-bottom: 0 !important;
    padding-top: 0 !important;
    padding-bottom: 0 !important;
}

/* ── Step info panel (glassmorphism) ── */
.step-info-panel {
  background: linear-gradient(135deg, rgba(47,128,237,0.06), rgba(139,92,246,0.06));
  border: 1px solid rgba(47,128,237,0.25);
  border-left: 3px solid var(--accent-blue);
  border-radius: 12px;
  padding: 16px 20px;
  margin-bottom: 20px;
  backdrop-filter: blur(8px);
}
.step-info-panel .step-info-title {
  font-size: 0.8rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 1px;
  color: var(--accent-blue);
  margin-bottom: 6px;
}
.step-info-panel .step-info-desc {
  font-size: 0.87rem;
  color: var(--text-muted);
  line-height: 1.55;
}
.step-info-panel .step-info-tips {
  margin-top: 10px;
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
}
.step-tip-chip {
  background: rgba(47,128,237,0.12);
  border: 1px solid rgba(47,128,237,0.2);
  border-radius: 20px;
  padding: 3px 10px;
  font-size: 0.72rem;
  color: var(--accent-blue);
  font-weight: 500;
}

/* ── Pipeline overview sidebar tracker ── */
.pipeline-overview {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 16px;
}
.po-step {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 7px 0;
  border-bottom: 1px solid var(--border-light);
}
.po-step:last-child { border-bottom: none; }
.po-dot {
  width: 22px; height: 22px; border-radius: 50%;
  display: flex; align-items: center; justify-content: center;
  font-size: 0.65rem; font-weight: 700; flex-shrink: 0;
}
.po-dot.done    { background: var(--accent-green); color: white; }
.po-dot.active  { background: linear-gradient(135deg, var(--accent-blue), var(--accent-purple)); color: white; }
.po-dot.pending { background: var(--bg-surface); border: 1.5px solid var(--border); color: var(--text-muted); }
.po-label { font-size: 0.8rem; font-weight: 500; color: var(--text-muted); }
.po-label.active { color: var(--text-primary); font-weight: 600; }
.po-label.done  { color: var(--accent-green); }

/* ── Task card (model selection) ── */
.task-card {
  background: var(--bg-card);
  border: 2px solid var(--border);
  border-radius: 14px;
  padding: 24px 16px;
  text-align: center;
  cursor: pointer;
  transition: all 0.25s ease;
  display: flex; flex-direction: column; align-items: center; gap: 10px;
}
.task-card:hover { border-color: var(--accent-blue); transform: translateY(-3px); box-shadow: 0 8px 24px rgba(47,128,237,0.15); }
.task-card.selected { border-color: var(--accent-blue); background: linear-gradient(135deg, rgba(47,128,237,0.1), rgba(139,92,246,0.1)); box-shadow: 0 6px 20px rgba(47,128,237,0.18); }
.task-card .task-icon { font-size: 2rem; }
.task-card .task-name { font-size: 0.9rem; font-weight: 700; color: var(--text-primary); }
.task-card .task-desc { font-size: 0.72rem; color: var(--text-muted); }

/* ── Model card ── */
.model-card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 16px;
  margin-bottom: 10px;
  transition: all 0.2s ease;
}
.model-card:hover { border-color: var(--accent-blue); box-shadow: 0 4px 16px rgba(47,128,237,0.12); transform: translateY(-1px); }
.model-card .mc-name { font-weight: 700; font-size: 0.9rem; margin-bottom: 6px; }
.model-card .mc-desc { font-size: 0.75rem; color: var(--text-muted); margin-bottom: 10px; }
.speed-bar { height: 6px; border-radius: 3px; background: var(--bg-surface); overflow: hidden; margin: 3px 0; }
.speed-bar-fill { height: 100%; border-radius: 3px; background: linear-gradient(90deg, var(--accent-blue), var(--accent-purple)); }
.speed-label { font-size: 0.68rem; color: var(--text-muted); display: flex; justify-content: space-between; margin-bottom: 2px; }

/* ── Best pipeline result card ── */
.pipeline-result-card {
  background: linear-gradient(135deg, rgba(47,128,237,0.08), rgba(139,92,246,0.08));
  border: 2px solid var(--accent-blue);
  border-radius: 14px;
  padding: 20px 24px;
  margin-bottom: 16px;
  position: relative;
  overflow: hidden;
}
.pipeline-result-card::before {
  content: '';
  position: absolute;
  top: 0; left: 0; right: 0; height: 3px;
  background: linear-gradient(90deg, var(--accent-blue), var(--accent-purple), var(--accent-blue));
  background-size: 200% 100%;
  animation: gradient-shift 3s linear infinite;
}
@keyframes gradient-shift {
  0%   { background-position: 0% 50%; }
  100% { background-position: 200% 50%; }
}
.prc-title { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 1px; color: var(--accent-blue); font-weight: 700; margin-bottom: 4px; }
.prc-model { font-size: 1.4rem; font-weight: 800; color: var(--text-primary); }
.prc-score { font-size: 0.9rem; color: var(--text-muted); }
.prc-actions { display: flex; gap: 8px; margin-top: 16px; flex-wrap: wrap; }

/* ── Training mini-pipeline stage bar ── */
.mini-pipeline {
  display: flex; align-items: center; gap: 0;
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px 16px;
  margin: 10px 0;
}
.mini-step {
  display: flex; align-items: center; gap: 5px;
  font-size: 0.72rem; font-weight: 500;
  color: var(--text-muted);
  padding: 3px 8px; border-radius: 6px;
  white-space: nowrap;
}
.mini-step.mp-done    { color: var(--accent-green); }
.mini-step.mp-active  { color: var(--accent-blue); font-weight: 700; background: rgba(47,128,237,0.1); animation: mini-pulse 1.5s ease-in-out infinite; }
.mini-step.mp-pending { color: var(--text-muted); opacity: 0.5; }
@keyframes mini-pulse { 0%,100% { background: rgba(47,128,237,0.1); } 50% { background: rgba(47,128,237,0.22); } }
.mini-connector { flex: 1; height: 1px; min-width: 10px; background: var(--border); margin: 0 4px; }
.mini-connector.mp-done { background: var(--accent-green); }

/* ── Inputs / selects / sliders general dark ── */
.stTextInput input, .stSelectbox div[data-baseweb="select"],
.stMultiSelect div[data-baseweb="select"], .stNumberInput input,
.stTextArea textarea {
  background-color: var(--bg-surface) !important;
  color: var(--text-primary) !important;
  border-color: var(--border) !important;
  border-radius: 8px !important;
}
.stSelectbox div[data-baseweb="select"]:hover,
.stMultiSelect div[data-baseweb="select"]:hover {
  border-color: var(--accent-blue) !important;
}
div[data-baseweb="popover"] { background: var(--bg-card) !important; border-color: var(--border) !important; }
div[data-baseweb="menu"] { background: var(--bg-card) !important; }
div[data-baseweb="option"]:hover { background: var(--bg-surface) !important; }

/* ── Dividers and headers ── */
hr { border-color: var(--border-light) !important; }
h1, h2, h3, h4, h5, h6 { color: var(--text-primary) !important; }
p, span, li { color: var(--text-primary) !important; }
.stCaption p, small { color: var(--text-muted) !important; }

/* ── Dataframe / Tables ── */
.dataframe, .stDataFrame { border-color: var(--border) !important; }

/* ── Log terminal with colored lines ── */
.log-terminal {
  background: #010409;
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px;
  font-family: 'Courier New', monospace;
  font-size: 0.78rem;
  line-height: 1.7;
  max-height: 420px;
  overflow-y: auto;
  white-space: pre-wrap;
  word-break: break-all;
}
.log-terminal::-webkit-scrollbar { width: 6px; }
.log-terminal::-webkit-scrollbar-track { background: #010409; }
.log-terminal::-webkit-scrollbar-thumb { background: #30363d; border-radius: 3px; }
.log-info    { color: #58a6ff; }
.log-warn    { color: #f59e0b; }
.log-error   { color: #ef4444; font-weight: 600; }
.log-success { color: #27ae60; }
.log-default { color: #8b949e; }

/* ── Step summary card ── */
.summary-card {
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px 20px;
  margin: 6px 0;
}
.summary-row { display: flex; justify-content: space-between; padding: 6px 0; border-bottom: 1px solid var(--border-light); }
.summary-row:last-child { border-bottom: none; }
.summary-key { color: var(--text-muted); font-size: 0.82rem; }
.summary-val { color: var(--text-primary); font-size: 0.82rem; font-weight: 600; }

/* ── Upload zone ── */
.upload-zone {
  border: 2px dashed var(--border);
  border-radius: 14px;
  padding: 32px;
  text-align: center;
  background: var(--bg-card);
  transition: border-color 0.2s;
}
.upload-zone:hover { border-color: var(--accent-blue); }

/* ── Hero header ── */
.hero-header {
  padding: 12px 0 8px;
  background: transparent;
}
@keyframes title-glow {
  0%, 100% { filter: brightness(1); }
  50%       { filter: brightness(1.18); }
}
.hero-title {
  font-size: 1.9rem;
  font-weight: 800;
  background: linear-gradient(90deg, var(--accent-blue), var(--accent-purple));
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
  line-height: 1.2;
  animation: title-glow 4s ease-in-out infinite;
}
.hero-subtitle {
  font-size: 0.85rem;
  color: var(--text-muted);
  margin-top: 4px;
}
.version-badge {
  display: inline-block;
  background: rgba(47,128,237,0.15);
  color: var(--accent-blue);
  border: 1px solid rgba(47,128,237,0.3);
  border-radius: 20px;
  padding: 2px 10px;
  font-size: 0.7rem;
  font-weight: 700;
  margin-left: 10px;
  vertical-align: middle;
}

/* ── Collapsible expander ── */
.streamlit-expanderHeader {
  background: var(--bg-surface) !important;
  border-color: var(--border) !important;
  border-radius: 8px !important;
  color: var(--text-primary) !important;
}
.streamlit-expanderContent {
  background: var(--bg-card) !important;
  border-color: var(--border) !important;
}

/* ── Stat comparison bar ── */
.stat-bar-row { display: flex; align-items: center; gap: 10px; margin: 5px 0; font-size: 0.8rem; }
.stat-bar-label { min-width: 90px; color: var(--text-muted); }
.stat-bar-track { flex: 1; height: 8px; background: var(--bg-surface); border-radius: 4px; overflow: hidden; }
.stat-bar-fill  { height: 100%; border-radius: 4px; }
.stat-bar-val   { min-width: 35px; text-align: right; color: var(--text-primary); font-weight: 600; }

</style>
""", unsafe_allow_html=True)
