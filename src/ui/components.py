"""Reusable wizard/log/progress widgets and multi-dataset preparation."""
from src.ui.common import (
    get_cached_dataframe,
    pd,
    st,
    train_test_split,
)


def render_pipeline_header(steps: list, current: int, can_jump_fn=None, cfg=None, key_prefix: str = "wiz_hdr"):
    """Render an interactive horizontal step header without browser page reload.
    Returns clicked step index or None.
    """
    css_lines = []
    # Global button normalization to ensure Streamlit's button HTML doesn't add
    # extra padding/margins that push the visual circle off-center.
    global_btn_sel = f"[class*='st-key-{key_prefix}_'] button"
    css_lines.append(
        f"{global_btn_sel} {{"
        "display: flex !important;"
        "align-items: center !important;"
        "justify-content: center !important;"
        "padding: 0 !important;"
        "margin: 0 auto !important;"
        "border-radius: 999px !important;"
        "box-sizing: border-box !important;"
        "line-height: 1 !important;"
        "vertical-align: middle !important;"
        "}"
    )
    css_lines.append(
        f"{global_btn_sel} > div, {global_btn_sel} > span, {global_btn_sel} > div > span {{"
        "margin: 0 !important;"
        "padding: 0 !important;"
        "display: flex !important;"
        "align-items: center !important;"
        "justify-content: center !important;"
        "}"
    )
    for i in range(len(steps)):
        # Parent slot for this step (Streamlit column cell)
        slot_selector = f"[class*='st-key-{key_prefix}_{i}']"
        # Make the slot a positioned container so we can overlay an invisible button
        css_lines.append(
            f"{slot_selector} {{"
            "position: relative !important;"
            "display: flex !important;"
            "align-items: flex-start !important;"
            "justify-content: center !important;"
            "padding: 0 !important;"
            "margin: 0 !important;"
            "}"
        )
        # Button selector for this slot
        selector_btn = f"{slot_selector} button"
        # Style the Streamlit button itself to be the visual step circle (avoid using overlay)
        css_lines.append(
            f"{selector_btn} {{"
            "width: 36px !important;"
            "height: 36px !important;"
            "min-height: 36px !important;"
            "border-radius: 999px !important;"
            "padding: 0 !important;"
            "margin: 0 auto !important;"
            "display: flex !important;"
            "align-items: center !important;"
            "justify-content: center !important;"
            "font-weight: 800 !important;"
            "font-size: 0.85rem !important;"
            "line-height: 1 !important;"
            "box-sizing: border-box !important;"
            "}"
        )
        # State-specific styling applied below (green/done, active gradient, pending)

        # Visual state styling for the Streamlit button (so it looks like the circle)
        if i < current:
            css_lines.append(
                f"{selector_btn} {{"
                "background: var(--accent-green) !important;"
                "border: none !important;"
                "color: white !important;"
                "box-shadow: 0 2px 8px rgba(39,174,96,0.35) !important;"
                "}"
            )
        elif i == current:
            css_lines.append(
                f"{selector_btn} {{"
                "background: linear-gradient(135deg, var(--accent-blue), var(--accent-purple)) !important;"
                "border: none !important;"
                "color: white !important;"
                "box-shadow: 0 0 0 4px rgba(47,128,237,0.2), 0 4px 12px rgba(47,128,237,0.4) !important;"
                "}"
            )
        else:
            css_lines.append(
                f"{selector_btn} {{"
                "background: var(--bg-surface) !important;"
                "border: 2px solid var(--border) !important;"
                "color: var(--text-muted) !important;"
                "}"
            )

    st.markdown(f"<style>{''.join(css_lines)}</style>", unsafe_allow_html=True)

    clicked_step = None
    with st.container(key=f"{key_prefix}_wrap"):
        _left_gutter, _center_track, _right_gutter = st.columns([0.5, 9.0, 0.5])
        with _center_track:
            total_cols = len(steps) * 2 - 1
            circle_cols = st.columns(total_cols)

            for i, (icon, label) in enumerate(steps):
                if i < current:
                    step_token = "✓"
                    label_cls = "done"
                elif i == current:
                    step_token = str(i + 1)
                    label_cls = "active"
                else:
                    step_token = str(i + 1)
                    label_cls = "pending"

                can_jump = True
                jump_reason = ""
                if can_jump_fn is not None and cfg is not None:
                    can_jump, jump_reason = can_jump_fn(i, current, cfg)

                with circle_cols[i * 2]:
                    # Use the styled Streamlit button as the circular control
                    if st.button(f"{step_token}", key=f"{key_prefix}_{i}", disabled=(not can_jump and i > current)):
                        clicked_step = i
                    st.markdown(
                        f"<div class='wizard-step-label {label_cls}'>{icon} {label}</div>",
                        unsafe_allow_html=True,
                    )

                if i < len(steps) - 1:
                    connector_cls = "done" if i < current else ""
                    with circle_cols[i * 2 + 1]:
                        st.markdown(
                            f"<div class='step-connector-inline {connector_cls}'></div>",
                            unsafe_allow_html=True,
                        )

    return clicked_step



def render_step_info_panel(title: str, description: str, tips: list = None):
    """Render a glassmorphism info panel explaining the current wizard step."""
    tips_html = ""
    if tips:
        chips = "".join([f"<span class='step-tip-chip'>💡 {t}</span>" for t in tips])
        tips_html = f"<div class='step-info-tips'>{chips}</div>"
    st.markdown(f"""
    <div class='step-info-panel'>
      <div class='step-info-title'>About this step</div>
      <div class='step-info-desc'>{description}</div>
      {tips_html}
    </div>""", unsafe_allow_html=True)


def render_pipeline_overview(steps: list, current: int):
    """Render a compact vertical pipeline tracker (shown alongside step content)."""
    html_rows = ""
    for i, (icon, label) in enumerate(steps):
        if i < current:
            dot_cls, lbl_cls, sym = 'po-dot done', 'po-label done', '✓'
        elif i == current:
            dot_cls, lbl_cls, sym = 'po-dot active', 'po-label active', str(i + 1)
        else:
            dot_cls, lbl_cls, sym = 'po-dot pending', 'po-label', str(i + 1)
        html_rows += (
            f"<div class='po-step'>"
            f"<div class='{dot_cls}'>{sym}</div>"
            f"<div class='{lbl_cls}'>{icon} {label}</div>"
            f"</div>"
        )
    full_html = (
        "<div class='pipeline-overview'>"
        "<div style='font-size:0.72rem;text-transform:uppercase;letter-spacing:1px;"
        "color:#8b949e;margin-bottom:8px;font-weight:700;'>Pipeline Progress</div>"
        + html_rows +
        "</div>"
    )
    try:
        st.html(full_html)
    except AttributeError:
        st.markdown(full_html, unsafe_allow_html=True)



def render_colored_log(log_lines: list):
    """Render log lines with color coding based on severity keywords."""
    html_lines = []
    for line in log_lines:
        line_esc = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        upper = line.upper()
        if "ERROR" in upper or "FAILED" in upper or "EXCEPTION" in upper:
            css = "log-error"
        elif "WARN" in upper or "WARNING" in upper:
            css = "log-warn"
        elif "COMPLETE" in upper or "DONE" in upper or "SUCCESS" in upper or "BEST" in upper:
            css = "log-success"
        elif "INFO" in upper or "[JOB]" in upper or "TRIAL" in upper or "START" in upper:
            css = "log-info"
        else:
            css = "log-default"
        html_lines.append(f"<span class='{css}'>{line_esc}</span>")
    log_html = "<br>".join(html_lines)
    st.markdown(f"<div class='log-terminal'>{log_html}</div>", unsafe_allow_html=True)


def render_training_mini_pipeline(log_lines: list, status: str):
    """Infer current training stage from logs and render a mini pipeline bar."""
    STAGES = [
        ("🔧", "Data Preparation"),
        ("🔍", "Model Selection"),
        ("⚖️", "Tuning & Optimization"),
        ("📊", "Validation & Analysis"),
        ("✅", "Finalized"),
    ]
    # Determine how far along we are based on log content
    last_logs = " ".join(log_lines[-30:]).upper() if log_lines else ""
    if status == "completed" or "TRAINING COMPLETE" in last_logs:
        stage_idx = 4
    elif "REPORT" in last_logs or "__REPORT__" in last_logs:
        stage_idx = 3
    elif "TRIAL" in last_logs or "OPTUNA" in last_logs or "SCORE" in last_logs:
        stage_idx = 2
    elif "PREPROCESSING" in last_logs or "FEATURE" in last_logs or "TRANSFORM" in last_logs:
        stage_idx = 1
    else:
        stage_idx = 0 if log_lines else -1

    if stage_idx < 0:
        return  # Nothing to show yet

    parts = ['<div class="mini-pipeline">']
    for i, (icon, label) in enumerate(STAGES):
        if i < stage_idx:
            cls = "mp-done"
            sym = "✓"
        elif i == stage_idx:
            cls = "mp-active"
            sym = icon
        else:
            cls = "mp-pending"
            sym = icon
        parts.append(f"<div class='mini-step {cls}'>{sym} {label}</div>")
        if i < len(STAGES) - 1:
            conn_cls = "mp-done" if i < stage_idx else ""
            parts.append(f"<div class='mini-connector {conn_cls}'></div>")
    parts.append('</div>')
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_pipeline_progress_ring(trials_done: int, total_est: int, is_done: bool = False):
    """Render an SVG circular progress ring for trial completion."""
    if is_done:
        pct = 1.0
    elif total_est <= 0:
        total_est = max(trials_done, 1)
        pct = min(1.0, trials_done / total_est)
    else:
        pct = min(1.0, trials_done / total_est)
    
    r, cx, cy = 28, 36, 36
    circ = 2 * 3.14159 * r
    dash = pct * circ
    color = "#2f80ed" if pct < 1.0 else "#27ae60"
    label_txt = f"{int(pct*100)}%"
    svg = f"""
    <svg width="72" height="72" viewBox="0 0 72 72">
      <circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#21262d" stroke-width="6"/>
      <circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{color}" stroke-width="6"
        stroke-dasharray="{dash:.1f} {circ:.1f}"
        stroke-dashoffset="{circ/4:.1f}" stroke-linecap="round"
        transform="rotate(-90 {cx} {cy})"/>
      <text x="{cx}" y="{cy+5}" text-anchor="middle" fill="{color}"
        font-size="12" font-weight="700" font-family="Inter,sans-serif">{label_txt}</text>
    </svg>"""
    st.markdown(f"""<div class='progress-ring-wrap'>{svg}
      <div>
        <div class='progress-ring-value'>{trials_done} trials</div>
        <div class='progress-ring-label'>of ~{total_est} expected</div>
      </div>
    </div>""", unsafe_allow_html=True)


def prepare_multi_dataset(selected_configs, global_split=None, task_type='classification', date_col=None, target_col=None, is_time_series=False, schema_overrides=None):
    """
    Loads and splits multiple datasets based on user configurations.
    selected_configs: List of dicts with {'name': str, 'version': str, 'split': float}
    global_split: If provided (0.0 to 1.0), overrides individual split configs.
    task_type: Type of task to determine split strategy (e.g., temporal for time_series).
    date_col: Required for temporal split in time_series.
    target_col: Optional, for stratified split in classification.
    is_time_series: True if time series properties are enabled.
    schema_overrides: include/dtype settings from the Step 1 schema editor, applied to
        every dataset unless that dataset carries its own.
    """
    train_dfs = []
    test_dfs = []
    
    for config in selected_configs:
        df_ds = get_cached_dataframe(config['name'], config['version'])
        
        # Apply schema overrides if provided
        overrides = config.get('schema_overrides') or schema_overrides
        if overrides:
            cols_to_drop = [row['Column Name'] for row in overrides if not row.get('Include', True)]
            df_ds = df_ds.drop(columns=[c for c in cols_to_drop if c in df_ds.columns], errors='ignore')
            
            for row in overrides:
                if row.get('Include', True):
                    col_name = row['Column Name']
                    target_type = row.get('Type', 'object')
                    if col_name in df_ds.columns:
                        try:
                            if target_type == 'datetime64[ns]':
                                df_ds[col_name] = pd.to_datetime(df_ds[col_name], errors='coerce')
                            else:
                                df_ds[col_name] = df_ds[col_name].astype(target_type)
                        except Exception as e:
                            print(f"Schema cast error on {col_name} to {target_type}: {e}")
        
        if global_split is not None:
            split_ratio = global_split
        else:
            split_ratio = config.get('split', 80) / 100.0
            
        strat = config.get('split_strategy', 'Random')
        
        if split_ratio >= 1.0:
            train_dfs.append(df_ds)
        elif split_ratio <= 0.0:
            test_dfs.append(df_ds)
        else:
            if strat == 'Chronological' or ((task_type in ('forecast', 'forecast_classification', 'ts_clustering') or is_time_series) and date_col and date_col in df_ds.columns):
                # Temporal split
                time_col = config.get('time_column', date_col)
                if time_col and time_col in df_ds.columns:
                    df_ds = df_ds.sort_values(by=time_col)
                split_idx = int(len(df_ds) * split_ratio)
                tr = df_ds.iloc[:split_idx]
                te = df_ds.iloc[split_idx:]
            elif strat == 'Manual (Pre-defined split column)':
                # Expects a column indicating split - we will approximate it using the defined split ratio for now if not purely boolean
                manual_col = config.get('manual_split_column')
                if manual_col and manual_col in df_ds.columns:
                    # simplistic assumption 1/True = train, 0/False = test, fallback if string
                    if df_ds[manual_col].dtype == bool:
                        tr = df_ds[df_ds[manual_col] == True]
                        te = df_ds[df_ds[manual_col] == False]
                    else:
                        tr = df_ds[df_ds[manual_col].astype(str).str.lower().isin(['train', '1', 'true', 'tr'])]
                        te = df_ds[~df_ds.index.isin(tr.index)]
                    df_ds = df_ds.drop(columns=[manual_col])
                    tr = tr.drop(columns=[manual_col], errors='ignore')
                    te = te.drop(columns=[manual_col], errors='ignore')
                else: # Fallback to random
                    tr, te = train_test_split(df_ds, train_size=split_ratio, random_state=42)
            else:
                # Stratified split if target is present and task is classification
                stratify_col = None
                if task_type == 'classification' and isinstance(target_col, str) and target_col in df_ds.columns:
                    # Check if stratification is possible (enough samples per class)
                    if df_ds[target_col].value_counts().min() > 1:
                        stratify_col = df_ds[target_col]
                
                # Random split (stratified if applicable)
                tr, te = train_test_split(df_ds, train_size=split_ratio, random_state=42, stratify=stratify_col)
            
            train_dfs.append(tr)
            test_dfs.append(te)
            
    full_train = pd.concat(train_dfs, ignore_index=True) if train_dfs else pd.DataFrame()
    full_test = pd.concat(test_dfs, ignore_index=True) if test_dfs else pd.DataFrame()
    
    return full_train, full_test
