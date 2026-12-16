"""Experiments section."""
import os

from src.ui.common import (
    TrainingJobManager,
    get_cached_all_runs,
    get_cached_registered_models,
    get_cached_run_details,
    register_model_from_run,
    st,
)
from src.ui.components import (
    render_colored_log,
    render_pipeline_progress_ring,
    render_training_mini_pipeline,
)


def render():
    from src.engines.external.catalog import label as engine_label
    from src.ui.external import budget_label
    from src.ui.external import comparison_tables

    jm: TrainingJobManager = st.session_state['job_manager']

    @st.fragment(run_every=5.0)
    def experiments_dashboard():
        import pandas as pd
        import plotly.express as px
        from src.tracking.manager import JobStatus
        jm.poll_updates()
        jobs = jm.list_jobs()

        # Premium Hero Header
        run_count   = sum(1 for j in jobs if j.status == JobStatus.RUNNING)
        total_count = len(jobs)
        done_count  = sum(1 for j in jobs if j.status == JobStatus.COMPLETED)
        fail_count  = sum(1 for j in jobs if j.status == JobStatus.FAILED)

        st.markdown(f"""
        <div class='hero-header'>
          <div class='hero-title'>🧪 Experiments
            <span class='version-badge'>{run_count} running</span>
          </div>
          <div class='hero-subtitle'>Track, manage and inspect all your training jobs in real time.</div>
        </div>""", unsafe_allow_html=True)

        col_meta1, col_meta2, col_meta3, col_meta4 = st.columns(4)
        for col, val, label, color in [
            (col_meta1, total_count, "Total Jobs",   "#2f80ed"),
            (col_meta2, run_count,   "Running",       "#27ae60"),
            (col_meta3, done_count,  "Completed",     "#8b5cf6"),
            (col_meta4, fail_count,  "Failed",        "#ef4444"),
        ]:
            with col:
                col.markdown(f"""
                <div class='ui-metric' style='border-left-color:{color};'>
                  <div class='metric-value'>{val}</div>
                  <div class='metric-label'>{label}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown('<br>', unsafe_allow_html=True)

        col_exp_h1, col_exp_h2 = st.columns([4, 1])
        with col_exp_h2:
            if st.button("🔄 Refresh", key="exp_refresh"):
                st.rerun()

        if not jobs:
            st.markdown("""
            <div class='ui-card' style='text-align:center;padding:40px;'>
              <div style='font-size:2.5rem;'>🧪</div>
              <div style='font-weight:600;font-size:1.1rem;margin:12px 0;'>No experiments yet</div>
              <div style='color:#8b949e;'>Go to <strong>AutoML &amp; Model Hub</strong> and submit your first experiment.</div>
            </div>""", unsafe_allow_html=True)
            return

        # Search / filter bar
        search_q = st.text_input("🔍 Filter experiments", key="exp_search", placeholder="Filter by name...")
        filter_status = st.multiselect(
            "Status Filter",
            [JobStatus.RUNNING, JobStatus.PAUSED, JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED],
            default=[JobStatus.RUNNING, JobStatus.PAUSED, JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED],
            key="exp_status_filter",
            format_func=lambda s: {
                "queued": "🔵 Queued", "running": "🟢 Running", "paused": "🟡 Paused",
                "completed": "✅ Completed", "failed": "🔴 Failed", "cancelled": "⚫ Cancelled"
            }.get(s, s)
        )

        visible_jobs = [
            j for j in jobs
            if j.status in filter_status and (not search_q or search_q.lower() in j.name.lower())
        ]

        # ── Global comparison chart ──────────────────────────────────────
        completed_with_score = [j for j in jobs if j.best_score is not None]
        if len(completed_with_score) >= 2:
            comp_df = pd.DataFrame([
                # The id keeps two jobs with the same name apart: one shared label would add their scores up.
                {"Experiment": f"{j.name} ({j.job_id[:4]})", "Best Score": j.best_score, "Task": j.config.get('task','?'),
                 "Metric": j.config.get('optimization_metric','?')}
                for j in sorted(completed_with_score, key=lambda x: x.best_score, reverse=True)
            ])
            with st.expander("📊 Experiment Comparison", expanded=True):
                fig_cmp = px.bar(
                    comp_df, x="Best Score", y="Experiment", orientation='h',
                    color="Best Score", color_continuous_scale=["#30363d","#2f80ed","#8b5cf6"],
                    title="Best Score Across All Experiments",
                    hover_data=["Task", "Metric"]
                )
                fig_cmp.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                    font_color='#e6edf3', title_font_size=14,
                    margin=dict(t=40,b=10,l=10,r=10),
                    yaxis=dict(autorange='reversed'),
                    coloraxis_showscale=False
                )
                fig_cmp.update_traces(marker_line_width=0)
                st.plotly_chart(fig_cmp, use_container_width=True, key="global_cmp_chart")

        # The chart above mixes scores from different validations. These tables only put side by
        # side jobs that were measured on exactly the same held-out rows.
        for title, table in comparison_tables(jobs).items():
            with st.expander(f"⚖️ Same holdout: {title}", expanded=True):
                st.dataframe(table, use_container_width=True, hide_index=True)

        if not visible_jobs:
            st.warning("No experiments match the current filters.")

        BADGE_MAP = {
            "queued":    ("badge-queued",  "🔵 Queued"),
            "running":   ("badge-running", "🟢 Running"),
            "paused":    ("badge-paused",  "🟡 Paused"),
            "completed": ("badge-done",    "✅ Done"),
            "failed":    ("badge-failed",  "🔴 Failed"),
            "cancelled": ("badge-queued",  "⚫ Cancelled"),
        }

        for job in visible_jobs:
            badge_cls, badge_lbl = BADGE_MAP.get(job.status, ("badge-queued", job.status))
            score_display = f"Best: <strong>{job.best_score:.4f}</strong>" if job.best_score is not None else "<span style='color:#8b949e'>No score yet</span>"

            # Plain static text for the expander title (avoids UI state destruction on autorefresh)
            plain_label = f"{badge_lbl} | {job.name}"

            # Styled html to show inside the expander
            styled_header = f"""
            <div style='display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px; margin-bottom: 12px;'>
              <div style='display:flex;align-items:center;gap:10px;'>
                <span style='font-weight:700;font-size:1.1rem;'>{job.name}</span>
                <span class='badge {badge_cls}'>{badge_lbl}</span>
              </div>
              <div style='display:flex;align-items:center;gap:16px;font-size:0.9rem;color:#8b949e;'>
                <span>⏱ {job.duration_str}</span>
                <span>{score_display}</span>
              </div>
            </div>"""

            with st.expander(plain_label, expanded=(job.status in (JobStatus.RUNNING, JobStatus.PAUSED))):
                st.markdown(styled_header, unsafe_allow_html=True)
                # ──── Action buttons ────
                btn_cols = st.columns([1, 1, 1, 1, 1, 2])
                with btn_cols[0]:
                    if job.status == JobStatus.RUNNING and job.can_pause:
                        if st.button("⏸ Pause", key=f"pause_{job.job_id}"):
                            jm.pause_job(job.job_id)
                            st.rerun()
                with btn_cols[1]:
                    if job.status == JobStatus.PAUSED:
                        if st.button("▶ Resume", key=f"resume_{job.job_id}"):
                            jm.resume_job(job.job_id)
                            st.rerun()
                with btn_cols[2]:
                    if job.is_active():
                        if st.button("⏹ Cancel", key=f"cancel_{job.job_id}"):
                            jm.cancel_job(job.job_id)
                            st.rerun()
                with btn_cols[3]:
                    if st.button("🗑 Delete", key=f"delete_{job.job_id}"):
                        jm.delete_job(job.job_id)
                        st.rerun()
                with btn_cols[4]:
                    if job.mlflow_run_id:
                        if st.button("📋 MLflow", key=f"mlflow_{job.job_id}"):
                            st.session_state[f'mlflow_sel_{job.job_id}'] = True

                # ──── Error display ────
                if job.status == JobStatus.FAILED and job.error_msg:
                    st.error(f"**Error:** {job.error_msg}")

                # ──── Detail sub-tabs ────
                is_external_job = job.config.get('type') == 'external'
                detail_tabs = st.tabs(["📊 Overview", "📈 Progress", "🖥 Logs", "🏆 Results", "🔬 MLflow Details", "📦 Register"])

                # ── Tab 0: Overview ──
                with detail_tabs[0]:
                    _training_stage_bar_col, _ov_info_col = st.columns([2, 1])
                    with _training_stage_bar_col:
                        st.markdown("**Training Pipeline Stage**")
                        render_training_mini_pipeline(job.logs or [], job.status)
                    with _ov_info_col:
                        if is_external_job:
                            st.markdown(f"**Engine:** {engine_label(job.engine)}")
                            st.markdown(f"**Time budget:** {budget_label(job.config.get('time_budget'))}")
                        else:
                            _trials_done = len(job.trials_data) if job.trials_data else 0
                            # Calculate accurate total estimated trials based on models per preset
                            _n_trials_per_model = job.config.get('n_trials', 20) or 20
                            _preset_name = job.config.get('preset', 'medium')
                            _models_map = {'test': 2, 'fast': 5, 'medium': 10, 'high': 17}

                            if _preset_name == 'custom':
                                _sel_models = job.config.get('selected_models')
                                _n_models = len(_sel_models) if isinstance(_sel_models, list) else 1
                            else:
                                _n_models = _models_map.get(_preset_name, 10)

                            _est_trials = _n_trials_per_model * _n_models

                            render_pipeline_progress_ring(_trials_done, _est_trials, is_done=(job.status == JobStatus.COMPLETED))

                    ov1, ov2 = st.columns(2)
                    with ov1:
                        st.markdown(f"**Status:** {job.status_label}")
                        st.markdown(f"**Job ID:** `{job.job_id}`")
                        st.markdown(f"**Duration:** {job.duration_str}")
                        if job.best_score is not None:
                            st.metric("Best Score", f"{job.best_score:.4f}")
                            best_info = job.config.get('best_params') or {}
                            if is_external_job and best_info.get('score_metric'):
                                st.caption(f"{best_info['score_metric']}, from the {best_info['score_source']}. "
                                           "Errors are shown as negative numbers: higher is always better.")
                        if job.mlflow_run_id:
                            st.markdown(f"**MLflow Run:** `{job.mlflow_run_id}`")
                        if job.mlflow_experiment:
                            st.markdown(f"**Experiment:** `{job.mlflow_experiment}`")
                    with ov2:
                        cfg_job = job.config
                        st.markdown("**Configuration:**")
                        st.json({
                            "engine": engine_label(job.engine),
                            "task": cfg_job.get("task"),
                            "target": cfg_job.get("target"),
                            "preset": cfg_job.get("preset"),
                            "n_trials": cfg_job.get("n_trials"),
                            "validation": cfg_job.get("validation_strategy"),
                            "optimization_metric": cfg_job.get("optimization_metric"),
                            "selected_models": cfg_job.get("selected_models") or "All",
                        }, expanded=False)

                # ── Tab 1: Progress ──
                with detail_tabs[1]:
                    # Trial Status Visualization
                    if hasattr(job, 'trial_statuses') and job.trial_statuses:
                        st.markdown("**Live Trial Tracker**")
                        ts_cols = st.columns(min(len(job.trial_statuses), 5))
                        for idx, (tid, tstat) in enumerate(job.trial_statuses.items()):
                            t_col = ts_cols[idx % 5]
                            with t_col:
                                t_color = "#27ae60" if tstat == "completed" else "#f1c40f" if tstat == "running" else "#34495e"
                                st.markdown(f"""
                                <div style='background:{t_color}; color:white; padding:4px 8px; border-radius:4px; font-size:0.75rem; text-align:center; margin-bottom:4px;'>
                                  Trial {tid}<br><b>{tstat.upper()}</b>
                                </div>""", unsafe_allow_html=True)
                        st.divider()

                    if job.trials_data:
                        df_t = pd.DataFrame(job.trials_data)
                        metric_col = job.target_metric
                        if metric_col not in df_t.columns:
                            numeric_cols = df_t.select_dtypes(include='number').columns.tolist()
                            metric_col = numeric_cols[-1] if numeric_cols else None

                        if metric_col and "Model" in df_t.columns:
                            fig_p = px.line(
                                df_t, x="Model Trial", y=metric_col, color="Model",
                                markers=True, title=f"Optimization Progress — {metric_col}",
                                hover_name="Identifier" if "Identifier" in df_t.columns else None
                            )
                            st.plotly_chart(fig_p, use_container_width=True, key=f"prog_{job.job_id}")

                        with st.expander("All Trials Table"):
                            st.dataframe(df_t.dropna(axis=1, how='all'), use_container_width=True)
                    elif is_external_job:
                        if not job.model_summaries:
                            st.info("The engine runs its own search. Its leaderboard appears here when it "
                                    "finishes; the Logs tab shows what it is doing.")
                    else:
                        st.info("Waiting for first trial to complete…")

                    # Model summaries if available
                    if job.model_summaries:
                        st.divider()
                        st.markdown("#### Best Results by Model")
                        sum_rows = []
                        from src.core.trainer import get_ensemble_display_name
                        for mn, mi in job.model_summaries.items():
                            display_mn = get_ensemble_display_name(mn)
                            row = {"Model": display_mn, "Best Score": f"{mi.get('score', 0):.4f}", "ScoreVal": mi.get('score', 0),
                                   "Trial": mi.get("trial_name", "?"), "Duration (s)": f"{mi.get('duration', 0):.2f}"}
                            if 'metrics' in mi:
                                for mk, mv in mi['metrics'].items():
                                    if mk != 'confusion_matrix' and isinstance(mv, (int, float)):
                                        row[mk.upper()] = f"{mv:.4f}"
                            sum_rows.append(row)
                        if sum_rows:
                            df_sum = pd.DataFrame(sum_rows)

                            # Interactive Bar Graph
                            fig_bar = px.bar(df_sum, x="Model", y="ScoreVal", color="Model",
                                             title="Best Score by Model", text_auto=".4f")
                            fig_bar.update_layout(showlegend=False, xaxis_title="", yaxis_title="Optimization Metric Score")
                            st.plotly_chart(fig_bar, use_container_width=True, key=f"bar_{job.job_id}")

                            # Clean up for display
                            df_display = df_sum.drop(columns=['ScoreVal'])
                            st.dataframe(df_display, use_container_width=True)

                # ── Tab 2: Logs ──
                with detail_tabs[2]:
                    if job.logs:
                        render_colored_log(job.logs[-200:])
                    else:
                        st.markdown("""
                        <div class='ui-card' style='text-align:center;padding:24px;'>
                          <div style='font-size:1.5rem;'>🖥️</div>
                          <div style='color:#8b949e;margin-top:8px;'>No logs yet. Logs appear as training progresses.</div>
                        </div>""", unsafe_allow_html=True)

                # ── Tab 3: Results ──
                with detail_tabs[3]:
                    if job.report_data:
                        from src.core.trainer import get_ensemble_display_name
                        for m_name, rep in job.report_data.items():
                            display_m_name = get_ensemble_display_name(m_name)
                            with st.expander(f"📊 Report: {display_m_name} (Score: {rep.get('score', 0):.4f})", expanded=True):
                                r1, r2 = st.columns([1, 2])
                                with r1:
                                    st.markdown("**Holdout Metrics**" if is_external_job else "**Validation Metrics**")
                                    rep_metrics = rep.get('metrics', {})
                                    if rep_metrics:
                                        met_df = pd.DataFrame(list(rep_metrics.items()), columns=['Metric', 'Value'])
                                        met_df = met_df[met_df['Metric'] != 'confusion_matrix']
                                        st.table(met_df)
                                    st.markdown(f"**MLflow Run:** `{rep.get('run_id', 'N/A')}`")
                                    if not is_external_job:
                                        st.markdown(f"**Best Trial:** {rep.get('best_trial_number', 'N/A')}")

                                    constituents = rep.get('constituents', [])
                                    if constituents:
                                        st.markdown("**Ensemble Constituents:**")
                                        st.caption(", ".join(constituents))

                                    # Consumption Code Integrated
                                    c_code = rep.get('consumption_code')
                                    if c_code:
                                        st.markdown("#### 📦 Consumption Code")
                                        st.code(c_code, language='python')

                                    # Stability results
                                    if rep.get('stability'):
                                        st.divider()
                                        st.markdown("**Stability Analysis**")
                                        for s_type, s_data in rep['stability'].items():
                                            with st.expander(f"Test: {s_type}"):
                                                if isinstance(s_data, dict):
                                                    st.json(s_data)
                                                else:
                                                    st.dataframe(s_data)

                                        # --- NEW: Deployment & Test Integrated ---
                                        st.divider()
                                        st.markdown("#### 🚀 Deployment & Test")
                                        dep_col, test_col = st.columns(2)
                                        with dep_col:
                                            st.markdown("**Hugging Face Hub**")
                                            hf_repo = st.text_input("HF Repo ID (e.g. user/model)", key=f"hf_repo_{job.job_id}_{m_name}")
                                            hf_token = st.text_input("HF Token", type="password", key=f"hf_token_{job.job_id}_{m_name}")
                                            if st.button("🚀 Push to HF", key=f"hf_push_{job.job_id}_{m_name}"):
                                                if hf_repo and hf_token:
                                                    with st.spinner("Pushing to Hugging Face..."):
                                                        # Logic similar to what was in experiments_dashboard previously
                                                        try:
                                                            import mlflow
                                                            from src.deploy.hf_deploy import deploy_to_huggingface
                                                            import tempfile
                                                            run_id = rep.get('run_id')
                                                            if run_id:
                                                                with tempfile.TemporaryDirectory() as tmp_dir:
                                                                    local_path = mlflow.artifacts.download_artifacts(run_id=run_id, dst_path=tmp_dir)
                                                                    # Check for model folder
                                                                    model_folder = os.path.join(local_path, "model")
                                                                    deploy_path = model_folder if os.path.exists(model_folder) else local_path
                                                                    url = deploy_to_huggingface(deploy_path, hf_repo, hf_token)
                                                                    st.success(f"Deployed! [View on HF Hub]({url})")
                                                            else:
                                                                st.error("No Run ID found for this model.")
                                                        except Exception as e:
                                                            st.error(f"HF Deployment failed: {e}")
                                                else:
                                                    st.warning("Please provide Repo ID and Token.")

                                        with test_col:
                                            st.markdown("**Inference Playground**")
                                            st.caption("Enter a JSON row or CSV values to test the model.")
                                            test_input = st.text_area("Input Data", "{}", key=f"test_in_{job.job_id}_{m_name}")
                                            if st.button("🔮 Predict", key=f"pred_btn_{job.job_id}_{m_name}"):
                                                try:
                                                    import json
                                                    import pandas as pd
                                                    import mlflow.sklearn
                                                    run_id = rep.get('run_id')
                                                    if run_id:
                                                        model_uri = f"runs:/{run_id}/model"
                                                        loaded_model = mlflow.sklearn.load_model(model_uri)
                                                        # Try to parse as JSON list of dicts or single dict
                                                        try:
                                                            data_raw = json.loads(test_input)
                                                            if isinstance(data_raw, dict): data_raw = [data_raw]
                                                            df_input = pd.DataFrame(data_raw)
                                                        except:
                                                            # Try CSV-like string
                                                            import io
                                                            df_input = pd.read_csv(io.StringIO(test_input))

                                                        preds = loaded_model.predict(df_input)
                                                        st.json({"prediction": preds.tolist()})
                                                        if hasattr(loaded_model, "predict_proba"):
                                                            proba = loaded_model.predict_proba(df_input)
                                                            st.json({"probabilities": proba.tolist()})
                                                    else:
                                                        st.error("No Run ID found.")
                                                except Exception as e:
                                                    st.error(f"Prediction error: {e}")

                                with r2:
                                    plots = rep.get('plots', {})
                                    if plots:
                                        plot_names = list(plots.keys())
                                        plot_tabs = st.tabs(plot_names)
                                        for pi, pn in enumerate(plot_names):
                                            with plot_tabs[pi]:
                                                ptype, pbuf = plots[pn]
                                                try:
                                                    import io as _io
                                                    st.image(_io.BytesIO(pbuf))
                                                except Exception:
                                                    st.warning(f"Could not render plot: {pn}")
                                    else:
                                        st.info("No plots available.")

                    elif job.status == JobStatus.COMPLETED:
                        cfg = job.config
                        bp = cfg.get('best_params', {})
                        ev = cfg.get('eval_metrics', {})
                        st.markdown(f"**Best Model:** `{bp.get('model_name', 'Unknown')}`")
                        if ev:
                            st.markdown("**Evaluation Metrics:**")
                            for k, v in ev.items():
                                if k != 'confusion_matrix' and isinstance(v, (int, float)):
                                    st.metric(k.upper(), f"{v:.4f}")
                        cc = cfg.get('consumption_code')
                        if cc:
                            st.divider()
                            st.markdown("**Model Consumption Code:**")
                            st.code(cc, language='python')
                    else:
                        st.info("Results will appear here when the experiment completes.")

                # ── Tab 4: MLflow Details ──
                with detail_tabs[4]:
                    if job.mlflow_run_id:
                        st.markdown(f"#### 🔍 MLflow Details (Run: `{job.mlflow_run_id}`)")
                        try:
                            # Use caching for MLflow details
                            cache = st.session_state.get('mlflow_cache', {})
                            if job.mlflow_run_id not in cache:
                                with st.spinner("Fetching MLflow data..."):
                                    cache[job.mlflow_run_id] = get_cached_run_details(job.mlflow_run_id)
                                    st.session_state['mlflow_cache'] = cache

                            rd = cache.get(job.mlflow_run_id, {"error": "No details found."})

                            if "error" in rd:
                                st.error(f"Could not load MLflow data: {rd['error']}")
                                st.markdown("---")
                                st.markdown("#### 🛠️ MLflow Troubleshooting")
                                st.info("The MLflow database seems to have a schema conflict.")
                                rcols = st.columns(2)
                                with rcols[0]:
                                    if st.button("🔌 Attempt Fix", key=f"t4_fix_{job.job_id}"):
                                        import subprocess
                                        subprocess.run(["python", "-m", "mlflow", "db", "stamp", "head", "--url", "sqlite:///mlflow.db"])
                                        st.rerun()
                                with rcols[1]:
                                    if st.button("🗑 Reset DB", key=f"t4_rst_{job.job_id}"):
                                        if os.path.exists("mlflow.db"): os.remove("mlflow.db")
                                        st.rerun()
                            else:
                                # Standard Display
                                info = rd.get("info", {})
                                cols_ml = st.columns(3)
                                cols_ml[0].metric("Status", info.get("status", "?"))
                                if info.get("start_time"):
                                    import datetime as _dt
                                    dt_val = _dt.datetime.fromtimestamp(info["start_time"] / 1000)
                                    cols_ml[1].metric("Started", dt_val.strftime("%H:%M:%S"))
                                cols_ml[2].caption(f"Experiment: **{info.get('experiment_name', '?')}**")

                                ml_tabs = st.tabs(["Parameters", "Metrics", "Tags", "Artifacts"])
                                with ml_tabs[0]: st.json(rd.get("params", {}))
                                with ml_tabs[1]:
                                    metrics_data = rd.get("metrics", {})
                                    if metrics_data:
                                        met_cols = st.columns(min(len(metrics_data), 4))
                                        for mi, (mk, mv) in enumerate(metrics_data.items()):
                                            met_cols[mi % 4].metric(mk, f"{mv:.4f}" if isinstance(mv, float) else mv)

                                        hist = rd.get("metric_history", {})
                                        if hist:
                                            metric_sel = st.selectbox("History", list(hist.keys()), key=f"hsel_t4_{job.job_id}")
                                            if metric_sel:
                                                h_df = pd.DataFrame(hist[metric_sel])
                                                st.plotly_chart(px.line(h_df, x="step", y="value"), use_container_width=True)
                                    else: st.info("No metrics.")
                                with ml_tabs[2]: st.json(rd.get("tags", {}))
                                with ml_tabs[3]:
                                    artifacts = rd.get("artifacts", [])
                                    if artifacts:
                                        for a in artifacts: st.markdown(f"📄 `{a}`")
                                    else: st.info("No artifacts logged.")

                                st.divider()
                                if st.button("🗑 Reset MLflow Database", key=f"g_rst_t4_{job.job_id}"):
                                    if os.path.exists("mlflow.db"):
                                        os.remove("mlflow.db")
                                        st.rerun()
                        except Exception as e:
                            st.error(f"Error handling MLflow data: {e}")
                    else:
                        st.info("MLflow data will be available after the first trial completes.")

                # ── Tab 5: Register Model ──
                with detail_tabs[5]:
                    if job.mlflow_run_id:
                        st.markdown("### Register this run as an Official Model")
                        reg_name = st.text_input(
                            "Model Registry Name", 
                            value=f"{job.config.get('task', 'model')}_{job.name[:20].replace(' ', '_')}",
                            key=f"reg_name_{job.job_id}"
                        )
                        if st.button("📦 Register Model", key=f"reg_btn_{job.job_id}", type="primary"):
                            with st.spinner("Registering..."):
                                success = register_model_from_run(job.mlflow_run_id, reg_name)
                            if success:
                                get_cached_registered_models.clear()  # or the other pages miss it for minutes
                                st.success(f"✅ Model **{reg_name}** registered! Check the **Model Registry & Deploy** tab.")
                            else:
                                st.error("Registration failed. Ensure the run has a logged model artifact.")

                        st.divider()
                        st.markdown("#### 📤 Export & External Deploy")
                        onnx_col, hf_col = st.columns(2)
                        with onnx_col:
                            if is_external_job and job.engine == "flaml":
                                st.caption("ONNX covers numeric columns and these learners: "
                                           "rf, extra_tree, lrl1 and lrl2.")
                                if st.button("🔌 Export to ONNX", key=f"onnx_btn_{job.job_id}"):
                                    with st.spinner("Converting to ONNX..."):
                                        try:
                                            from src.tracking.mlflow import logged_model_uri
                                            from src.ui.external import offer_flaml_onnx
                                            offer_flaml_onnx(logged_model_uri(job.mlflow_run_id), job.job_id)
                                        except Exception as e:
                                            st.error(f"ONNX Export failed: {e}")
                            elif is_external_job:
                                st.caption("Among the external engines, ONNX export only covers FLAML. Register this "
                                           "model to download it as an API bundle.")
                            elif st.button("🔌 Export to ONNX", key=f"onnx_btn_{job.job_id}"):
                                with st.spinner("Converting to ONNX..."):
                                    try:
                                        from mlflow.sklearn import load_model as ml_load_skl
                                        from src.tracking.mlflow import logged_model_uri
                                        skl_model = ml_load_skl(logged_model_uri(job.mlflow_run_id))

                                        from src.engines.classical import AutoMLTrainer
                                        t_onnx = AutoMLTrainer(task_type=job.config.get('task', 'classification'))
                                        t_onnx.best_model = skl_model

                                        # Use 1 row sample for shape inference
                                        if 'train_df' in st.session_state:
                                            sample_x = st.session_state['train_df'].drop(columns=[job.config.get('target', '')]).head(1).values
                                            export_dir = os.path.join(os.getcwd(), "tmp", "exports")
                                            os.makedirs(export_dir, exist_ok=True)
                                            out_path = os.path.join(export_dir, f"exported_model_{job.job_id}.onnx")
                                            t_onnx.export_best_model_to_onnx(X_sample=sample_x, path=out_path)
                                            with open(out_path, "rb") as f:
                                                st.download_button("📥 Click to Download ONNX", f, file_name=os.path.basename(out_path))
                                            st.success("Model converted to ONNX!")
                                        else:
                                            st.warning("Need dataset in session to infer ONNX shape.")
                                    except Exception as e:
                                        st.error(f"ONNX Export failed: {e}")

                        with hf_col:
                            hf_token = st.text_input("HF Token", type="password", key=f"hf_token_{job.job_id}")
                            hf_repo = st.text_input("HF Repo ID (e.g. user/model)", key=f"hf_repo_{job.job_id}")
                            if st.button("🤗 Push to Hugging Face", key=f"hf_btn_{job.job_id}"):
                                if not hf_token or not hf_repo:
                                    st.warning("Please provide HF token and repo ID.")
                                else:
                                    with st.spinner("Pushing to HF Hub..."):
                                        try:
                                            # Download model from MLflow to a temp directory
                                            import tempfile
                                            with tempfile.TemporaryDirectory() as tmp_dir:
                                                import mlflow
                                                from src.tracking.mlflow import logged_model_uri
                                                local_model_path = mlflow.artifacts.download_artifacts(
                                                    artifact_uri=logged_model_uri(job.mlflow_run_id), dst_path=tmp_dir)

                                                # Deploy using our utility
                                                from src.deploy.hf_deploy import deploy_to_huggingface
                                                repo_url = deploy_to_huggingface(
                                                    model_path=local_model_path,
                                                    repo_id=hf_repo,
                                                    token=hf_token,
                                                    engine=job.engine,
                                                    model_card_data={'task': job.config.get('task', 'classification'),
                                                                     'engine': job.engine}
                                                )
                                                st.success(f"Model pushed! [View on HF Hub]({repo_url})")
                                        except Exception as e:
                                            st.error(f"HF Push failed: {e}")
                    else:
                        st.info("Model registration is available after the experiment completes and logs a model to MLflow.")


    # Call the dashboard fragment
    experiments_dashboard()

    # ── Historic MLflow runs not in job manager ──
    st.divider()
    with st.expander("📚 All MLflow Runs (Historic)", expanded=False):
        try:
            runs = get_cached_all_runs()
            if not runs.empty:
                exp_names = runs['experiment_name'].unique().tolist()
                sel_exps = st.multiselect("Filter Experiments", exp_names, default=exp_names, key="hist_exp_filter")
                filt_runs = runs[runs['experiment_name'].isin(sel_exps)].sort_values('start_time', ascending=False)
                st.dataframe(filt_runs[['run_id', 'experiment_name', 'status', 'start_time']], use_container_width=True)

                run_id_sel = st.selectbox("Select Run to Register", filt_runs['run_id'].tolist(), key="hist_run_sel")
                if run_id_sel:
                    reg_name_hist = st.text_input("Registry Name", value=f"model_{run_id_sel[:6]}", key="hist_reg_name")
                    if st.button("Register Selected Run", key="hist_reg_btn"):
                        if register_model_from_run(run_id_sel, reg_name_hist):
                            get_cached_registered_models.clear()
                            st.success(f"Model {reg_name_hist} registered!")
                            st.rerun()
            else:
                st.info("No historic MLflow runs found.")
        except Exception as e:
            st.warning(f"Could not load historic runs: {e}")
