"""AutoML wizard section."""
from src.ui.common import (
    ROOT_DIR,
    AutoMLOrchestrator,
    AutoMLTrainer,
    Image,
    datalake,
    datetime,
    get_cached_dataframe,
    get_cached_datasets,
    get_cached_registered_models,
    get_cached_versions,
    get_model_details,
    mlflow,
    np,
    os,
    pd,
    px,
    st,
    time,
)
from src.ui import external
from src.ui.components import (
    prepare_multi_dataset,
    render_pipeline_header,
    render_pipeline_overview,
    render_step_info_panel,
)


def render():
    st.markdown("""
    <div class='hero-header'>
      <div class='hero-title'>🤖 AutoML &amp; Model Hub</div>
      <div class='hero-subtitle'>Automated machine learning pipeline — from raw data to a production-ready model.</div>
    </div>""", unsafe_allow_html=True)

    automl_data_mode = st.radio(
        "Data Modality",
        ["Tabular", "Computer Vision"],
        horizontal=True,
        key="automl_data_mode",
        help="Use one unified AutoML workspace and switch modes based on your data type.",
    )

    # --- UNIFIED MODE: TABULAR ---
    if automl_data_mode == "Tabular":
        # ── Step definitions ──────────────────────────────────────────
        PIPELINE_STEPS = [
            ("📂", "Data"),
            ("🎯", "Task"),
            ("🤖", "Models"),
            ("⚡", "Optimize"),
            ("🛡️", "Validate"),
            ("🔧", "Advanced"),
            ("🚀", "Submit"),
        ]

        cur_step = st.session_state.get('automl_step', 0)

        # ── Shared state container ────────────────────────────────────
        cfg = st.session_state.get('automl_config', {})

        # Smart direct step navigation (non-linear when prerequisites are met).
        def _step_prereq(step_index: int, cfg_local: dict):
            ds_ready = bool(cfg_local.get('ds_list')) and bool(cfg_local.get('selected_configs'))
            task_ready = bool(cfg_local.get('task'))
            model_source_local = cfg_local.get('model_source', 'Standard AutoML (Scikit-Learn/XGBoost/Transformers)')
            mode_sel_local = cfg_local.get('mode_selection', 'Automatic (Preset)')
            models_local = cfg_local.get('selected_models')
            model_ready = external.is_ready(cfg_local) if external.is_external(cfg_local) else (
                model_source_local != 'Standard AutoML (Scikit-Learn/XGBoost/Transformers)'
                or mode_sel_local != 'Manual (Select)'
                or bool(models_local)
            )

            if step_index == 0:
                return True, ""
            if step_index == 1:
                return ds_ready, "Configure datasets in Step 1 (Data)."
            if step_index == 2:
                return ds_ready and task_ready, "Set datasets and task before Models."
            if step_index >= 3 and external.is_external(cfg_local):
                # The engine runs its own optimization and validation, so nothing else is asked.
                return ds_ready and task_ready and model_ready, "Complete the engine settings in Step 3 (Models)."
            if step_index == 3:
                return ds_ready and task_ready and model_ready, "Complete model source/selection before Optimization."
            if step_index == 4:
                return ds_ready and task_ready and bool(cfg_local.get('optimization_mode')), "Configure optimization before Validation."
            if step_index == 5:
                return ds_ready and task_ready and bool(cfg_local.get('validation_strategy')), "Choose a validation strategy before Advanced."
            if step_index == 6:
                return ds_ready and task_ready, "Configure data/task before Submit."
            return True, ""

        def _can_jump_to(target_index: int, current_index: int, cfg_local: dict):
            if target_index <= current_index:
                return True, ""
            for idx in range(current_index + 1, target_index + 1):
                ok, reason = _step_prereq(idx, cfg_local)
                if not ok:
                    return False, reason
            return True, ""

        clicked_step = render_pipeline_header(
            PIPELINE_STEPS,
            cur_step,
            can_jump_fn=_can_jump_to,
            cfg=cfg,
            key_prefix="automl_step_hdr"
        )
        if clicked_step is not None and clicked_step != cur_step:
            can_jump, jump_reason = _can_jump_to(clicked_step, cur_step, cfg)
            if can_jump:
                st.session_state['automl_config'] = cfg
                st.session_state['automl_step'] = clicked_step
                st.rerun()
            else:
                st.warning(f"Smart jump blocked: {jump_reason}")

        # ── Defaults that need to exist before any step ────────────────
        task                = cfg.get('task', 'classification')
        trainer_temp        = AutoMLTrainer(task_type=task)
        available_models    = trainer_temp.get_available_models()
        selected_models     = cfg.get('selected_models', None)
        training_preset     = cfg.get('training_preset', 'medium')
        training_strategy   = cfg.get('training_strategy', 'Automatic')
        manual_params       = cfg.get('manual_params', None)
        validation_strategy = cfg.get('validation_strategy', 'auto')
        validation_params   = cfg.get('validation_params', {})
        optimization_metric = cfg.get('optimization_metric', 'accuracy')
        selected_opt_mode   = cfg.get('optimization_mode', 'bayesian')
        n_trials            = cfg.get('n_trials', None)
        timeout_per_model   = cfg.get('timeout', None)
        total_time_budget   = cfg.get('time_budget', None)
        early_stopping      = cfg.get('early_stopping', 10)
        random_seed_config  = cfg.get('random_state', 42)
        ensemble_config     = cfg.get('ensemble_config', {})
        selected_nlp_cols   = cfg.get('selected_nlp_cols', [])
        nlp_config_automl   = cfg.get('nlp_config', {})
        enable_stability    = cfg.get('enable_stability', False)
        selected_stability_tests = cfg.get('stability_tests', [])
        target_pre          = cfg.get('target', None)
        date_col_pre        = cfg.get('date_col', None)
        selected_configs    = cfg.get('selected_configs', [])
        model_source        = cfg.get('model_source', 'Standard AutoML (Scikit-Learn/XGBoost/Transformers)')
        sample_df           = None
        embedding_model     = cfg.get('nlp_config', {}).get('embedding_model', 'all-MiniLM-L6-v2')

        # ════════════════════════════════════════════════════════════════
        # STEP 0 — Data Source
        # ════════════════════════════════════════════════════════════════
        if cur_step == 0:
            _col_main, _col_track = st.columns([3, 1])
            with _col_track:
                render_pipeline_overview(PIPELINE_STEPS, cur_step)
            with _col_main:
              st.markdown("<h3 style='margin-bottom:4px;'>📂 Step 1 — Data Source</h3>", unsafe_allow_html=True)
              render_step_info_panel(
                  "Data Source",
                  "Select one or more datasets from your Data Lake to train on. You can mix multiple datasets — they will be concatenated during loading. Configure the train/test split ratio for each dataset individually.",
                  ["Use 70-80% for training", "Preview data before selecting target", "Multiple datasets are concatenated"]
              )

              available_datasets = get_cached_datasets()
              if not available_datasets:
                  st.markdown("""
                  <div class='ui-card' style='text-align:center;padding:32px;'>
                      <h2 style='color:#8b949e;margin-bottom:12px;'>🗄️ Your Data Lake is empty</h2>
                      <p style='color:#8b949e;font-size:0.95rem;margin-bottom:24px;'>Please upload or connect a dataset in the <b>Data Ingestion</b> tab first.</p>
                  </div>""", unsafe_allow_html=True)
              else:
                  sel_ds_list = st.multiselect(
                      "📚 Select Dataset(s)", available_datasets, 
                      default=cfg.get('ds_list', []), key="wiz_ds_multi"
                  )
                  cfg['ds_list'] = sel_ds_list

                  target_pre_w  = None
                  date_col_pre_w= None

                  if sel_ds_list:
                      # Sample preview from first dataset
                      try:
                          first_ds  = sel_ds_list[0]
                          first_ver = get_cached_versions(first_ds)[0]
                          sample_df = get_cached_dataframe(first_ds, first_ver, nrows=200)

                          with st.expander("👁️ Data Preview", expanded=True):
                              st.dataframe(sample_df.head(5), use_container_width=True)

                          # ── Data Profiling Charts ──
                          with st.expander("📊 Data Profile", expanded=True):
                              _pc1, _pc2 = st.columns(2)
                              with _pc1:
                                  dtype_counts = sample_df.dtypes.apply(lambda d: 'Numeric' if pd.api.types.is_numeric_dtype(d) else ('DateTime' if pd.api.types.is_datetime64_any_dtype(d) else 'Categorical')).value_counts()
                                  fig_dtype = px.pie(
                                      values=dtype_counts.values, names=dtype_counts.index,
                                      title="Feature Types",
                                      color_discrete_sequence=['#2f80ed','#8b5cf6','#27ae60'],
                                      hole=0.45
                                  )
                                  fig_dtype.update_layout(
                                      paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                                      font_color='#e6edf3', title_font_size=13, margin=dict(t=40,b=10,l=10,r=10),
                                      legend=dict(font=dict(size=10))
                                  )
                                  st.plotly_chart(fig_dtype, use_container_width=True)
                              with _pc2:
                                  missing_pct = (sample_df.isnull().sum() / len(sample_df) * 100).sort_values(ascending=True)
                                  missing_pct = missing_pct[missing_pct > 0]
                                  if not missing_pct.empty:
                                      fig_miss = px.bar(
                                          x=missing_pct.values, y=missing_pct.index,
                                          orientation='h', title="Missing Values (%)",
                                          color=missing_pct.values,
                                          color_continuous_scale=['#27ae60','#f59e0b','#ef4444']
                                      )
                                      fig_miss.update_layout(
                                          paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                                          font_color='#e6edf3', title_font_size=13, margin=dict(t=40,b=10,l=10,r=10),
                                          showlegend=False, coloraxis_showscale=False
                                      )
                                      st.plotly_chart(fig_miss, use_container_width=True)
                                  else:
                                      st.markdown("""
                                      <div style='text-align:center;padding:30px;'>
                                        <div style='font-size:2rem;'>✅</div>
                                        <div style='color:#27ae60;font-weight:600;margin-top:8px;'>No Missing Values</div>
                                        <div style='color:#8b949e;font-size:0.8rem;'>Dataset is complete!</div>
                                      </div>""", unsafe_allow_html=True)

                          col_ta, col_dc = st.columns(2)
                          with col_ta:
                              task_tmp = cfg.get('task', 'classification')
                              unsup_targetless_tasks = ["clustering", "ts_clustering", "anomaly_detection", "density_estimation", "association_rules"]
                              if task_tmp not in unsup_targetless_tasks:
                                  if task_tmp in ["multi_label", "multi_task", "multi_regression", "survival_analysis", "uplift_modeling"]:
                                      default_targets = [c for c in sample_df.columns[-2:] if c in sample_df.columns]
                                      _mt_label = {
                                          'multi_label': 'Multi-Label',
                                          'multi_task': 'Multi-Task',
                                          'multi_regression': 'Multi-Output Regression',
                                          'survival_analysis': 'Survival - first column is duration, second is the event flag',
                                          'uplift_modeling': 'Uplift - first column is treatment, second is the outcome',
                                      }[task_tmp]
                                      target_pre_w = st.multiselect(
                                          f"🎯 Target Columns ({_mt_label})",
                                          sample_df.columns.tolist(),
                                          default=cfg.get('target', default_targets if default_targets else []),
                                          key="wizard_target_multi"
                                      )
                                      cfg['target'] = target_pre_w
                                  else:
                                      default_target_idx = max(0, len(sample_df.columns) - 1)
                                      target_pre_w = st.selectbox(
                                          "🎯 Target Column",
                                          sample_df.columns.tolist(),
                                          index=default_target_idx,
                                          key="wizard_target"
                                      )
                                      cfg['target'] = target_pre_w

                          # Data Characteristics Section
                          st.markdown("##### 📊 Data Characteristics", unsafe_allow_html=True)
                          col_char_ts, col_char_nlp = st.columns(2)
                          with col_char_ts:
                              is_ts = st.checkbox(
                                  "📅 Contains Temporal / Time Series Data",
                                  value=cfg.get('is_time_series', False) or task_tmp in ('forecast', 'forecast_classification', 'ts_clustering'),
                                  help="Enable to extract date features and apply chronological validation.",
                                  key="wiz_is_ts"
                              )
                              cfg['is_time_series'] = is_ts
                          with col_char_nlp:
                              is_nlp = st.checkbox(
                                  "📝 Contains Text / NLP Data",
                                  value=cfg.get('is_nlp', False) or bool(cfg.get('selected_nlp_cols', [])),
                                  help="Enable to select text columns for NLP preprocessing.",
                                  key="wiz_is_nlp"
                              )
                              cfg['is_nlp'] = is_nlp

                          col_opts1, col_opts2 = st.columns(2)
                          with col_opts1:
                              if cfg.get('is_time_series', False) or task_tmp in ('forecast', 'forecast_classification', 'ts_clustering'):
                                  date_col_pre_w = st.selectbox("📅 Date Column", sample_df.columns, key="wizard_date")
                                  cfg['date_col'] = date_col_pre_w
                                  if task_tmp in ('forecast', 'forecast_classification'):
                                      horizon_pre_w = st.number_input("⏳ Forecast Horizon", min_value=1, value=cfg.get('forecast_horizon', 1), key="wizard_horizon")
                                      cfg['forecast_horizon'] = horizon_pre_w
                                  if task_tmp == 'ts_clustering':
                                      ts_cluster_cfg = cfg.get('ts_clustering_config', {}) or {}
                                      numeric_cols_pre = sample_df.select_dtypes(include=['int64', 'float64', 'int32', 'float32']).columns.tolist()
                                      ts_series_col = st.selectbox(
                                          "🌀 Series Column to Window",
                                          numeric_cols_pre if numeric_cols_pre else sample_df.columns.tolist(),
                                          index=0 if numeric_cols_pre else None,
                                          help="The numeric series that will be segmented into sliding windows for clustering.",
                                          key="wizard_ts_series_col"
                                      )
                                      ts_window = st.number_input("🪟 Window Size", min_value=2, max_value=500, value=int(ts_cluster_cfg.get('window_size', 12)), key="wizard_ts_window")
                                      ts_step = st.number_input("👣 Window Step (stride)", min_value=1, max_value=100, value=int(ts_cluster_cfg.get('step', 1)), key="wizard_ts_step")
                                      cfg['ts_clustering_config'] = {'series_col': ts_series_col, 'window_size': ts_window, 'step': ts_step}
                          with col_opts2:
                              if cfg.get('is_nlp', False):
                                  nlp_cols_w = st.multiselect(
                                      "📝 Text Column(s) for NLP Processing",
                                      [c for c in sample_df.columns if c != cfg.get('target')],
                                      default=cfg.get('selected_nlp_cols', []),
                                      key="wizard_nlp_cols"
                                  )
                                  cfg['selected_nlp_cols'] = nlp_cols_w
                      except Exception as e:
                          st.error(f"Error loading preview: {e}")

                      # Per-dataset version + split config
                      new_configs = []

                      st.markdown("#### Schema Configuration", unsafe_allow_html=True)
                      st.info("Adjust the automatically inferred data types. Uncheck columns that should be ignored during training.")

                      schema_df = pd.DataFrame({
                          "Include": [True] * len(sample_df.columns),
                          "Column Name": sample_df.columns,
                          "Type": [str(t) for t in sample_df.dtypes],
                          "Sample Values": [str(sample_df[c].iloc[0]) if len(sample_df) > 0 else "" for c in sample_df.columns]
                      })

                      edited_schema = st.data_editor(
                          schema_df,
                          column_config={
                              "Include": st.column_config.CheckboxColumn("Include", help="Include in training?", default=True),
                              "Type": st.column_config.SelectboxColumn("Type", help="Hide Pandas type", options=["object", "int64", "float64", "bool", "datetime64[ns]"]),
                          },
                          disabled=["Column Name", "Sample Values"],
                          hide_index=True,
                          key="wizard_schema_editor"
                      )
                      # Map back to expected keys in schema_overrides
                      overrides = edited_schema.to_dict('records')
                      cfg['schema_overrides'] = overrides

                      st.markdown("#### Global Dataset Holdout (Final Evaluation)", unsafe_allow_html=True)
                      split_strategy = st.radio(
                          "Holdout Mapping Mode", 
                          ["Random", "Chronological", "Manual (Pre-defined split column)"],
                          horizontal=True,
                          key="wizard_split_strat"
                      )
                      cfg['split_strategy'] = split_strategy

                      ds_cols = st.columns(min(len(sel_ds_list), 3))
                      for i, ds_name in enumerate(sel_ds_list):
                          with ds_cols[i % 3]:
                              versions = get_cached_versions(ds_name)
                              ver = st.selectbox(f"📌 Version — {ds_name}", versions, key=f"wiz_ver_{ds_name}")

                              # Render split progress bar logic based on images
                              split = st.slider(
                                  f"% Train — {ds_name}", 10, 100, 80, 
                                  key=f"wiz_split_{ds_name}",
                                  help="Global Holdout: This defines the absolute test set (shards/rows) used ONLY for final evaluation after the entire AutoML training finishes. (Internal cross-validation is configured in Step 5)."
                              )

                              st.markdown(f"**Split visual:** <span style='color:#2f80ed'>Training: {split}%</span> | <span style='color:#f59e0b'>Validation: {int((100-split)/2)}%</span> | <span style='color:#8b5cf6'>Testing: {100-split-int((100-split)/2)}%</span>", unsafe_allow_html=True)

                              if split_strategy == "Chronological":
                                  time_col = st.selectbox(f"Time Column for {ds_name}", sample_df.columns, key=f"wiz_time_{ds_name}")
                                  new_configs.append({'name': ds_name, 'version': ver, 'split': split, 'time_column': time_col, 'split_strategy': split_strategy})
                              elif split_strategy == "Manual (Pre-defined split column)":
                                  manual_col = st.selectbox(f"Split Flag Column for {ds_name}", sample_df.columns, key=f"wiz_manual_{ds_name}")
                                  new_configs.append({'name': ds_name, 'version': ver, 'split': split, 'manual_split_column': manual_col, 'split_strategy': split_strategy})
                              else:
                                  new_configs.append({'name': ds_name, 'version': ver, 'split': split, 'split_strategy': split_strategy})
                      cfg['selected_configs'] = new_configs
                      st.markdown('<br>', unsafe_allow_html=True)

                      data_ready = bool(sel_ds_list)
                      col_nav_fwd, _ = st.columns([1, 4])
                      with col_nav_fwd:
                          if st.button("Next: Define Task →", type="primary", key="step0_next", disabled=not data_ready):
                              st.session_state['automl_step'] = 1
                              st.session_state['automl_config'] = cfg
                              st.rerun()
                  else:
                      st.info("ℹ️ Select at least one dataset above to continue.")


        # ════════════════════════════════════════════════════════════════
        # STEP 1 — Task Type & Learning Mode
        # ════════════════════════════════════════════════════════════════
        elif cur_step == 1:
            _col_main, _col_track = st.columns([3, 1])
            with _col_track:
                render_pipeline_overview(PIPELINE_STEPS, cur_step)
            with _col_main:
              st.markdown("<h3 style='margin-bottom:4px;'>🎯 Step 2 — Task &amp; Learning Type</h3>", unsafe_allow_html=True)
              render_step_info_panel(
                  "Task Type",
                  "Choose the type of ML problem you want to solve. The task type determines which models, metrics, and optimization strategies are available in the next steps.",
                                    ["Classification for label prediction", "Ranking for ordered relevance", "Multi-Label for multiple targets per row"]
              )

            SUPERVISED_TASKS = [
                ("classification",    "🎯", "Classification",    "Predict a category or label"),
                ("regression",        "📈", "Regression",        "Predict a continuous value (Gaussian, Poisson, Gamma, Tweedie)"),
                ("survival_analysis", "⏱️", "Survival Analysis",  "Predict time-to-event with right-censoring (Cox C-Index)"),
                ("uplift_modeling",   "📊", "Uplift Modeling",    "Predict Individual Treatment Effect (ITE / Qini Score)"),
                ("forecast",          "⏳", "Forecast",          "Forecast future values from historical sequences"),
                ("forecast_classification", "🔮", "Forecast Classification", "Predict the future class/state of a sequence (e.g. up/down, regime)"),
                ("ranking",           "🥇", "Ranking",           "Score items to optimize ordering relevance"),
                ("multi_label",       "🏷️", "Multi-Label",       "Predict multiple target labels per row"),
                ("multi_task",        "🔗", "Multi-Task",        "Predict multiple multi-class target columns simultaneously"),
                ("multi_regression",  "🧮", "Multi-Output Regression", "Predict multiple continuous target columns simultaneously (multivariate regression)"),
            ]
            UNSUP_TASKS = [
                ("clustering",               "🔵", "Clustering",               "Discover natural groups in data"),
                ("ts_clustering",            "🌀", "TS Clustering",            "Cluster time-series windows/regimes by temporal behavior"),
                ("anomaly_detection",        "🚨", "Anomaly Detection",        "Cross-Paradigm Objective: Isolation, LOF, Gaussian Envelope, OneClassSVM, Z-Score, MAD, Mahalanobis, HBOS, KNN, PCA and Rolling Residuals"),
                ("density_estimation",       "🌫️", "Density Estimation",       "Model the probability density of data (KDE, Gaussian Mixture, Histogram) — works for tabular, time series and NLP"),
                ("dimensionality_reduction", "🔻", "Dimensionality Reduction", "Compress features intelligently (PCA, SVD, LDA, NCA, PLS)"),
                ("association_rules",        "🧩", "Association Rules",        "Discover co-occurrence patterns and rules"),
            ]

            paradigm_index = 0
            if cfg.get('semi_supervised', False):
                paradigm_index = 1
            elif cfg.get('task', 'classification') in [t[0] for t in UNSUP_TASKS]:
                paradigm_index = 2

            learn_type = st.radio(
                "Learning Paradigm",
                ["Supervised", "Semi-Supervised", "Unsupervised"],
                index=paradigm_index,
                horizontal=True,
                key="wiz_learn_type"
            )

            if learn_type == "Semi-Supervised":
                cfg['semi_supervised'] = True
                cfg['task'] = 'classification'
                task_list = [("classification", "🎯", "Classification", "Predict a category using labeled and unlabeled data")]
            else:
                cfg['semi_supervised'] = False
                task_list = SUPERVISED_TASKS if learn_type == "Supervised" else UNSUP_TASKS

            data_type_opts = ["Tabular", "Sequential", "Text", "Multimodal"]
            current_dt_label = "Tabular"
            if cfg.get('data_type') == 'sequential': current_dt_label = "Sequential"
            elif cfg.get('data_type') == 'text': current_dt_label = "Text"
            elif cfg.get('data_type') == 'multimodal': current_dt_label = "Multimodal"

            data_type_sel = st.radio(
                "Data Type",
                data_type_opts,
                index=data_type_opts.index(current_dt_label),
                horizontal=True,
                key="wiz_data_type",
                help="Multimodal mixes numbers, categories, text and images in one table. "
                     "Only an external engine (AutoGluon) trains it."
            )

            if data_type_sel == "Sequential":
                cfg['data_type'] = 'sequential'
            elif data_type_sel == "Text":
                cfg['data_type'] = 'text'
            elif data_type_sel == "Multimodal":
                cfg['data_type'] = 'multimodal'
            else:
                cfg['data_type'] = 'tabular'

            current_task = cfg.get('task', task_list[0][0])
            if current_task not in [t[0] for t in task_list]:
                current_task = task_list[0][0]

            st.markdown('<br>', unsafe_allow_html=True)
            cols_t = st.columns(len(task_list))
            for i, (tid, ticon, tname, tdesc) in enumerate(task_list):
                with cols_t[i]:
                    is_sel = (tid == current_task)
                    border_style = "border: 2px solid #2f80ed; background: linear-gradient(135deg,rgba(47,128,237,0.1),rgba(139,92,246,0.1));" if is_sel else ""
                    st.markdown(f"""
                    <div class='task-card {"selected" if is_sel else ""}' style='{border_style}'>
                      <div class='task-icon'>{ticon}</div>
                      <div class='task-name'>{tname}</div>
                      <div class='task-desc'>{tdesc}</div>
                    </div>""", unsafe_allow_html=True)
                    if st.button(f"{'✓ Selected' if is_sel else 'Select'}", key=f"task_btn_{tid}"):
                        cfg['task'] = tid
                        st.session_state['automl_config'] = cfg
                        st.rerun()

            cfg['task'] = current_task
            task = current_task
            cfg['training_strategy'] = st.radio(
                "Hyperparameter Mode",
                ["Automatic", "Manual"],
                index=0 if cfg.get('training_strategy', 'Automatic') == 'Automatic' else 1,
                horizontal=True,
                help="Automatic: Optuna finds the best params. Manual: You define them.",
                key="wiz_hp_mode"
            )

            # Manual HP configuration moved from Step 3 to Step 2
            if cfg.get('training_strategy') == 'Manual':
                eff_models = cfg.get('selected_models') or available_models
                trainer_hp_wiz = AutoMLTrainer(task_type=task)
                st.markdown("---")
                st.markdown("#### ⚙️ Manual Hyperparameter Configuration")
                ref_model_hp = st.selectbox("Algorithm to Configure", eff_models, key="wiz_step2_manual_model")
                hp_schema = trainer_hp_wiz.get_model_params_schema(ref_model_hp)
                if hp_schema:
                    st.info(f"Define fixed parameters for `{ref_model_hp}`. These will be used instead of Optuna optimization.")
                    mp_step2 = {}
                    cols_hp2 = st.columns(3)
                    for hpi, (hp_name, hp_cfg) in enumerate(hp_schema.items()):
                        with cols_hp2[hpi % 3]:
                            if hp_cfg[0] == 'int':
                                mp_step2[hp_name] = st.number_input(hp_name, hp_cfg[1], hp_cfg[2], hp_cfg[3], key=f"wiz_step2_{hp_name}")
                            elif hp_cfg[0] == 'float':
                                mp_step2[hp_name] = st.number_input(hp_name, hp_cfg[1], hp_cfg[2], hp_cfg[3], format="%.4f", key=f"wiz_step2_{hp_name}")
                            elif hp_cfg[0] == 'list':
                                options_hp, p_def_hp = hp_cfg[1], hp_cfg[2]
                                mp_step2[hp_name] = st.selectbox(hp_name, options_hp, index=options_hp.index(p_def_hp) if p_def_hp in options_hp else 0, key=f"wiz_step2_{hp_name}")
                    cfg['manual_params'] = mp_step2
                else:
                    st.info(f"No manual parameters available for `{ref_model_hp}`. Using system defaults.")
                    cfg['manual_params'] = {}

            st.markdown('<br>', unsafe_allow_html=True)
            col_back, col_fwd, _ = st.columns([1, 1, 5])
            with col_back:
                if st.button("← Back", key="step1_back"):
                    st.session_state['automl_step'] = 0
                    st.session_state['automl_config'] = cfg
                    st.rerun()
            with col_fwd:
                if st.button("Next: Select Models →", type="primary", key="step1_next"):
                    st.session_state['automl_step'] = 2
                    st.session_state['automl_config'] = cfg
                    st.rerun()

        # ════════════════════════════════════════════════════════════════
        # ════════════════════════════════════════════════════════════════
        # STEP 2 — Model Selection
        # ════════════════════════════════════════════════════════════════
        elif cur_step == 2:
            task = cfg.get('task', 'classification')
            trainer_temp = AutoMLTrainer(task_type=task)
            available_models = trainer_temp.get_available_models()

            _col_main, _col_track = st.columns([3, 1])
            with _col_track:
                render_pipeline_overview(PIPELINE_STEPS, cur_step)
            with _col_main:
                st.markdown("<h3 style='margin-bottom:4px;'>🤖 Step 3 — Model Selection</h3>", unsafe_allow_html=True)
                render_step_info_panel(
                    "Model Selection",
                    "Choose which algorithms will compete in the search. You can allow AutoML to explore all available models automatically (recommended for beginners) or hand-pick specific algorithms to focus the search.",
                    ["'Automatic' tests all models", "Manual selection = faster runs", "Ensemble combines multiple models"]
                )

            source_options = ["Standard AutoML (Scikit-Learn/XGBoost/Transformers)", external.MODEL_SOURCE,
                              "Model Registry (Registered)", "Local Upload (.pkl)"]
            if cfg.get('data_type') == 'multimodal':
                source_options = [external.MODEL_SOURCE]
            current_source = cfg.get('model_source')
            model_source = st.radio(
                "Model Source",
                source_options,
                index=source_options.index(current_source) if current_source in source_options else 0,
                horizontal=True,
                key="wiz_model_source"
            )
            cfg['model_source'] = model_source

            if model_source == external.MODEL_SOURCE:
                external.render_engine_settings(cfg, get_cached_datasets, get_cached_versions, datalake.base_path)

            elif model_source == "Standard AutoML (Scikit-Learn/XGBoost/Transformers)":
                # ── Model Selection Mode ──────────────────────────────────────
                st.markdown("<br>", unsafe_allow_html=True)

                # NOTE: "Custom Ensemble Builder" is now merged into "Manual (Select)"
                # In Automatic mode, the system auto-configures ensembles based on Training Focus.
                mode_selection = st.radio(
                    "Selection Mode",
                    ["Automatic (Preset)", "Manual (Select)"],
                    index=0 if cfg.get('mode_selection', 'Automatic (Preset)') not in ["Manual (Select)"] else 1,
                    horizontal=True,
                    key="wiz_mode_sel",
                    help="Automatic: AutoML explores all models using the Training Focus below. Manual: hand-pick specific models and optionally define your own ensemble combinations."
                )
                cfg['mode_selection'] = mode_selection

                # Models that are training METHODS, not standalone estimators — excluded from user-facing model list
                _ENSEMBLE_METHODS = {"custom_voting", "custom_stacking", "custom_bagging", "bagging", "voting_ensemble", "stacking_ensemble"}

                if mode_selection == "Manual (Select)":
                    # Build candidate list: all available models minus pure ensemble-method keys
                    _tmp_trainer = AutoMLTrainer(
                        task_type=task,
                        use_ensemble=cfg.get("use_ensemble", True),
                        use_deep_learning=cfg.get("use_deep_learning", True)
                    )
                    _all_candidates = _tmp_trainer.get_available_models()
                    _model_candidates = [m for m in _all_candidates if m not in _ENSEMBLE_METHODS]

                    st.markdown("<p style='font-size:0.8rem;color:#8b949e;'>Select specific models to include in the search space. Hand-picked models will always be trained regardless of global filters.</p>", unsafe_allow_html=True)
                    _prev_sel = cfg.get("selected_models") or []
                    _prev_plain = [m for m in _prev_sel if m not in _ENSEMBLE_METHODS]
                    sel_models = st.multiselect(
                        "Choose Models",
                        _model_candidates,
                        default=[m for m in _prev_plain if m in _model_candidates] or _model_candidates[:2],
                        key="wiz_sel_models"
                    )
                    cfg["selected_models"] = sel_models if sel_models else None
                else:
                    # Automatic mode — no manual model list needed
                    cfg["selected_models"] = None

                # ── Training Focus selector (shown for both modes) ────────────
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("<p style='font-weight:600;margin-bottom:6px;'>Training Focus</p>", unsafe_allow_html=True)
                task_supports_ensembles = task not in [
                    "ranking", "multi_label", "multi_regression", "multi_task", "association_rules",
                    "clustering", "ts_clustering", "anomaly_detection", "density_estimation",
                    "dimensionality_reduction", "forecast", "survival_analysis", "uplift_modeling",
                ]
                if task_supports_ensembles:
                    FOCUS_OPTIONS = [
                        ("single",        "🎯", "Single Models",   "Train individual models only. Faster, simpler, easier to interpret."),
                        ("ensemble_only", "🏗️", "Custom Ensembles","Only train Custom Voting/Stacking/Bagging. Good if base models are already tuned."),
                        ("both",          "🏆", "Both (Full)",     "Train all models including ensembles. Maximum accuracy but takes longer."),
                    ]
                else:
                    st.info("This task currently runs in single-model mode (ensemble search is disabled).")
                    FOCUS_OPTIONS = [
                        ("single", "🎯", "Single Models", "Recommended and fully supported for this task type."),
                    ]
                    cfg["custom_ensembles"] = []

                cur_focus = cfg.get("ensemble_mode", "both" if task_supports_ensembles else "single")
                if not task_supports_ensembles:
                    cur_focus = "single"

                focus_cols = st.columns(len(FOCUS_OPTIONS))
                for i, (fid, ficon, fname, fdesc) in enumerate(FOCUS_OPTIONS):
                    with focus_cols[i]:
                        is_sel = (fid == cur_focus)
                        border = "border: 2px solid #27ae60; background:linear-gradient(135deg,rgba(39,174,96,0.1),rgba(39,174,96,0.05));" if is_sel else ""
                        st.markdown(f"""
                        <div class='task-card' style='min-height:130px;{border}'>
                          <div class='task-icon'>{ficon}</div>
                          <div class='task-name'>{fname}</div>
                          <div class='task-desc'>{fdesc}</div>
                        </div>""", unsafe_allow_html=True)
                        if st.button(f"{'Selected' if is_sel else 'Select'}", key=f"focus_{fid}"):
                            cfg["ensemble_mode"] = fid
                            cfg["use_ensemble"] = (fid != "single")
                            st.session_state["automl_config"] = cfg
                            st.rerun()
                cfg["ensemble_mode"] = cur_focus
                cfg["use_ensemble"] = task_supports_ensembles and (cur_focus != "single")

                # ── Deep Learning selector ────────────────────────────────────
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("<p style='font-weight:600;margin-bottom:6px;'>Deep Learning Models</p>", unsafe_allow_html=True)
                DL_OPTIONS = [
                    ("classic", "📊", "Classic ML Only",      "Tree-based models, linear models, SVM, KNN. Fast training, low resource usage."),
                    ("deep",    "🧠", "Include Deep Learning", "Also search Neural Networks (MLP) and Transformers (BERT, etc.). Much slower but may outperform for NLP/complex tabular."),
                ]
                cur_dl = "deep" if cfg.get("use_deep_learning", True) else "classic"
                dl_cols = st.columns(2)
                for i, (did, dicon, dname, ddesc) in enumerate(DL_OPTIONS):
                    with dl_cols[i]:
                        is_sel = (did == cur_dl)
                        border = "border: 2px solid #8b5cf6; background:linear-gradient(135deg,rgba(139,92,246,0.1),rgba(139,92,246,0.05));" if is_sel else ""
                        st.markdown(f"""
                        <div class='task-card' style='min-height:110px;{border}'>
                          <div class='task-icon'>{dicon}</div>
                          <div class='task-name'>{dname}</div>
                          <div class='task-desc'>{ddesc}</div>
                        </div>""", unsafe_allow_html=True)
                        if st.button(f"{'Selected' if is_sel else 'Select'}", key=f"dl_{did}"):
                            cfg["use_deep_learning"] = (did == "deep")
                            st.session_state["automl_config"] = cfg
                            st.rerun()
                cfg["use_deep_learning"] = (cur_dl == "deep")

                # ── Per-Model Preprocessing (Scaling Overrides) ─────────────
                st.markdown("<br>", unsafe_allow_html=True)
                with st.expander("🧰 Per-Model Feature Scaling (Advanced)", expanded=False):
                    st.caption(
                        "Override the global numeric scaling applied to individual models. "
                        "'inherit (global)' keeps the scaling defined in Advanced Settings → Preprocessing."
                    )
                    _scale_opts = ["inherit (global)", "none", "standard", "minmax", "robust", "maxabs", "quantile", "power"]
                    _cur_overrides = cfg.get("scaler_overrides", {}) or {}
                    _ov_models = [m for m in (cfg.get("selected_models") or available_models) if m not in _ENSEMBLE_METHODS]
                    if _ov_models:
                        new_overrides = {}
                        _ov_cols = st.columns(2)
                        for oi, om in enumerate(_ov_models):
                            with _ov_cols[oi % 2]:
                                cur_val = _cur_overrides.get(om, "inherit (global)")
                                sel_val = st.selectbox(
                                    f"Scaling — {om}",
                                    _scale_opts,
                                    index=_scale_opts.index(cur_val) if cur_val in _scale_opts else 0,
                                    key=f"wiz_scale_ov_{om}"
                                )
                                if sel_val != "inherit (global)":
                                    new_overrides[om] = sel_val
                        cfg["scaler_overrides"] = new_overrides
                    else:
                        st.info("Select models first to configure per-model scaling.")

                # ── Custom Ensemble Builder — only in Manual mode + when focus involves ensembles ──
                # In Automatic (Preset) mode, ensembles are configured automatically by the engine.
                if mode_selection == "Manual (Select)" and cur_focus != "single":
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown("""
                    <div class='ui-card' style='padding:14px;margin-bottom:12px;'>
                      <div style='font-weight:600;margin-bottom:4px;'>
                        🏗️ Custom Ensembles
                        <span style='font-size:0.75rem;color:#8b949e;font-weight:400;'>(optional)</span>
                      </div>
                      <div style='color:#8b949e;font-size:0.8rem;'>
                        Add one or more ensemble methods to combine your selected base models.
                        You can add multiple ensembles with different configurations.
                      </div>
                    </div>""", unsafe_allow_html=True)

                    # Initialise list in config
                    if "custom_ensembles" not in cfg or not isinstance(cfg.get("custom_ensembles"), list):
                        cfg["custom_ensembles"] = []

                    # Build base model options for ensembles
                    _ens_base_trainer = AutoMLTrainer(task_type=task, use_deep_learning=cfg.get("use_deep_learning", True))
                    _ens_base_candidates = [m for m in _ens_base_trainer.get_available_models() if m not in _ENSEMBLE_METHODS]

                    # Render existing ensemble entries
                    ensembles_to_keep = []
                    for ei, ens in enumerate(cfg["custom_ensembles"]):
                        ecol1, ecol2 = st.columns([5, 1])
                        with ecol1:
                            if ens["type"] == "voting":
                                ens_label = f"**#{ei+1} Voting** — Models: `{', '.join(ens.get('models', []))}` | Voting: `{ens.get('voting_type', 'soft')}`"
                            elif ens["type"] == "stacking":
                                ens_label = f"**#{ei+1} Stacking** — Models: `{', '.join(ens.get('models', []))}` | Meta: `{ens.get('meta_model', '')}`"
                            else:
                                ens_label = f"**#{ei+1} Bagging** — Base: `{ens.get('base_estimator', 'decision_tree')}`"
                            st.markdown(ens_label)
                        with ecol2:
                            if st.button("🗑️ Remove", key=f"ens_remove_{ei}"):
                                cfg["custom_ensembles"] = [e for j, e in enumerate(cfg["custom_ensembles"]) if j != ei]
                                st.session_state["automl_config"] = cfg
                                st.rerun()
                            else:
                                ensembles_to_keep.append(ens)
                    cfg["custom_ensembles"] = ensembles_to_keep

                    # Form to add a new ensemble
                    with st.expander("➕ Add Custom Ensemble", expanded=len(cfg["custom_ensembles"]) == 0):
                        new_ens_type = st.selectbox(
                            "Ensemble Type",
                            ["Voting", "Stacking", "Bagging"],
                            key="wiz_new_ens_type"
                        )
                        new_ens_cfg = {"type": new_ens_type.lower()}

                        if new_ens_type in ("Voting", "Stacking"):
                            new_sel_base = st.multiselect(
                                "Base Estimators",
                                _ens_base_candidates,
                                default=_ens_base_candidates[:3] if len(_ens_base_candidates) >= 3 else _ens_base_candidates,
                                key="wiz_new_base_models"
                            )
                            if len(new_sel_base) < 2:
                                st.warning("⚠️ Select at least 2 base models.")
                            new_ens_cfg["models"] = new_sel_base

                            if new_ens_type == "Voting":
                                new_voting_type = st.selectbox(
                                    "Voting Type",
                                    ["soft", "hard"] if task == "classification" else ["soft"],
                                    key="wiz_new_vote_type"
                                )
                                new_use_wts = st.checkbox("Weighted Voting", key="wiz_new_use_weights")
                                new_voting_weights = None
                                if new_use_wts:
                                    wts_str = st.text_input(
                                        "Weights (comma-separated)",
                                        value=",".join(["1.0"] * len(new_sel_base)),
                                        key="wiz_new_weights"
                                    )
                                    try:
                                        new_voting_weights = [float(w.strip()) for w in wts_str.split(",")]
                                    except Exception:
                                        st.error("Invalid weights format.")
                                new_ens_cfg["voting_type"] = new_voting_type
                                new_ens_cfg["voting_weights"] = new_voting_weights
                            else:  # Stacking
                                _meta_opts = ["logistic_regression", "random_forest", "xgboost", "ridge", "linear_regression"]
                                if task == "classification":
                                    _meta_opts = [m for m in _meta_opts if m not in ["linear_regression", "ridge"]]
                                else:
                                    _meta_opts = [m for m in _meta_opts if m not in ["logistic_regression"]]
                                if not _meta_opts:
                                    _meta_opts = ["random_forest"]
                                new_meta = st.selectbox("Meta-Model (Final Estimator)", _meta_opts, key="wiz_new_meta_model")
                                new_ens_cfg["meta_model"] = new_meta

                        else:  # Bagging
                            _bag_base_opts = ["decision_tree", "logistic_regression", "knn", "svm", "extra_trees"]
                            new_bag_base = st.selectbox("Base Estimator", _bag_base_opts, key="wiz_new_bag_base")
                            new_ens_cfg["base_estimator"] = new_bag_base

                        if st.button("✅ Add This Ensemble", key="wiz_add_ensemble_btn"):
                            valid = True
                            if new_ens_type in ("Voting", "Stacking") and len(new_ens_cfg.get("models", [])) < 2:
                                st.error("Please select at least 2 base models first.")
                                valid = False
                            if valid:
                                cfg["custom_ensembles"].append(new_ens_cfg)
                                st.session_state["automl_config"] = cfg
                                st.rerun()

                    # Build selected_models and ensemble_config from the custom_ensembles list
                    _base_sel = [m for m in (cfg.get("selected_models") or []) if m not in _ENSEMBLE_METHODS]
                    _ens_model_keys = []
                    _ens_config_list = []
                    for ens in cfg["custom_ensembles"]:
                        if ens["type"] == "voting":
                            _ens_model_keys.append("custom_voting")
                            _ens_config_list.append({
                                "voting_estimators": ens.get("models", []),
                                "voting_type":       ens.get("voting_type", "soft"),
                                "voting_weights":    ens.get("voting_weights"),
                            })
                        elif ens["type"] == "stacking":
                            _ens_model_keys.append("custom_stacking")
                            _ens_config_list.append({
                                "stacking_estimators":       ens.get("models", []),
                                "stacking_final_estimator":  ens.get("meta_model", "logistic_regression"),
                            })
                        elif ens["type"] == "bagging":
                            _ens_model_keys.append("custom_bagging")
                            _ens_config_list.append({
                                "bagging_base_estimator": ens.get("base_estimator", "decision_tree"),
                            })

                    _final_sel = _base_sel + _ens_model_keys
                    cfg["selected_models"] = _final_sel if _final_sel else None
                    # For backward compat with trainer: store first ensemble config in ensemble_config
                    cfg["ensemble_config"]      = _ens_config_list[0] if _ens_config_list else {}
                    cfg["ensemble_configs_list"] = _ens_config_list

                else:
                    # Automatic mode OR Single-Models-only Manual mode — clear manual ensemble config
                    cfg["ensemble_config"]       = {}
                    cfg["ensemble_configs_list"] = []
                    if "custom_ensembles" not in cfg:
                        cfg["custom_ensembles"] = []

            elif model_source == "Model Registry (Registered)":
                reg_models_list = get_cached_registered_models()
                if reg_models_list:
                    base_name = st.selectbox("Registered Model", [m.name for m in reg_models_list], key="wiz_reg_model")
                    details = get_model_details(base_name)
                    if details and (details.get('tags') or {}).get('external_engine') == 'true':
                        cfg['selected_models'] = None
                        cfg['custom_models'] = {}
                        st.error(f"**{base_name}** was trained by an external engine and cannot be refitted here. "
                                 "To train it again, choose that engine as the model source.")
                    elif details and details.get('source'):
                        cfg['selected_models'] = [base_name]
                        cfg['custom_models'] = {base_name: details['source']}
                        st.info(f"Model **{base_name}** v{details['version']} will be refitted as the search candidate.")
                    else:
                        cfg['selected_models'] = None
                        cfg['custom_models'] = {}
                        st.error(f"Registered model **{base_name}** has no loadable artifact, so it cannot be used.")
                else:
                    cfg['selected_models'] = None
                    cfg['custom_models'] = {}

            elif model_source == "Local Upload (.pkl)":
                uploaded_pkl = st.file_uploader("Upload .pkl file", type="pkl", key="wiz_pkl_upload")
                if uploaded_pkl:
                    # The job runs in a spawned process, so the pickle is staged on disk and
                    # the worker loads it; passing the estimator object through the config
                    # would require it to survive pickling to the child and back.
                    custom_dir = os.path.join(ROOT_DIR, "models")
                    os.makedirs(custom_dir, exist_ok=True)
                    custom_path = os.path.join(custom_dir, "wizard_uploaded_model.pkl")
                    with open(custom_path, "wb") as pkl_fh:
                        pkl_fh.write(uploaded_pkl.getbuffer())
                    cfg['selected_models'] = ["Uploaded_Model"]
                    cfg['custom_models'] = {"Uploaded_Model": custom_path}
                    st.success(f"Model staged at `{os.path.relpath(custom_path, ROOT_DIR)}`; it will be refitted on your data.")
                else:
                    cfg['selected_models'] = None
                    cfg['custom_models'] = {}

            # ── Parallelism (n_jobs) ──────────────────────────────────
            with st.expander("⚙️ Parallelism & Compute"):
                n_jobs_mode = st.radio("CPU Usage (n_jobs)", ["Automatic (All cores)", "Manual"], index=0, key="wiz_njobs_mode")
                if n_jobs_mode == "Manual":
                    n_jobs = st.number_input("Threads / Jobs", -1, 128, -1, key="wiz_njobs_val", help="-1 = all cores, 1 = sequential")
                else:
                    n_jobs = -1
                cfg['n_jobs'] = n_jobs

            # ── Manual Hyperparameter Inputs ──────────────────────────────
            if cfg.get('training_strategy') == 'Manual':
                st.info("Manual tuning selected.") 

            st.markdown('<br>', unsafe_allow_html=True)
            col_back, col_fwd, _ = st.columns([1, 1, 5])
            with col_back:
                if st.button("← Back", key="step2_back"):
                    st.session_state['automl_step'] = 1
                    st.session_state['automl_config'] = cfg
                    st.rerun()
            with col_fwd:
                if external.is_external(cfg):
                    if st.button("Next: Review & Submit →", type="primary", key="step2_next_external",
                                 disabled=not external.is_ready(cfg)):
                        st.session_state['automl_step'] = 6
                        st.session_state['automl_config'] = cfg
                        st.rerun()
                elif st.button("Next: Optimization →", type="primary", key="step2_next"):
                    st.session_state['automl_step'] = 3
                    st.session_state['automl_config'] = cfg
                    st.rerun()

        # ════════════════════════════════════════════════════════════════
        # STEPS 3 to 5 configure the Studio's own search: external jobs skip them
        # ════════════════════════════════════════════════════════════════
        elif cur_step in (3, 4, 5) and external.is_external(cfg):
            st.info("This step does not apply to external engines: they run their own optimization and validation.")
            col_back, col_fwd, _ = st.columns([1, 1, 5])
            with col_back:
                if st.button("← Back", key="step_external_back"):
                    st.session_state['automl_step'] = 2
                    st.rerun()
            with col_fwd:
                if st.button("Next: Review & Submit →", type="primary", key="step_external_next"):
                    st.session_state['automl_step'] = 6
                    st.rerun()

        # ════════════════════════════════════════════════════════════════
        # STEP 3 — Optimization Strategy
        # ════════════════════════════════════════════════════════════════
        elif cur_step == 3:
            task = cfg.get('task', 'classification')

            _col_main, _col_track = st.columns([3, 1])
            with _col_track:
                render_pipeline_overview(PIPELINE_STEPS, cur_step)
            with _col_main:
                st.markdown("<h3 style='margin-bottom:4px;'>⚡ Step 4 — Optimization Strategy</h3>", unsafe_allow_html=True)
                render_step_info_panel(
                    "Optimization",
                    "Configure how AutoML searches hyperparameters and which metric should be optimized.",
                    ["Bayesian is usually the best default", "Custom preset gives full control", "Pick a metric aligned with your business goal"]
                )

            OPT_MODES = [
                ("bayesian",  "🧠", "Bayesian (Default)", "Efficient surrogate model-based search. Best for most use cases."),
                ("random",    "🎲", "Random Search",      "Randomly sample configurations. Fast and exploratory."),
                ("grid",      "📐", "Grid Search",        "Exhaustive search over all combinations. Slow but thorough."),
                ("hyperband", "⚡", "Hyperband",          "Early stopping of unpromising trials. Great for large datasets."),
            ]
            current_opt = cfg.get('optimization_mode', 'bayesian')

            cols_opt = st.columns(4)
            for i, (oid, oicon, oname, odesc) in enumerate(OPT_MODES):
                with cols_opt[i]:
                    is_sel = (oid == current_opt)
                    border_style = "border: 2px solid #2f80ed; background: linear-gradient(135deg,rgba(47,128,237,0.08),rgba(139,92,246,0.08));" if is_sel else ""
                    st.markdown(f"""
                    <div class='task-card' style='min-height:130px;{border_style}'>
                      <div class='task-icon'>{oicon}</div>
                      <div class='task-name'>{oname}</div>
                      <div class='task-desc'>{odesc}</div>
                    </div>""", unsafe_allow_html=True)
                    if st.button(f"{'✓' if is_sel else 'Select'}", key=f"opt_{oid}"):
                        cfg['optimization_mode'] = oid
                        st.session_state['automl_config'] = cfg
                        st.rerun()

            st.markdown('<br>', unsafe_allow_html=True)

            preset_labels = ["test", "fast", "medium", "high", "custom"]
            preset_descs = {
                "test": "⚡ 1 trial for quick pipeline validation",
                "fast": "🚀 Fast search (~5 trials)",
                "medium": "⚖️ Balanced speed/quality (default)",
                "high": "🎯 Exhaustive search",
                "custom": "🔧 Manual trial/timeout configuration",
            }
            col_preset, col_metric = st.columns(2)
            with col_preset:
                training_preset = st.select_slider(
                    "Training Mode",
                    options=preset_labels,
                    value=cfg.get('training_preset', 'medium'),
                    key="wiz_preset"
                )
                cfg['training_preset'] = training_preset
                st.caption(preset_descs.get(training_preset, ""))

                if training_preset == "custom":
                    cfg['n_trials'] = st.number_input("Trials per model", 1, 1000, 20, key="wiz_trials")
                    if st.checkbox("No time limit", key="wiz_no_time_limit",
                                   help="Every model runs all its trials. It can take hours; the job can be cancelled."):
                        cfg['timeout'] = cfg['time_budget'] = 0  # 0 lifts the limit; None means the preset's
                    else:
                        cfg['timeout'] = st.number_input("Timeout per model (s)", 10, 7200, 600, key="wiz_timeout")
                        cfg['time_budget'] = st.number_input("Total time budget (s)", 60, 86400, 3600, key="wiz_total_time")
                    cfg['early_stopping'] = st.number_input("Early Stopping (rounds)", 0, 50, 7, key="wiz_es")
                elif training_preset == "test":
                    st.warning("⚠️ TEST MODE: 1 trial, short timeout.")
                    cfg['n_trials'] = 1
                    cfg['timeout'] = 30
                    cfg['time_budget'] = 60
                    cfg['early_stopping'] = 1
                else:
                    cfg['n_trials'] = None
                    cfg['timeout'] = None
                    cfg['time_budget'] = None
                    cfg['early_stopping'] = 10

            with col_metric:
                metric_options = {
                    'classification': ['accuracy', 'f1', 'precision', 'recall', 'roc_auc'],
                    'regression': ['r2', 'rmse', 'mae', 'poisson_deviance', 'gamma_deviance'],
                    'survival_analysis': ['c_index'],
                    'uplift_modeling': ['qini_score'],
                    'forecast': ['r2', 'rmse', 'mae', 'mape'],
                    'forecast_classification': ['accuracy', 'f1', 'precision', 'recall', 'roc_auc'],
                    'ranking': ['ndcg', 'rmse', 'mae'],
                    'multi_label': ['f1_micro', 'subset_accuracy', 'precision_micro', 'recall_micro', 'hamming_loss'],
                    'multi_regression': ['r2', 'rmse', 'mae', 'mape'],
                    'multi_task': ['accuracy', 'f1', 'hamming_loss'],
                    'clustering': ['silhouette'],
                    'ts_clustering': ['silhouette'],
                    'anomaly_detection': ['decision_score', 'f1'],
                    'density_estimation': ['log_likelihood'],
                    'dimensionality_reduction': ['supervised_separability', 'explained_variance'],
                    'association_rules': ['rule_score', 'rule_count', 'avg_lift']
                }
                metric_list = metric_options.get(task, ['accuracy'])
                cur_metric = cfg.get('optimization_metric', metric_list[0])
                if cur_metric not in metric_list:
                    cur_metric = metric_list[0]
                cfg['optimization_metric'] = st.selectbox(
                    "Optimization Metric",
                    metric_list,
                    index=metric_list.index(cur_metric),
                    key="wiz_metric"
                )

            st.markdown('<br>', unsafe_allow_html=True)
            col_back, col_fwd, _ = st.columns([1, 1, 5])
            with col_back:
                if st.button("← Back", key="step3_back"):
                    st.session_state['automl_step'] = 2
                    st.session_state['automl_config'] = cfg
                    st.rerun()
            with col_fwd:
                if st.button("Next: Validation →", type="primary", key="step3_next"):
                    st.session_state['automl_step'] = 4
                    st.session_state['automl_config'] = cfg
                    st.rerun()

        # ════════════════════════════════════════════════════════════════
        # STEP 4 — Validation Strategy
        # ════════════════════════════════════════════════════════════════
        elif cur_step == 4:
            task = cfg.get('task', 'classification')

            _col_main, _col_track = st.columns([3, 1])
            with _col_track:
                render_pipeline_overview(PIPELINE_STEPS, cur_step)
            with _col_main:
                st.markdown("<h3 style='margin-bottom:4px;'>🛡️ Step 5 — Validation Strategy</h3>", unsafe_allow_html=True)
                render_step_info_panel(
                    "Validation",
                    "Choose how the model is evaluated during optimization.",
                    ["CV is robust for small datasets", "Holdout is faster", "Time Series Split preserves temporal order"]
                )

            validation_options = [
                "Automatic (Recommended)", "K-Fold Cross Validation", "Stratified K-Fold",
                "Holdout (Train/Test)", "Auto-Split (Optimized)", "Time Series Split"
            ]

            if task in ("forecast", "forecast_classification", "ts_clustering") or cfg.get('is_time_series', False):
                val_strategy_ui = "Time Series Split"
                st.info("⏳ Time series must use temporal splitting.")
            elif task == "classification":
                val_strategy_ui = st.selectbox(
                    "Validation Method",
                    validation_options,
                    index=max(0, validation_options.index(cfg.get('val_strategy_ui', 'Automatic (Recommended)'))
                              if cfg.get('val_strategy_ui') in validation_options else 0),
                    key="wiz_val_method"
                )
            else:
                opts = [o for o in validation_options if o != "Stratified K-Fold"]
                v_default = cfg.get('val_strategy_ui', 'Automatic (Recommended)')
                if v_default not in opts:
                    v_default = 'Automatic (Recommended)'
                val_strategy_ui = st.selectbox("Validation Method", opts, index=opts.index(v_default), key="wiz_val_method_ns")

            cfg['val_strategy_ui'] = val_strategy_ui
            strict_cv = False

            if val_strategy_ui in ["K-Fold Cross Validation", "Stratified K-Fold"]:
                n_folds = st.slider("Number of Folds", 2, 20, cfg.get('validation_params', {}).get('folds', 5), key="wiz_folds")
                cfg['validation_params'] = {'folds': n_folds}
                cfg['validation_strategy'] = 'cv' if val_strategy_ui == "K-Fold Cross Validation" else 'stratified_cv'
                if task in ('classification', 'regression', 'multi_regression'):
                    strict_cv = st.checkbox(
                        "Strict CV (refit the preprocessing in every fold)", value=cfg.get('strict_cv', False),
                        key="wiz_strict_cv",
                        help="Scaling, imputation, encoding and text vectorization are fitted again on the training "
                             "part of each fold, so the validation score is not helped by the rows it is measured "
                             "on. Slower. The final model and the test score are computed as usual.")
            elif val_strategy_ui == "Holdout (Train/Test)":
                test_size_pct = st.slider("Test Split (%)", 10, 50, int(cfg.get('validation_params', {}).get('test_size', 0.2) * 100), key="wiz_holdout")
                cfg['validation_params'] = {'test_size': test_size_pct / 100.0}
                cfg['validation_strategy'] = 'holdout'
            elif val_strategy_ui == "Time Series Split":
                n_splits = st.number_input("Temporal Splits", 2, 20, cfg.get('validation_params', {}).get('folds', 5), key="wiz_ts_splits")
                cfg['validation_params'] = {'folds': n_splits}
                cfg['validation_strategy'] = 'time_series_cv'
            else:
                cfg['validation_strategy'] = 'auto' if val_strategy_ui == "Automatic (Recommended)" else 'auto_split'
                cfg['validation_params'] = {}
            cfg['strict_cv'] = strict_cv

            st.markdown('<br>', unsafe_allow_html=True)
            col_back, col_fwd, _ = st.columns([1, 1, 5])
            with col_back:
                if st.button("← Back", key="step4_back"):
                    st.session_state['automl_step'] = 3
                    st.session_state['automl_config'] = cfg
                    st.rerun()
            with col_fwd:
                if st.button("Next: Advanced →", type="primary", key="step4_next"):
                    st.session_state['automl_step'] = 5
                    st.session_state['automl_config'] = cfg
                    st.rerun()

        # ════════════════════════════════════════════════════════════════
        # STEP 5 — Advanced Settings
        # ════════════════════════════════════════════════════════════════
        elif cur_step == 5:
            task = cfg.get('task', 'classification')

            _col_main, _col_track = st.columns([3, 1])
            with _col_track:
                render_pipeline_overview(PIPELINE_STEPS, cur_step)
            with _col_main:
                st.markdown("<h3 style='margin-bottom:4px;'>🔧 Step 6 — Advanced Settings</h3>", unsafe_allow_html=True)
                render_step_info_panel(
                    "Advanced",
                    "Set random seeds and optional post-training stability analysis.",
                    ["Fixed seed improves reproducibility", "Per-model seeds increase diversity", "Stability tests add extra runtime"]
                )

            with st.expander("🌱 Reproducibility (Seed)", expanded=True):
                eff_models = cfg.get('selected_models') or (AutoMLTrainer(task_type=task).get_available_models())
                seed_mode = st.radio(
                    "Seed Mode",
                    ["Automatic (Different per model)", "Automatic (Same for all)", "Manual (Same for all)", "Manual (Different per model)"],
                    index=0,
                    horizontal=True,
                    key="wiz_seed_mode"
                )
                rseed = 42
                if seed_mode == "Automatic (Different per model)":
                    rseed = {m: np.random.randint(0, 999999) for m in eff_models}
                elif seed_mode == "Automatic (Same for all)":
                    rseed = int(np.random.randint(0, 999999))
                elif seed_mode == "Manual (Same for all)":
                    rseed = st.number_input("Global Seed", 0, 999999, cfg.get('random_state', 42) if isinstance(cfg.get('random_state'), int) else 42, key="wiz_seed_val")
                elif seed_mode == "Manual (Different per model)":
                    rseed = {}
                    sc = st.columns(min(len(eff_models), 3))
                    for si, sm in enumerate(eff_models):
                        with sc[si % 3]:
                            rseed[sm] = st.number_input(f"Seed: {sm}", 0, 999999, 42, key=f"wiz_seed_{sm}")
                cfg['random_state'] = rseed

            with st.expander("⚖️ Post-Training Stability Analysis (Optional)", expanded=False):
                enable_stab = st.checkbox("Run Stability Analysis after training", value=cfg.get('enable_stability', False), key="wiz_enable_stab")
                cfg['enable_stability'] = enable_stab
                if enable_stab:
                    stab_opts = ["Data Variation Robustness", "Initialization Robustness", "Hyperparameter Sensitivity", "General Analysis"]
                    cfg['stability_tests'] = st.multiselect("Tests to Run", stab_opts, default=cfg.get('stability_tests', ["General Analysis"]), key="wiz_stab_tests")

            with st.expander("🧪 Deep Feature Synthesis (DFS)", expanded=False):
                st.info("Automatically generates highly predictive pairwise features (A+B, A*B, etc.) using `featuretools`.")
                enable_dfs = st.checkbox("Enable Deep Feature Synthesis", value=cfg.get('enable_dfs', False), key="wiz_enable_dfs")
                cfg['enable_dfs'] = enable_dfs
                if enable_dfs:
                    dfs_depth = st.slider("Max Synthesis Depth", 1, 3, cfg.get('dfs_depth', 1), help="Depth 1 = Pairwise interactions. Depth 2+ can consume massive RAM.", key="wiz_dfs_depth")
                    cfg['dfs_depth'] = dfs_depth

            with st.expander("🧰 Preprocessing Customization", expanded=False):
                st.info(
                    "Fine-tune how numeric/categorical features are treated. "
                    "The defaults ('Automatic') reproduce the classic pipeline: median imputation + standard scaling + automatic encoding."
                )
                pre_cfg = dict(cfg.get('preprocessing', {}) or {})

                _pc1, _pc2 = st.columns(2)
                with _pc1:
                    scaler_labels = {
                        'auto': "Automatic (Standard)",
                        'none': "None (no scaling)",
                        'standard': "Standard (Z-Score)",
                        'minmax': "MinMax [0, 1]",
                        'robust': "Robust (Median/IQR)",
                        'maxabs': "MaxAbs [-1, 1]",
                        'quantile': "Quantile (Normal)",
                        'power': "Power (Yeo-Johnson)"
                    }
                    cur_scaler = pre_cfg.get('scaler_type', 'auto')
                    scaler_ui = st.selectbox(
                        "📏 Feature Scaling (numeric)",
                        list(scaler_labels.values()),
                        index=list(scaler_labels.keys()).index(cur_scaler) if cur_scaler in scaler_labels else 0,
                        help="Global scaling applied to numeric features. Can be overridden per model in Step 3.",
                        key="wiz_pre_scaler"
                    )
                    pre_cfg['scaler_type'] = list(scaler_labels.keys())[list(scaler_labels.values()).index(scaler_ui)]

                    impute_labels = {'median': "Median", 'mean': "Mean", 'most_frequent': "Most Frequent", 'constant': "Constant (fill value)"}
                    cur_impute = pre_cfg.get('impute_strategy', 'median')
                    impute_ui = st.selectbox(
                        "🩹 Missing Value Imputation",
                        list(impute_labels.values()),
                        index=list(impute_labels.keys()).index(cur_impute) if cur_impute in impute_labels else 0,
                        key="wiz_pre_impute"
                    )
                    pre_cfg['impute_strategy'] = list(impute_labels.keys())[list(impute_labels.values()).index(impute_ui)]
                    if pre_cfg['impute_strategy'] == 'constant':
                        pre_cfg['impute_fill_value'] = st.number_input(
                            "Fill Value (constant imputation)", value=float(pre_cfg.get('impute_fill_value', 0.0)), key="wiz_pre_fill"
                        )

                with _pc2:
                    enc_labels = {'auto': "Automatic (One-Hot low card. / Ordinal high card.)", 'onehot': "One-Hot (all categoricals)", 'ordinal': "Ordinal (all categoricals)"}
                    cur_enc = pre_cfg.get('encoding_mode', 'auto')
                    enc_ui = st.selectbox(
                        "🔤 Categorical Encoding",
                        list(enc_labels.values()),
                        index=list(enc_labels.keys()).index(cur_enc) if cur_enc in enc_labels else 0,
                        key="wiz_pre_enc"
                    )
                    pre_cfg['encoding_mode'] = list(enc_labels.keys())[list(enc_labels.values()).index(enc_ui)]

                    pre_cfg['onehot_cardinality_threshold'] = st.slider(
                        "One-Hot Cardinality Threshold",
                        2, 50, int(pre_cfg.get('onehot_cardinality_threshold', 15)),
                        help="Categoricals with more unique values than this are ordinal-encoded instead of one-hot encoded (Automatic mode).",
                        key="wiz_pre_card"
                    )

                clip_out = st.checkbox(
                    "✂️ Winsorize Outliers (clip numeric features to quantile bounds)",
                    value=bool(pre_cfg.get('clip_outliers', False)),
                    help="Clips extreme values before scaling. Useful for heavy-tailed distributions.",
                    key="wiz_pre_clip"
                )
                pre_cfg['clip_outliers'] = clip_out
                if clip_out:
                    _cq1, _cq2 = st.columns(2)
                    with _cq1:
                        lower_pct = st.slider("Lower Quantile (%)", 0.1, 10.0, float(pre_cfg.get('outlier_lower_q', 0.01)) * 100, key="wiz_pre_clip_lo")
                    with _cq2:
                        upper_pct = st.slider("Upper Quantile (%)", 90.0, 99.9, float(pre_cfg.get('outlier_upper_q', 0.99)) * 100, key="wiz_pre_clip_hi")
                    pre_cfg['outlier_lower_q'] = round(lower_pct / 100, 4)
                    pre_cfg['outlier_upper_q'] = round(upper_pct / 100, 4)

                cfg['preprocessing'] = pre_cfg

            if cfg.get('selected_nlp_cols'):
                with st.expander("📝 NLP Text Preprocessing", expanded=False):
                    st.info(
                        "Choose how text columns are converted into numeric features. "
                        "TF-IDF (default) weights rare terms higher; Bag-of-Words uses raw term counts."
                    )
                    nlp_cfg = dict(cfg.get('nlp_config', {}) or {})

                    vec_labels = {
                        'tfidf': "TF-IDF (term frequency–inverse document frequency)",
                        'count': "Bag-of-Words (raw term counts)",
                        'binary': "Binary Bag-of-Words (presence flags)",
                        'hashing': "Feature Hashing (fixed-width, huge vocabularies)",
                        'embeddings': "Contextual Embeddings (Sentence-Transformers)",
                        'passthrough': "Raw Text (passthrough for Transformer models)"
                    }
                    cur_vec = nlp_cfg.get('vectorizer', 'tfidf')
                    vec_ui = st.selectbox(
                        "🔡 Text Vectorizer",
                        list(vec_labels.values()),
                        index=list(vec_labels.keys()).index(cur_vec) if cur_vec in vec_labels else 0,
                        help="Bag-of-Words variants and TF-IDF produce sparse word-count matrices. Embeddings use a pre-trained sentence encoder.",
                        key="wiz_nlp_vec"
                    )
                    nlp_cfg['vectorizer'] = list(vec_labels.keys())[list(vec_labels.values()).index(vec_ui)]

                    _nc1, _nc2 = st.columns(2)
                    with _nc1:
                        clean_labels = {
                            'standard': "Standard (lowercase, strip URLs/punctuation)",
                            'god_mode': "God Mode (aggressive normalization + accent stripping)",
                            'none': "None (keep raw text)"
                        }
                        cur_clean = nlp_cfg.get('cleaning_mode', 'standard')
                        clean_ui = st.selectbox(
                            "🧼 Text Cleaning",
                            list(clean_labels.values()),
                            index=list(clean_labels.keys()).index(cur_clean) if cur_clean in clean_labels else 0,
                            help="Use 'None' when the downstream model does its own tokenization (e.g., Transformer passthrough).",
                            key="wiz_nlp_clean"
                        )
                        nlp_cfg['cleaning_mode'] = list(clean_labels.keys())[list(clean_labels.values()).index(clean_ui)]

                        ngram_labels = {
                            (1, 1): "Unigrams only (1,1)",
                            (1, 2): "Uni + Bigrams (1,2)",
                            (1, 3): "Uni → Trigrams (1,3)",
                            (2, 2): "Bigrams only (2,2)"
                        }
                        cur_ngram = tuple(nlp_cfg.get('ngram_range', (1, 3)))
                        ngram_ui = st.selectbox(
                            "🔗 N-Gram Range",
                            list(ngram_labels.values()),
                            index=list(ngram_labels.keys()).index(cur_ngram) if cur_ngram in ngram_labels else 3,
                            help="Higher n-grams capture short phrases but explode the vocabulary size.",
                            key="wiz_nlp_ngram"
                        )
                        nlp_cfg['ngram_range'] = list(ngram_labels.keys())[list(ngram_labels.values()).index(ngram_ui)]

                    with _nc2:
                        nlp_cfg['max_features'] = st.slider(
                            "📚 Vocabulary Size (max features)",
                            500, 20000, int(nlp_cfg.get('max_features', 5000)), step=500,
                            help="Only the most frequent terms are kept. Automatically reduced when multiple text columns are used.",
                            key="wiz_nlp_maxfeat"
                        )
                        nlp_cfg['stop_words'] = st.checkbox(
                            "🚫 Remove Stop Words",
                            value=bool(nlp_cfg.get('stop_words', True)),
                            key="wiz_nlp_stop"
                        )
                        if nlp_cfg['stop_words']:
                            nlp_cfg['language'] = st.selectbox(
                                "🌍 Stop Words Language",
                                ['english', 'portuguese', 'spanish', 'french', 'german', 'italian', 'dutch', 'russian'],
                                index=0 if nlp_cfg.get('language', 'english') not in ['english', 'portuguese', 'spanish', 'french', 'german', 'italian', 'dutch', 'russian']
                                else ['english', 'portuguese', 'spanish', 'french', 'german', 'italian', 'dutch', 'russian'].index(nlp_cfg.get('language', 'english')),
                                key="wiz_nlp_lang"
                            )

                    if nlp_cfg['vectorizer'] == 'tfidf':
                        nlp_cfg['sublinear_tf'] = st.checkbox(
                            "📉 Sublinear TF Scaling (1 + log(tf))",
                            value=bool(nlp_cfg.get('sublinear_tf', True)),
                            help="Dampens the effect of very frequent terms. Recommended for most text tasks.",
                            key="wiz_nlp_sublinear"
                        )
                    if nlp_cfg['vectorizer'] == 'embeddings':
                        nlp_cfg['embedding_model'] = st.text_input(
                            "🤖 Sentence-Transformers Model",
                            value=nlp_cfg.get('embedding_model', 'all-MiniLM-L6-v2'),
                            help="Any model from the sentence-transformers hub. Falls back to TF-IDF if unavailable.",
                            key="wiz_nlp_emb_model"
                        )

                    cfg['nlp_config'] = nlp_cfg


            st.markdown('<br>', unsafe_allow_html=True)
            col_back, col_fwd, _ = st.columns([1, 1, 5])
            with col_back:
                if st.button("← Back", key="step5_back"):
                    st.session_state['automl_step'] = 4
                    st.session_state['automl_config'] = cfg
                    st.rerun()
            with col_fwd:
                if st.button("Next: Review & Submit →", type="primary", key="step5_next"):
                    st.session_state['automl_step'] = 6
                    st.session_state['automl_config'] = cfg
                    st.rerun()

        # ════════════════════════════════════════════════════════════════
        # STEP 6 — Summary & Submit
        # ════════════════════════════════════════════════════════════════
        elif cur_step == 6:
            task = cfg.get('task', 'classification')

            _col_main, _col_track = st.columns([3, 1])
            with _col_track:
                render_pipeline_overview(PIPELINE_STEPS, cur_step)
            with _col_main:
                st.markdown("<h3 style='margin-bottom:4px;'>🚀 Step 7 — Review & Submit</h3>", unsafe_allow_html=True)
                render_step_info_panel(
                    "Submit",
                    "Review your configuration, load data, and launch the experiment.",
                    ["Validate target and split before submit", "Use clear experiment names", "Track live logs in Experiments tab"]
                )

            if external.is_external(cfg):
                if external.is_ready(cfg):
                    external.render_summary(cfg)
                else:
                    st.error(external.problem(cfg))
            else:
                opt_labels = {"bayesian": "Bayesian Optimization", "random": "Random Search", "grid": "Grid Search", "hyperband": "Hyperband"}
                sel_mods_disp = ", ".join(cfg.get('selected_models') or ["All (Automatic)"])
                st.markdown(f"""
                <div class='summary-card'>
                  <div class='summary-row'><span class='summary-key'>📊 Dataset(s)</span><span class='summary-val'>{", ".join(cfg.get('ds_list', ["-"]))}</span></div>
                  <div class='summary-row'><span class='summary-key'>🎯 Task</span><span class='summary-val'>{task.replace("_", " ").title()}</span></div>
                  <div class='summary-row'><span class='summary-key'>🤖 Models</span><span class='summary-val'>{sel_mods_disp}</span></div>
                  <div class='summary-row'><span class='summary-key'>⚡ Optimization</span><span class='summary-val'>{opt_labels.get(cfg.get('optimization_mode','bayesian'), 'Bayesian')}</span></div>
                  <div class='summary-row'><span class='summary-key'>🏃 Preset</span><span class='summary-val'>{cfg.get('training_preset','medium').capitalize()}</span></div>
                  <div class='summary-row'><span class='summary-key'>🛡️ Validation</span><span class='summary-val'>{cfg.get('val_strategy_ui', 'Automatic (Recommended)')}{' · Strict CV' if cfg.get('strict_cv') else ''}</span></div>
                  <div class='summary-row'><span class='summary-key'>📈 Metric</span><span class='summary-val'>{cfg.get('optimization_metric','accuracy').upper()}</span></div>
                </div>""", unsafe_allow_html=True)

            st.markdown("### 📥 Load & Prepare Data")
            sel_cfgs = cfg.get('selected_configs', [])
            if not sel_cfgs:
                st.error("No datasets configured. Go back to Step 1.")
            else:
                # The loaded rows outlive the experiment, so they are only reused for the very
                # same data configuration; the task alone would train on the previous dataset.
                data_key = repr((task, sel_cfgs, cfg.get('target'), cfg.get('date_col'),
                                 cfg.get('is_time_series', False), cfg.get('schema_overrides')))
                if st.session_state.get('train_df_key') not in (None, data_key):
                    st.session_state.pop('train_df', None)
                if 'train_df' not in st.session_state or st.session_state.get('current_task') != task:
                    if st.button("📥 Load and Prepare Data", key="wiz_load_btn"):
                        with st.spinner("Loading & preparing data..."):
                            t_df, te_df = prepare_multi_dataset(
                                sel_cfgs,
                                global_split=None,
                                task_type=task,
                                date_col=cfg.get('date_col'),
                                target_col=cfg.get('target'),
                                is_time_series=cfg.get('is_time_series', False),
                                schema_overrides=cfg.get('schema_overrides')
                            )
                            st.session_state['train_df'] = t_df
                            st.session_state['test_df'] = te_df
                            st.session_state['current_task'] = task
                            st.session_state['train_df_key'] = data_key
                            st.session_state['target_active'] = cfg.get('target')
                        st.success(f"✅ Data loaded — {t_df.shape[0]:,} train rows × {t_df.shape[1]} cols")
                        st.rerun()
                else:
                    t_df = st.session_state['train_df']
                    st.success(f"✅ Data ready — {t_df.shape[0]:,} rows × {t_df.shape[1]} cols")

            target = None
            if 'train_df' in st.session_state and st.session_state.get('current_task') == task:
                train_df = st.session_state['train_df']
                if task not in ["clustering", "ts_clustering", "anomaly_detection", "density_estimation", "association_rules"]:
                    act_target = st.session_state.get('target_active')
                    if task in ["multi_label", "multi_task", "multi_regression", "survival_analysis", "uplift_modeling"]:
                        if isinstance(act_target, list) and all(c in train_df.columns for c in act_target) and len(act_target) >= 2:
                            target = act_target
                        elif isinstance(cfg.get('target'), list) and all(c in train_df.columns for c in cfg.get('target')) and len(cfg.get('target')) >= 2:
                            target = cfg.get('target')
                        else:
                            target = st.multiselect(
                                "🎯 Select Target Columns",
                                train_df.columns.tolist(),
                                default=cfg.get('target', []) if isinstance(cfg.get('target'), list) else [],
                                key="wiz_final_target_multi"
                            )
                    else:
                        if isinstance(act_target, str) and act_target in train_df.columns:
                            target = act_target
                        else:
                            target = st.selectbox("🎯 Select Target", train_df.columns, key="wiz_final_target")

                st.divider()
                exp_name_default = f"{sel_cfgs[0]['name'] if sel_cfgs else 'AutoML'}_{task}_{time.strftime('%Y%m%d_%H%M%S')}"
                exp_name = st.text_input("Experiment Name", value=exp_name_default, key="wiz_exp_name")
                clean_exp_name = "".join(c for c in exp_name if ord(c) < 128) or "AutoML_Experiment"

                col_back2, col_sub, _ = st.columns([1, 2, 4])
                with col_back2:
                    if st.button("← Back", key="step6_back"):
                        st.session_state['automl_step'] = 2 if external.is_external(cfg) else 5
                        st.session_state['automl_config'] = cfg
                        st.rerun()
                with col_sub:
                    if st.button("🚀 Submit Experiment", key="wiz_submit_btn", type="primary",
                                 disabled=external.is_external(cfg) and not external.is_ready(cfg)):
                        if task in ["multi_label", "multi_task", "multi_regression", "survival_analysis", "uplift_modeling"] and (not isinstance(target, list) or len(target) < 2):
                            st.error(f"Please select at least two target columns for {task.replace('_', ' ').title()} tasks.")
                            st.stop()

                        job_config = {
                            'dataset_path': st.session_state.get('dataset_path'),
                            'train_df': st.session_state.get('train_df'),
                            'test_df': st.session_state.get('test_df'),
                            'target': target,
                            'task': task,
                            'date_col': cfg.get('date_col'),
                            'selected_nlp_cols': cfg.get('selected_nlp_cols', []),
                            'nlp_config': cfg.get('nlp_config', {}),
                            'preset': cfg.get('training_preset', 'medium'),
                            'n_trials': cfg.get('n_trials'),
                            'timeout': cfg.get('timeout'),
                            'time_budget': cfg.get('time_budget'),
                            'selected_models': cfg.get('selected_models'),
                            'manual_params': cfg.get('manual_params'),
                            'experiment_name': clean_exp_name,
                            'random_state': cfg.get('random_state', 42),
                            'validation_strategy': cfg.get('validation_strategy', 'auto'),
                            'validation_params': cfg.get('validation_params', {}),
                            'strict_cv': cfg.get('strict_cv', False),
                            'is_time_series': cfg.get('is_time_series', False),
                            'semi_supervised': cfg.get('semi_supervised', False),
                            'forecast_horizon': cfg.get('forecast_horizon', 1),
                            'ensemble_config': cfg.get('ensemble_config', {}),
                            'optimization_mode': cfg.get('optimization_mode', 'bayesian'),
                            'optimization_metric': cfg.get('optimization_metric', 'accuracy'),
                            'target_metric_name': cfg.get('optimization_metric', 'accuracy').upper(),
                            'early_stopping': cfg.get('early_stopping', 10),
                            'stability_config': {'tests': cfg.get('stability_tests', []), 'n_iterations': 3} if cfg.get('enable_stability') else None,
                            'data_type': cfg.get('data_type', 'tabular'),
                            'preprocessing': cfg.get('preprocessing', {}),
                            'scaler_overrides': cfg.get('scaler_overrides', {}),
                            'ts_clustering_config': cfg.get('ts_clustering_config', {}),
                            # The manager reads these; without them the wizard's Training
                            # Focus, Deep Learning, DFS and CPU controls reach the job as
                            # defaults and the user's choices are silently ignored.
                            'use_ensemble': cfg.get('use_ensemble', True),
                            'use_deep_learning': cfg.get('use_deep_learning', True),
                            'ensemble_mode': cfg.get('ensemble_mode', 'both'),
                            'enable_dfs': cfg.get('enable_dfs', False),
                            'dfs_depth': cfg.get('dfs_depth', 1),
                            'n_jobs': cfg.get('n_jobs', -1),
                            'custom_models': cfg.get('custom_models', {}),
                            'mlflow_tracking_uri': mlflow.get_tracking_uri(),
                            'dagshub_user': os.environ.get('MLFLOW_TRACKING_USERNAME'),
                            'dagshub_token': os.environ.get('MLFLOW_TRACKING_PASSWORD'),
                        }
                        if external.is_external(cfg):
                            job_config.update(external.job_settings(cfg))
                        jm = st.session_state['job_manager']
                        job_id = jm.submit_job(job_config, name=clean_exp_name)
                        st.success(f"✅ Experiment **{clean_exp_name}** submitted! (ID: `{job_id}`)")
                        st.info("📊 View live progress in the **Experiments** tab.")
                        st.balloons()
                        st.session_state['automl_step'] = 0
                        st.session_state['automl_config'] = {}
            else:
                col_back3, _ = st.columns([1, 6])
                with col_back3:
                    if st.button("← Back", key="step6_back_nodata"):
                        st.session_state['automl_step'] = 2 if external.is_external(cfg) else 5
                        st.session_state['automl_config'] = cfg
                        st.rerun()

    # --- UNIFIED MODE: COMPUTER VISION ---
    if automl_data_mode == "Computer Vision":
        st.markdown("""
        <div class='hero-header' style='background:linear-gradient(135deg, rgba(139, 92, 246, 0.15) 0%, rgba(31, 41, 55, 0.4) 100%);'>
          <div class='hero-title'>👁️ Vision Studio</div>
                    <div class='hero-subtitle'>Train deep learning vision models for classification, multi-label, segmentation, anomaly detection, object detection and pose estimation.</div>
        </div>""", unsafe_allow_html=True)

        import importlib.util
        if importlib.util.find_spec("torch") is None or importlib.util.find_spec("torchvision") is None:
            st.info("Vision training needs PyTorch, which is not installed here (the online demo leaves it out). "
                    "Install it with `pip install -e \".[vision]\"`.")
            return

        CV_TASKS = [
            ("image_classification", "🖼️", "Classification", "Assign a single label to an image."),
            ("image_multi_label", "🏷️", "Multi-Label", "Assign multiple labels to an image simultaneously."),
            ("image_segmentation", "🧩", "Segmentation", "Pixel-level classification (masks)."),
            ("image_anomaly_detection", "🚨", "Anomaly Detection", "Detect whether an image is anomalous or normal."),
            ("object_detection", "📦", "Object Detection", "Localise objects with boxes. Needs a COCO JSON (images + annotations)."),
            ("pose_estimation", "🤸", "Pose Estimation", "Boxes plus keypoints. Needs a COCO JSON with keypoint annotations."),
        ]

        st.markdown("<h4 style='margin-bottom:12px;'>1. Select Vision Task</h4>", unsafe_allow_html=True)
        cur_cv_task = st.session_state.get('wiz_cv_task', 'image_classification')
        cols_cv = st.columns(len(CV_TASKS))
        for i, (tid, ticon, tname, tdesc) in enumerate(CV_TASKS):
            with cols_cv[i]:
                is_sel = (tid == cur_cv_task)
                border = "border: 2px solid #8b5cf6; background:linear-gradient(135deg,rgba(139,92,246,0.1),rgba(139,92,246,0.05));" if is_sel else ""
                st.markdown(f"""
                <div class='task-card' style='min-height:130px;{border}'>
                  <div class='task-icon'>{ticon}</div>
                  <div class='task-name'>{tname}</div>
                  <div class='task-desc'>{tdesc}</div>
                </div>""", unsafe_allow_html=True)
                if st.button(f"{'✓ Selected' if is_sel else 'Select'}", key=f"cvt_{tid}"):
                    st.session_state['wiz_cv_task'] = tid
                    st.rerun()

        cv_task = st.session_state.get('wiz_cv_task', 'image_classification')
        st.divider()

        col_cv_main, col_cv_side = st.columns([2, 1])
        with col_cv_main:
            st.markdown("#### 2. Model & Data Configuration")
            cv_engine = external.render_vision_engine(cv_task)
            cv_external = cv_engine != 'studio'
            # --- Backbone Selection ---
            backbones = ['resnet18', 'resnet50', 'mobilenet_v2', 'efficientnet_b0', 'densenet121', 'vgg16']
            if cv_external:
                selected_backbone = None
            elif cv_task in ['image_classification', 'image_multi_label', 'image_anomaly_detection']:
                selected_backbone = st.selectbox("Network Backbone", backbones, index=0, key="cv_backbone",
                    help="Choose the CNN architecture to act as the feature extractor.")
            else:
                selected_backbone = 'resnet50' # Default for segmentation/detection
                st.info(f"Using default architecture for {cv_task}")

            # --- Data Selection from DataLake ---
            st.markdown("##### Dataset Selection")
            datasets = get_cached_datasets()

            # Select Image Archive (ZIP)
            cv_ds_sel = st.selectbox("Select Image Archive (ZIP dataset)", [""] + datasets, key="cv_ds_sel",
                help="Classification/Anomaly: zip of class-named folders. Multi-label: zip of images + CSV labels. Segmentation: zip of images + masks. Pose/Detection: zip of images with compatible annotations.")
            cv_upload_path = None
            if cv_ds_sel:
                versions = get_cached_versions(cv_ds_sel)
                cv_ver_sel = st.selectbox("Version (ZIP)", versions, key="cv_ver_sel")
                if cv_ver_sel:
                    cv_upload_path = os.path.join(datalake.base_path, cv_ds_sel, cv_ver_sel)

            label_csv_path = None
            if cv_task == 'image_multi_label':
                st.info("For multi-label, select the CSV dataset containing: filename, label1, label2...")
                csv_ds_sel = st.selectbox("Select Multi-label CSV", [""] + datasets, key="cv_csv_ds_sel")
                if csv_ds_sel:
                    versions_csv = get_cached_versions(csv_ds_sel)
                    csv_ver_sel = st.selectbox("Version (CSV)", versions_csv, key="cv_csv_ver_sel")
                    if csv_ver_sel:
                        label_csv_path = os.path.join(datalake.base_path, csv_ds_sel, csv_ver_sel)

            data_dir = None
            if cv_external:
                # The job unpacks its own copy of the archive, so nothing is extracted here.
                external.render_vision_settings(cv_task, cv_engine, cv_upload_path, label_csv_path,
                                                mlflow.get_tracking_uri())
            elif cv_upload_path and cv_upload_path.endswith('.zip'):
                import zipfile
                import shutil
                temp_extract_dir = "temp_cv_dataset"
                def remove_readonly(func, path, excinfo):
                    import stat
                    os.chmod(path, stat.S_IWRITE)
                    func(path)
                if os.path.exists(temp_extract_dir):
                    try: shutil.rmtree(temp_extract_dir, onerror=remove_readonly)
                    except: pass

                os.makedirs(temp_extract_dir, exist_ok=True)
                with zipfile.ZipFile(cv_upload_path, 'r') as zip_ref:
                    zip_ref.extractall(temp_extract_dir)

                data_dir = temp_extract_dir
                subdirs = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
                # If there's exactly one folder, that's probably the actual root
                if len(subdirs) == 1 and not any(f.endswith('.jpg') or f.endswith('.png') for f in os.listdir(data_dir)):
                    data_dir = os.path.join(data_dir, subdirs[0])
                st.success(f"Data ready (found {len(os.listdir(data_dir))} items in root).")

                if cv_task in ('object_detection', 'pose_estimation'):
                    # Catch the missing sidecar here: discovering it only after the Start
                    # Training click wasted the upload and extraction on a guaranteed failure.
                    from src.engines.vision import find_coco_annotation
                    found_annotation = find_coco_annotation(temp_extract_dir)
                    if found_annotation:
                        st.success(f"COCO annotation file: `{os.path.basename(found_annotation)}`")
                    else:
                        st.error("This archive has no COCO annotation JSON (it needs the "
                                 "'images', 'annotations' and 'categories' keys), which "
                                 f"{cv_task} trains from.")
            elif cv_upload_path:
                st.error("Selected image archive must be a ZIP file.")

            if not cv_external:
                # --- Augmentation ---
                with st.expander("🛠️ Data Augmentation"):
                    st.write("Apply random transformations to reduce overfitting.")
                    aug_cols = st.columns(3)
                    do_hflip = aug_cols[0].checkbox("Horizontal Flip", True, key="aug_hflip")
                    do_vflip = aug_cols[1].checkbox("Vertical Flip", False, key="aug_vflip")
                    do_jitter = aug_cols[2].checkbox("Color Jitter", True, key="aug_jitter")
                    rot_deg = st.slider("Random Rotation (degrees)", 0, 90, 15, key="aug_rot")
                    do_crop = st.checkbox("Random Resized Crop", False, key="aug_crop")

                    aug_config = {
                        'horizontal_flip': do_hflip,
                        'vertical_flip': do_vflip,
                        'color_jitter': do_jitter,
                        'random_rotation': rot_deg,
                        'random_crop': do_crop
                    }

        start_btn = False
        if not cv_external:
            with col_cv_side:
                st.markdown("#### 3. Hyperparameters")
                epochs = st.number_input("Epochs", 1, 100, 10, key="cv_epochs")
                batch_size = st.selectbox("Batch Size", [4, 8, 16, 32, 64], index=2, key="cv_batch")
                lr_cv = st.number_input("Learning Rate", 0.0001, 0.1, 0.001, format="%.4f", key="cv_lr")
                optimizer = st.selectbox("Optimizer", ["adam", "sgd", "rmsprop"], index=0, key="cv_opt")
                val_split = st.slider("Validation Split (%)", 5, 40, 20, key="cv_val_split") / 100.0

                st.markdown("<br>", unsafe_allow_html=True)
                start_btn = st.button("🚀 Start Training", type="primary", use_container_width=True, key="cv_start_btn")

        # ------------------------------------------------------------------
        # Training Execution
        # ------------------------------------------------------------------
        if start_btn:
            if not data_dir:
                st.error("Please upload an image dataset ZIP.")
            elif cv_task == 'image_multi_label' and not label_csv_path:
                st.error("Please upload the label CSV for multi-label tasks.")
            else:
                from src.engines.vision import CVAutoMLTrainer
                trainer = CVAutoMLTrainer(task_type=cv_task, backbone=selected_backbone)

                st.divider()
                st.subheader("Training Progress")

                metric_cols = st.columns(4)
                m_epoch = metric_cols[0].empty()
                m_train_loss = metric_cols[1].empty()
                m_val_loss = metric_cols[2].empty()
                m_val_acc = metric_cols[3].empty()

                chart_container = st.empty()
                hist_data = {'epoch': [], 'loss': [], 'val_loss': [], 'val_acc': []}

                def cv_callback(epoch, acc, loss, duration, val_acc, val_loss):
                    m_epoch.metric("Epoch", f"{epoch+1}/{epochs}")
                    m_train_loss.metric("Train Loss", f"{loss:.4f}")
                    m_val_loss.metric("Val Loss", f"{val_loss:.4f}" if val_loss else "N/A")
                    m_val_acc.metric(
                        "Val Acc" if cv_task not in ["image_segmentation", "object_detection", "pose_estimation"] else "Val Score",
                        f"{val_acc:.4f}" if val_acc else "N/A"
                    )

                    hist_data['epoch'].append(epoch+1)
                    hist_data['loss'].append(loss)
                    hist_data['val_loss'].append(val_loss if val_loss else 0)
                    hist_data['val_acc'].append(val_acc if val_acc else 0)

                    if len(hist_data['epoch']) > 1:
                        import plotly.graph_objects as go
                        from plotly.subplots import make_subplots
                        fig = make_subplots(specs=[[{"secondary_y": True}]])
                        fig.add_trace(go.Scatter(x=hist_data['epoch'], y=hist_data['loss'], name="Train Loss", line=dict(color="#ef4444")), secondary_y=False)
                        if any(hist_data['val_loss']):
                            fig.add_trace(go.Scatter(x=hist_data['epoch'], y=hist_data['val_loss'], name="Val Loss", line=dict(color="#f59e0b", dash="dash")), secondary_y=False)
                        if any(hist_data['val_acc']):
                            fig.add_trace(go.Scatter(x=hist_data['epoch'], y=hist_data['val_acc'], name="Val Acc", line=dict(color="#27ae60")), secondary_y=True)
                        fig.update_layout(height=350, margin=dict(l=0, r=0, t=20, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
                        chart_container.plotly_chart(fig, use_container_width=True)

                with st.spinner(f"Training {selected_backbone} on GPU/CPU..."):
                    try:
                        from src.utils.helpers import get_cv_consumption_code

                        run_name = f"CV_{cv_task}_{selected_backbone}_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}"

                        with mlflow.start_run(run_name=run_name) as run:
                            # Log configurations
                            mlflow.log_params({
                                "cv_task": cv_task,
                                "backbone": selected_backbone,
                                "epochs": epochs,
                                "batch_size": batch_size,
                                "learning_rate": lr_cv,
                                "optimizer": optimizer,
                                "augmentation": str(aug_config),
                                "val_split": val_split
                            })
                            mlflow.set_tag("task_type", cv_task)
                            mlflow.set_tag("is_cv", "true")

                            orchestrator = AutoMLOrchestrator({
                                'task_type': cv_task,
                                'selected_backbone': selected_backbone,
                                'epochs': epochs,
                                'batch_size': batch_size,
                                'lr': lr_cv,
                                'dataset_path': data_dir,
                            })
                            trainer, best_model_cv = orchestrator.run_vision_training(
                                epoch_callback=cv_callback,
                                mask_dir=None,
                                augmentation_config=aug_config,
                                label_csv=label_csv_path,
                                val_split=val_split,
                                optimizer_name=optimizer
                            )
                            st.success("✨ Vision Training Complete!")
                            st.session_state['best_cv_model'] = best_model_cv
                            st.session_state['cv_trainer'] = trainer

                            # Log Final Metrics
                            if len(hist_data['val_acc']) > 0:
                                mlflow.log_metric("final_val_acc", hist_data['val_acc'][-1])
                            if len(hist_data['val_loss']) > 0:
                                mlflow.log_metric("final_val_loss", hist_data['val_loss'][-1])

                            if cv_task in ('object_detection', 'pose_estimation') and trainer.history:
                                # Detection quality is not an accuracy: report what was measured
                                # on the held-out split instead of a single blended score.
                                last_epoch = trainer.history[-1]
                                shown = {'precision': 'Precision', 'recall': 'Recall',
                                         'f1': 'F1 @ IoU 0.5'}
                                if last_epoch.get('pck') is not None:
                                    shown['pck'] = 'PCK @ 0.1'
                                score_cols = st.columns(len(shown))
                                for col_score, (key, label) in zip(score_cols, shown.items()):
                                    col_score.metric(label, f"{last_epoch[key]:.3f}")
                                    mlflow.log_metric(f"final_{key}", last_epoch[key])

                            # Log Model
                            from src.tracking.mlflow import log_pytorch_model
                            log_pytorch_model(best_model_cv)

                            # Generate Code
                            st.session_state['cv_run_id'] = run.info.run_id
                            st.divider()
                            st.markdown("### 🧩 Model Consumption Code")
                            code = get_cv_consumption_code("model", run.info.run_id, cv_task, selected_backbone)
                            st.code(code, language='python')

                    except Exception as e:
                        st.error(f"CV Training Failed: {e}")

        # ------------------------------------------------------------------
        # Inference Test
        # ------------------------------------------------------------------
        if st.session_state.get('best_cv_model'):
            st.divider()
            st.markdown("### 🔍 Model Inference & Explainability")

            col_inf_l, col_inf_r = st.columns([1, 1])
            with col_inf_l:
                test_img = st.file_uploader("Upload an image to test", type=['jpg', 'jpeg', 'png'], key="cv_test_upload")
                if test_img:
                    st.image(test_img, caption="Input", use_container_width=True)

            with col_inf_r:
                if test_img:
                    img_path = f"temp_{test_img.name}"
                    with open(img_path, "wb") as f:
                        f.write(test_img.getbuffer())

                    trainer = st.session_state['cv_trainer']
                    with st.spinner("Running inference..."):
                        prediction = trainer.predict(img_path)

                    st.markdown("#### Predictions")
                    if trainer.task_type == 'image_multi_label':
                        probs = prediction['probabilities']
                        names = prediction['label_names']
                        df_p = pd.DataFrame({'Label': names, 'Probability': probs})
                        df_p = df_p.sort_values('Probability', ascending=True).tail(10)
                        fig = px.bar(df_p, x='Probability', y='Label', orientation='h', color='Probability', color_continuous_scale='Viridis')
                        fig.update_layout(height=300, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                        fig.add_vline(x=0.5, line_dash="dash", line_color="red", annotation_text="Threshold")
                        st.plotly_chart(fig, use_container_width=True)

                    elif trainer.task_type in ['image_classification', 'image_anomaly_detection']:
                        probs = prediction['probabilities']
                        names = prediction.get('class_names', [str(i) for i in range(len(probs))])
                        df_p = pd.DataFrame({'Class': names, 'Probability': probs})
                        df_p = df_p.sort_values('Probability', ascending=True).tail(5) # Top 5
                        fig = px.bar(df_p, x='Probability', y='Class', orientation='h', color='Probability', color_continuous_scale='Blues')
                        fig.update_layout(height=300, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                        st.plotly_chart(fig, use_container_width=True)
                        st.metric("Top Result", df_p.iloc[-1]['Class'], f"{df_p.iloc[-1]['Probability']:.1%}")

                    elif trainer.task_type == 'image_segmentation':
                        mask_img = Image.fromarray((prediction * (255 // (prediction.max() if prediction.max() > 0 else 1))).astype(np.uint8))
                        st.image(mask_img, caption="Predicted Mask", use_container_width=True)
                    elif trainer.task_type in ['object_detection', 'pose_estimation']:
                        from PIL import Image as PILImage
                        from src.engines.vision import draw_detections
                        overlay, kept = draw_detections(PILImage.open(img_path), prediction)
                        st.image(overlay,
                                 caption=f"{kept} detection(s) above 0.50 confidence",
                                 use_container_width=True)
                        if not kept:
                            st.info("No box cleared the 0.50 threshold. Untrained or "
                                    "under-trained models often need more epochs.")

                    try:
                        os.remove(img_path)
                    except: pass

            st.markdown("#### Architect Insight")
            from src.engines.vision import get_cv_explanation
            cfg_used = {'lr': st.session_state.get('cv_lr', 'N/A'), 'batch_size': st.session_state.get('cv_batch', 'N/A')}
            # `trainer` only exists in the local scope of the block that just ran, so on a
            # rerun that restores a trained model without uploading an image it was unbound
            # and the page crashed exactly where the user came back to inspect the result.
            insight_trainer = st.session_state.get('cv_trainer')
            insight = get_cv_explanation(insight_trainer.backbone, cfg_used) if insight_trainer else None
            if insight:
                st.info(f"🧠 **Model Insight:** {insight}")
