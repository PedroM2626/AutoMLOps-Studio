"""Monitoring section."""
from src.ui.common import (
    get_cached_dataframe,
    get_cached_datasets,
    get_cached_versions,
    get_registered_models,
    load_registered_model,
    np,
    pd,
    st,
)


def render():
    st.markdown("""
    <div class='hero-header'>
      <div class='hero-title'>📉 ML Monitoring & Observability</div>
      <div class='hero-subtitle'>Monitor deployed models for distribution shifts and robustness.</div>
    </div>""", unsafe_allow_html=True)

    mon_tabs = st.tabs(["🚀 Production Drift", "🛡️ Model Robustness & Stability"])

    with mon_tabs[0]:
        col_mon1, col_mon2 = st.columns([1, 2])

        with col_mon1:
            st.markdown("<div class='ui-card'>", unsafe_allow_html=True)
            st.subheader("📋 Configuration")
            st.info("The Baseline is usually the training dataset stored in your Data Lake.")
            mon_datasets = get_cached_datasets()
            mon_ref_ds = st.selectbox("Select Baseline Dataset", [""] + mon_datasets, key="mon_ref_ds")
            df_baseline = None
            if mon_ref_ds:
                mon_ref_ver = st.selectbox("Baseline Version", get_cached_versions(mon_ref_ds), key="mon_ref_ver")
                df_baseline = get_cached_dataframe(mon_ref_ds, mon_ref_ver)
                st.success(f"Loaded Baseline: {df_baseline.shape[0]} rows")

            st.divider()
            st.subheader("📡 Production Telemetry")
            st.caption("Telemetry data collected from predicted logs.")

            # Load Telemetry Data from the store the serving API actually writes to
            df_telemetry = None
            try:
                from src.tracking.telemetry import TelemetryStore
                df_telemetry = TelemetryStore().to_dataframe()
            except Exception as tel_err:
                st.error(f"Error loading telemetry: {tel_err}")
            if df_telemetry is not None and not df_telemetry.empty:
                st.success(f"Found {len(df_telemetry)} logs.")

                # Filter by timeframe option
                days_filter = st.slider("Analyze last N days", 1, 30, 7)
                if '__timestamp' in df_telemetry.columns:
                    df_telemetry['__timestamp'] = pd.to_datetime(df_telemetry['__timestamp'], utc=True, errors="coerce")
                    cutoff_date = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days_filter)
                    df_telemetry = df_telemetry[df_telemetry['__timestamp'] >= cutoff_date]
                    st.caption(f"Filtered to {len(df_telemetry)} recent logs.")
            else:
                df_telemetry = None
                st.warning("No telemetry data found. Send a few requests to the serving API and refresh.")
            st.markdown("</div>", unsafe_allow_html=True)

        with col_mon2:
            st.subheader("📊 Drift Analysis Matrix")

            if df_baseline is not None and df_telemetry is not None and not df_telemetry.empty:
                if st.button("Calculate Data Drift (KS + Chi-square)", type="primary"):
                    with st.spinner("Analyzing data distributions..."):
                        try:
                            import plotly.express as px
                            from src.core.drift import DriftDetector

                            # Find overlapping features (ignoring metadata columns)
                            meta_cols = [c for c in df_telemetry.columns if c.startswith("__")]
                            df_current_features = df_telemetry.drop(columns=meta_cols, errors='ignore')
                            intersect_cols = [c for c in df_baseline.columns if c in df_current_features.columns]

                            if len(intersect_cols) == 0:
                                st.error("No matching columns found between Baseline and Telemetry.")
                            else:
                                # Same DriftDetector the Data page uses: KS on numeric columns,
                                # chi-square on categorical ones. A deepchecks data_drift suite
                                # used to run first with this kind of loop as an ImportError
                                # fallback, but deepchecks 0.19.1 - still the newest release -
                                # cannot be imported under numpy 2 at all (np.Inf and np.NaN were
                                # removed), so its AttributeError skipped past the fallback and
                                # the panel showed an error instead of a drift table.
                                drifts = DriftDetector.detect_drift(
                                    df_baseline[intersect_cols], df_current_features[intersect_cols]
                                )
                                drift_results = []
                                drift_count = 0

                                for col, report in drifts.items():
                                    is_drift = report['drift_detected']
                                    if is_drift:
                                        drift_count += 1

                                    if report['test'] == 'skipped_high_cardinality':
                                        status = "⚪ Not Tested"
                                    else:
                                        status = "🔴 Drift Detected" if is_drift else "🟢 Stable"

                                    drift_results.append({
                                        "Feature": col,
                                        "Type": report['feature_type'],
                                        "Test": report['test'],
                                        "Statistic": round(report['statistic'], 4),
                                        "P-Value": round(report['p_value'], 4),
                                        "Status": status
                                    })

                                st.write(f"### Results: {drift_count} out of {len(drift_results)} features drifting")
                                df_report = pd.DataFrame(drift_results)
                                st.dataframe(df_report.style.map(
                                    lambda v: ('color: red' if 'Drift' in str(v)
                                               else 'color: #8b949e' if 'Not Tested' in str(v)
                                               else 'color: green'),
                                    subset=['Status']
                                ), use_container_width=True)

                                numeric_features = [r['Feature'] for r in drift_results if r['Type'] == 'numeric']
                                if numeric_features:
                                    with st.expander("View Distribution Plots"):
                                        plot_col = st.selectbox("Select Feature to Plot", numeric_features)
                                        if plot_col:
                                            fig = px.histogram(
                                                df_baseline, x=plot_col, color_discrete_sequence=['#4CAF50'],
                                                opacity=0.6, nbins=30, title=f"Feature Drift: {plot_col}"
                                            )
                                            fig.add_histogram(
                                                x=df_current_features[plot_col], name='Production (Telemetry)',
                                                marker_color='#FF5722', opacity=0.6
                                            )
                                            fig.update_layout(barmode='overlay')
                                            st.plotly_chart(fig, use_container_width=True)


                        except Exception as e:
                            st.error(f"Error during drift analysis: {e}")
            else:
                st.info("👈 Load both Baseline and Telemetry data to run Drift Analysis.")

    with mon_tabs[1]:
        st.markdown("<div class='ui-card'>", unsafe_allow_html=True)
        st.subheader("🛡️ Model Robustness & Stability")
        st.markdown("Run live stability tests on your Registered Models against specific Base Datasets.")
        st.markdown("</div>", unsafe_allow_html=True)

        models = get_registered_models()
        if not models:
            st.warning("No models found in Registry. Please register a model from Experiments first.")
        else:
            col_stab1, col_stab2 = st.columns([1, 2])

            with col_stab1:
                st.markdown("#### 1. Configuration")
                model_source = st.radio("Model Source", ["Registry", "File Upload"], horizontal=True)

                loaded_pipeline = None
                if model_source == "Registry":
                    model_names = [m.name for m in models]
                    selected_model_name = st.selectbox("Registered Model", model_names, key="stab_model_sel")

                    from mlflow.tracking import MlflowClient
                    client = MlflowClient()
                    versions = client.search_model_versions(f"name='{selected_model_name}'")
                    version_nums = [v.version for v in versions]
                    selected_version = st.selectbox("Version", version_nums, key="stab_ver_sel")

                    if selected_model_name and selected_version:
                        loaded_pipeline = load_registered_model(selected_model_name, selected_version)
                        if hasattr(loaded_pipeline, "manifest"):
                            loaded_pipeline = None
                            st.warning("These tests retrain the model many times, so they only run on models of the "
                                       "Studio engine. This one was trained by an external engine.")
                else:
                    uploaded_model = st.file_uploader("Upload Model (.pkl, .joblib, .onnx)", type=["pkl", "joblib", "onnx"])
                    if uploaded_model:
                        try:
                            if uploaded_model.name.endswith(".onnx"):
                                st.warning("Note: Stability analysis requires retraining (`.fit()`). ONNX models compiled for inference may fail unless wrapped properly.")
                                import onnx
                                loaded_pipeline = onnx.load(uploaded_model)
                                st.success("ONNX Model loaded from file! (Warning: Stability testing might fail)")
                            elif uploaded_model.name.endswith(".joblib"):
                                import joblib
                                loaded_pipeline = joblib.load(uploaded_model)
                                st.success("Joblib Model loaded from file!")
                            elif uploaded_model.name.endswith(".pkl"):
                                import joblib
                                st.warning("Warning: Loading raw pickle files can execute arbitrary code. Only load models from trusted sources.")
                                loaded_pipeline = joblib.load(uploaded_model)
                                st.success("Pickle Model loaded from file!")
                        except Exception as e:
                            st.error(f"Failed to load model from file: {e}")

                stab_datasets = get_cached_datasets()
                stab_ref_ds = st.selectbox("Test Dataset (Data Lake)", [""] + stab_datasets, key="stab_ref_ds")
                df_stab_ref = None
                target_col = None
                if stab_ref_ds:
                    stab_ref_ver = st.selectbox("Dataset Version", get_cached_versions(stab_ref_ds), key="stab_ref_ver")
                    df_stab_ref = get_cached_dataframe(stab_ref_ds, stab_ref_ver)
                    st.success(f"Dataset Loaded: {df_stab_ref.shape[0]} rows")

                    # Dynamic Target Column Selection
                    target_col = st.selectbox("Target Column Name", options=df_stab_ref.columns.tolist(), index=len(df_stab_ref.columns)-1)

                # StabilityAnalyzer only scores classification and regression; the other
                # task types used to be selectable here and produced empty metric tables.
                task_type_sel = st.selectbox("Task Type", ["classification", "regression"])

                # Pre-unwrap actual_model strictly for UI param reading
                actual_model = None
                if loaded_pipeline is not None:
                    actual_model = loaded_pipeline
                    if hasattr(loaded_pipeline, "_model_impl"):
                        if hasattr(loaded_pipeline._model_impl, "sklearn_model"):
                            actual_model = loaded_pipeline._model_impl.sklearn_model
                        elif hasattr(loaded_pipeline._model_impl, "python_model") and hasattr(loaded_pipeline._model_impl.python_model, "pipeline"):
                            actual_model = loaded_pipeline._model_impl.python_model.pipeline

            with col_stab2:
                st.markdown("#### 2. Stability Analysis Execution")
                test_types = st.multiselect("Select Stability Tests", [
                    "General Stability Check (Seed & Split)", 
                    "Seed Stability (Initialization)", 
                    "Split Stability (Data Variability)",
                    "Hyperparameter Stability",
                    "Noise Injection Robustness",
                    "Slice Stability (Fairness/Bias)",
                    "Missing Value Robustness",
                    "Calibration Stability",
                    "NLP Text Robustness"
                ], default=["General Stability Check (Seed & Split)"])

                # Dynamic inputs based on test type
                test_types_str = " ".join(test_types)
                n_iters = 3  # Default lowered for performance
                noise_level = 0.05
                slice_col = None
                hp_name = None
                hp_vals = None

                if any(t in test_types_str for t in ["Seed", "Split", "General", "Noise"]):
                    n_iters = st.slider("Number of Iterations / Splits", 2, 20, 3)

                if "Noise Injection Robustness" in test_types:
                    noise_level = st.slider("Noise Level (Fraction of Std Dev / Flip Prob)", 0.01, 0.50, 0.05, 0.01)

                if "Slice Stability (Fairness/Bias)" in test_types:
                    if df_stab_ref is not None:
                        cat_cols = df_stab_ref.select_dtypes(exclude=[np.number]).columns.tolist()
                        if cat_cols:
                            slice_col = st.selectbox("Select Categorical Feature to Slice (Fairness Test)", cat_cols)
                        else:
                            st.warning("No categorical columns found in the dataset for Slice Stability.")

                if "Hyperparameter Stability" in test_types:
                    if actual_model is not None and hasattr(actual_model, "get_params"):
                        params = list(actual_model.get_params().keys())
                        if params:
                            hp_name = st.selectbox("Select Hyperparameter to vary", params)
                            hp_vals_str = st.text_input("Values to test (comma-separated)", "2, 4, 8")
                            try:
                                # Simple parsing
                                hp_vals = []
                                for v in hp_vals_str.split(","):
                                    v = v.strip()
                                    if v.isdigit(): hp_vals.append(int(v))
                                    elif '.' in v: hp_vals.append(float(v))
                                    elif v.lower() == 'none': hp_vals.append(None)
                                    elif v.lower() == 'true': hp_vals.append(True)
                                    elif v.lower() == 'false': hp_vals.append(False)
                                    else: hp_vals.append(v)
                            except:
                                hp_vals = [v.strip() for v in hp_vals_str.split(",")]
                        else:
                            st.warning("Model does not expose hyperparameters.")
                    else:
                        st.info("Load a model first to view its hyperparameters.")

                if "Calibration Stability" in test_types:
                    st.info("ℹ️ Calibration stability uses Cross-Validation (5 splits) to calculate the Brier Score.")

                if df_stab_ref is not None and target_col and target_col in df_stab_ref.columns and loaded_pipeline is not None:
                    if st.button("🚀 Run Stability Analysis", type="primary"):
                        if not test_types:
                            st.warning("Please select at least one stability test to run.")
                        else:
                            with st.spinner("Preparing stability engine..."):
                                try:
                                    # Prepare Model and Data
                                    X_raw = df_stab_ref.drop(columns=[target_col])
                                    y_raw = df_stab_ref[target_col]

                                    # Process Data using AutoMLDataProcessor
                                    from src.core.processor import AutoMLDataProcessor
                                    from sklearn.pipeline import Pipeline
                                    is_pipeline = isinstance(actual_model, Pipeline)

                                    if is_pipeline:
                                        # If the loaded model is already a Pipeline, it expects raw DataFrame input.
                                        X_stab, y_stab = X_raw, y_raw
                                        processor = None # Override to None since internal transformer handles it
                                    else:
                                        # Use or create an external processor for bare estimators
                                        processor = st.session_state.get('processor')
                                        if not processor:
                                            st.info("⚠️ Active preprocessor not found in session (model loaded from registry). Fitting a temporary encoder for the stability test.")
                                            processor = AutoMLDataProcessor(target_column=target_col, task_type=task_type_sel, enable_dfs=False, dfs_depth=1)
                                            X_stab, y_stab = processor.fit_transform(df_stab_ref)
                                        else:
                                            old_target = processor.target_column
                                            processor.target_column = target_col
                                            X_stab, y_stab = processor.transform(df_stab_ref)
                                            processor.target_column = old_target

                                    if y_stab is None:
                                        y_stab = y_raw

                                    from src.engines.stability import StabilityAnalyzer
                                    analyzer = StabilityAnalyzer(base_model=actual_model, X=X_stab, y=y_stab, task_type=task_type_sel)

                                    # Execute Tests Sequentially
                                    for t_idx, tt in enumerate(test_types):
                                        st.markdown("---")
                                        st.markdown(f"### ⚙️ {tt}")
                                        with st.spinner(f"Running {tt}..."):
                                            if "General Stability" in tt:
                                                report = analyzer.run_general_stability_check(n_iterations=n_iters)

                                                st.markdown("##### 🎲 Seed Stability (Initialization Variance)")
                                                if not report['seed_stability'].empty:
                                                    st.dataframe(report['seed_stability'][['mean', 'std', 'stability_score']].style.highlight_max(axis=0, subset=['stability_score'], color='lightgreen'))
                                                else:
                                                    st.warning("Seed test yielded empty metrics.")

                                                st.markdown("##### 🔀 Split Stability (Data Variance)")
                                                if not report['split_stability'].empty:
                                                    st.dataframe(report['split_stability'][['mean', 'std', 'stability_score']].style.highlight_max(axis=0, subset=['stability_score'], color='lightgreen'))
                                                else:
                                                    st.warning("Split test yielded empty metrics.")

                                            elif "Seed Stability" in tt:
                                                raw_res = analyzer.run_seed_stability(n_iterations=n_iters)
                                                agg_res = analyzer.calculate_stability_metrics(raw_res)
                                                st.dataframe(agg_res)
                                                with st.expander("View Raw Iterations Data"):
                                                    st.dataframe(raw_res)

                                            elif "Split Stability" in tt:
                                                raw_res = analyzer.run_split_stability(n_splits=n_iters)
                                                agg_res = analyzer.calculate_stability_metrics(raw_res)
                                                st.dataframe(agg_res)
                                                with st.expander("View Raw Iterations Data"):
                                                    st.dataframe(raw_res)

                                            elif "Hyperparameter Stability" in tt:
                                                if hp_name and hp_vals:
                                                    raw_res = analyzer.run_hyperparameter_stability(hp_name, hp_vals)
                                                    agg_res = analyzer.calculate_stability_metrics(raw_res)
                                                    st.markdown(f"**Hyperparameter:** `{hp_name}`")
                                                    st.dataframe(agg_res)
                                                    with st.expander("View Raw Iterations Data"):
                                                        st.dataframe(raw_res)
                                                else:
                                                    st.error("Missing hyperparameter configuration.")

                                            elif "Noise Injection" in tt:
                                                raw_res = analyzer.run_noise_injection_stability(noise_level=noise_level, n_iterations=n_iters)
                                                agg_res = analyzer.calculate_stability_metrics(raw_res)
                                                st.markdown(f"**Results under {noise_level*100:.1f}% noise**")
                                                st.dataframe(agg_res)
                                                with st.expander("View Raw Iterations Data"):
                                                    st.dataframe(raw_res)

                                            elif "Slice Stability" in tt:
                                                if slice_col:
                                                    res = analyzer.run_slice_stability(slice_col)
                                                    st.markdown(f"**Fairness & Slice Stability across `{slice_col}`**")
                                                    st.dataframe(res)
                                                else:
                                                    st.error("Please select a categorical column to test slice stability.")

                                            elif "Missing Value" in tt:
                                                res = analyzer.run_missing_value_robustness()
                                                st.markdown("**Imputation Resilience (Performance at different NaN rates)**")
                                                st.dataframe(res)

                                            elif "Calibration" in tt:
                                                if task_type_sel != "classification":
                                                    st.error("Calibration test is only available for Classification tasks.")
                                                else:
                                                    res = analyzer.run_calibration_stability(n_splits=5)
                                                    st.markdown("**Cross-Validated Brier Scores (Lower is better)**")
                                                    if 'error' in res.columns:
                                                        st.error(res.iloc[0]['error'])
                                                    else:
                                                        metrics = analyzer.calculate_stability_metrics(res)
                                                        st.dataframe(metrics)
                                                        with st.expander("View Splits"):
                                                            st.dataframe(res)

                                            elif "NLP Text" in tt:
                                                tf_func = processor.transform if processor else None
                                                if tf_func:
                                                    # Need to temporarily unset target_column on processor so it doesn't fail parsing raw X
                                                    old_tgt = processor.target_column
                                                    processor.target_column = None

                                                res = analyzer.run_nlp_robustness(
                                                    n_iterations=n_iters, 
                                                    typo_probability=0.1,
                                                    X_raw=X_raw,
                                                    transform_func=tf_func
                                                )

                                                if tf_func:
                                                    processor.target_column = old_tgt

                                                st.markdown("**NLP Robustness (Text Injection/Typos)**")
                                                if 'error' in res.columns:
                                                    st.error(res.iloc[0]['error'])
                                                else:
                                                    metrics = analyzer.calculate_stability_metrics(res)
                                                    st.dataframe(metrics)
                                                    with st.expander("View Iterations"):
                                                        st.dataframe(res)

                                    st.success("Analysis Complete!")

                                except Exception as e:
                                    import traceback
                                    err_trace = traceback.format_exc()
                                    st.error(f"Error executing Stability Analysis: {e}")
                                    with st.expander("Error details"):
                                        st.code(err_trace)
                elif df_stab_ref is not None:
                    st.error(f"Target column '{target_col}' not found in the selected dataset.")
                else:
                    st.info("Wait for dataset selection to enable analysis.")
