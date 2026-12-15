"""Data and drift section."""
from src.core.data_lake import EXCEL_SUFFIXES
from src.ui.common import (
    datalake,
    get_cached_dataframe,
    get_cached_datasets,
    get_cached_versions,
    io,
    os,
    pd,
    px,
    st,
)


def render():
    st.markdown("""
    <div class='hero-header'>
      <div class='hero-title'>📦 Data Lake & Management</div>
      <div class='hero-subtitle'>Catalog, version, and analyze your datasets.</div>
    </div>""", unsafe_allow_html=True)

    data_tabs = st.tabs(["🗄️ Data Management", "📉 Drift Detection"])

    with data_tabs[0]:
        col_dl1, col_dl2 = st.columns([2, 1])
        with col_dl1:
            st.markdown("<div class='ui-card'>", unsafe_allow_html=True)
            st.subheader("📤 Upload New Data")
            uploaded_files = st.file_uploader("Upload Data (CSV, Excel, JSON, Parquet, TXT, ZIP)", type=["csv", "xlsx", "xls", "json", "parquet", "txt", "zip"], accept_multiple_files=True, label_visibility="collapsed")

            # --- Advanced Parser Options ---
            with st.expander("⚙️ Manual Dataset Parsing", expanded=False):
                col_p1, col_p2 = st.columns(2)
                with col_p1:
                    parse_format = st.selectbox("File Format", ["Auto (Extension)", "Delimited (CSV)", "Excel workbook", "JSON Lines", "Parquet file", "Plain text"])
                    parse_delim = st.selectbox("Delimiter", [",", ";", "\\t (Tab)", " ", "|", "Custom"])
                    if parse_delim == "Custom":
                        custom_delim = st.text_input("Custom Delimiter", ",")
                        actual_delim = custom_delim
                    else:
                        delim_map = {",": ",", ";": ";", "\\t (Tab)": "\t", " ": " ", "|": "|"}
                        actual_delim = delim_map.get(parse_delim, ",")
                with col_p2:
                    parse_enc = st.selectbox("Encoding", ["utf-8", "utf-8-sig", "latin1", "ascii", "utf-16", "windows-1252"])
                    parse_header = st.selectbox("Column headers", ["All files have the same headers", "No header"])
                    actual_header = 0 if "All" in parse_header else None
                    replace_existing = st.checkbox("Replace if already exists", value=True)

            if uploaded_files:
                for uploaded_file in uploaded_files:
                    stem, ext = os.path.splitext(uploaded_file.name)
                    ext = ext.lower()

                    df_preview = None
                    try:
                        # Determine actual format
                        fmt = ext
                        if parse_format == "Delimited (CSV)": fmt = '.csv'
                        elif parse_format == "Excel workbook": fmt = '.xlsx'
                        elif parse_format == "JSON Lines": fmt = '.json'
                        elif parse_format == "Parquet file": fmt = '.parquet'
                        elif parse_format == "Plain text": fmt = '.txt'

                        if fmt == '.csv':
                            df_preview = pd.read_csv(uploaded_file, sep=actual_delim, encoding=parse_enc, header=actual_header)
                        elif fmt in EXCEL_SUFFIXES:
                            # The engine follows the content: an .xls renamed to .xlsx still opens.
                            workbook = pd.ExcelFile(uploaded_file)
                            sheet = workbook.sheet_names[0]
                            if len(workbook.sheet_names) > 1:
                                sheet = st.selectbox(f"Sheet of {uploaded_file.name}", workbook.sheet_names,
                                                     key=f"sheet_{uploaded_file.name}")
                            df_preview = workbook.parse(sheet, header=actual_header)
                        elif fmt == '.json':
                            df_preview = pd.read_json(uploaded_file, orient='records', lines=True)
                        elif fmt == '.parquet':
                            df_preview = pd.read_parquet(uploaded_file)
                    except Exception as e:
                        st.warning(f"Preview unavailable for {uploaded_file.name}: {e}")

                    with st.expander(f"👁️ Preview: {uploaded_file.name}", expanded=True):
                        if df_preview is not None:
                            st.dataframe(df_preview.head(5), use_container_width=True)
                        elif ext == '.txt' or fmt == '.txt':
                            uploaded_file.seek(0)
                            st.text(uploaded_file.getvalue().decode(parse_enc, errors='ignore')[:500] + "...")
                        elif ext == '.zip':
                            st.info("ZIP file detected. Generally used for CV or raw data.")
                        else:
                            st.info("Non-tabular format or error processing.")

                    dataset_name = st.text_input("Name as (slug)", stem, key=f"name_{uploaded_file.name}")

                    if df_preview is not None and actual_header is None:
                        new_cols = st.text_input("Rename Columns (comma separated)", value=",".join([f"col_{i}" for i in range(len(df_preview.columns))]), key=f"cols_{uploaded_file.name}")
                        if new_cols:
                            try:
                                df_preview.columns = [c.strip() for c in new_cols.split(",")]
                            except:
                                st.error("Column count mismatch.")

                    if st.button(f"📥 Save {uploaded_file.name}", key=f"save_{uploaded_file.name}", type="primary"):
                        if df_preview is not None:
                            # Use Datake storage - saves as CSV by default locally
                            csv_buffer = io.StringIO()
                            df_preview.to_csv(csv_buffer, index=False)
                            path = datalake.save_raw_file(csv_buffer.getvalue().encode('utf-8'), dataset_name, f"{stem}.csv")
                            st.session_state['df'] = df_preview
                            st.session_state['dataset_path'] = os.path.abspath(path)
                        else:
                            uploaded_file.seek(0)
                            path = datalake.save_raw_file(uploaded_file.getvalue(), dataset_name, uploaded_file.name)
                            st.session_state['dataset_path'] = os.path.abspath(path)
                        st.success(f"Dataset '{dataset_name}' saved to lake!")
            st.markdown("</div>", unsafe_allow_html=True)

        with col_dl2:
            st.markdown("<div class='ui-card'>", unsafe_allow_html=True)
            st.subheader("🔍 Explore & Load")
            datasets = get_cached_datasets()
            selected_ds = st.selectbox("Select Dataset", [""] + datasets, key="data_load_sel")
            if selected_ds:
                versions = datalake.list_versions(selected_ds)
                selected_ver = st.selectbox("Version", versions, key="data_ver_sel")

                # Info card
                with st.container():
                    c1, c2 = st.columns(2)
                    with c1:
                        if st.button("🗑 Delete Version", key="del_ds_ver", use_container_width=True):
                            datalake.delete_version(selected_ds, selected_ver)
                            st.cache_data.clear() # Clear cache on delete
                            st.success(f"Deleted {selected_ver}")
                            st.rerun()
                    with c2:
                        if st.button("👁 Load Preview", key="load_ds_ver", type="primary"):
                            df_preview = get_cached_dataframe(selected_ds, selected_ver)
                            st.session_state['data_preview_df'] = df_preview
                            # Also save the path
                            ver_path = datalake.get_version_path(selected_ds, selected_ver)
                            st.session_state['dataset_path'] = os.path.abspath(ver_path)
            st.markdown("</div>", unsafe_allow_html=True)

        if 'data_preview_df' in st.session_state:
            st.divider()
            st.subheader("📊 Data Preview")
            st.dataframe(st.session_state['data_preview_df'], use_container_width=True)

    with data_tabs[1]:
        st.markdown("""
        <div class='ui-card'>
          <div style='font-weight:700; font-size:1.1rem;'>📉 Data Drift Analysis</div>
          <div style='color:#8b949e; font-size:0.85rem; margin-bottom:16px;'>Compare two datasets to detect distribution shifts between training (reference) and inference (current) data.</div>
        </div>""", unsafe_allow_html=True)

        col_dr1, col_dr2 = st.columns(2)
        with col_dr1:
            st.markdown("<div class='ui-card'>", unsafe_allow_html=True)
            st.markdown("##### 1. Reference Data (Baseline)")
            ref_ds = st.selectbox("Reference Dataset", [""] + get_cached_datasets(), key="drift_ref_ds")
            df_ref = None
            if ref_ds:
                ref_ver = st.selectbox("Reference Version", get_cached_versions(ref_ds), key="drift_ref_ver")
                df_ref = get_cached_dataframe(ref_ds, ref_ver)
                st.write(f"Reference Loaded: {df_ref.shape}")
            st.markdown("</div>", unsafe_allow_html=True)

        with col_dr2:
            st.markdown("<div class='ui-card'>", unsafe_allow_html=True)
            st.markdown("##### 2. Current Data (Target)")
            curr_ds = st.selectbox("Current Dataset", [""] + get_cached_datasets(), key="drift_curr_ds")
            df_curr = None
            if curr_ds:
                curr_ver = st.selectbox("Current Version", get_cached_versions(curr_ds), key="drift_curr_ver")
                df_curr = get_cached_dataframe(curr_ds, curr_ver)
                st.write(f"Current Loaded: {df_curr.shape}")
            st.markdown("</div>", unsafe_allow_html=True)

        if df_ref is not None and df_curr is not None:
            if st.button("🚀 Run Drift Detection", key="drift_run_btn", type="primary"):
                with st.spinner("Calculating Drift Metrics (KS + Chi-square)..."):
                    from src.core.drift import DriftDetector

                    drifts = DriftDetector.detect_drift(df_ref, df_curr)
                    if not drifts:
                        st.error("The two datasets share no columns, so there is nothing to compare.")
                    else:
                        drift_report = []
                        for col, report in drifts.items():
                            drift_detected = report['drift_detected']
                            if report['test'] == 'skipped_high_cardinality':
                                verdict = "Not Tested"
                            else:
                                verdict = "Drift" if drift_detected else "Stable"
                            drift_report.append({
                                "Feature": col,
                                "Type": report['feature_type'],
                                "Test": report['test'],
                                "Statistic": f"{report['statistic']:.4f}",
                                "P-Value": f"{report['p_value']:.4f}",
                                "Status": verdict
                            })

                        st.divider()
                        st.markdown("### 📊 Distribution Comparison")
                        # Histograms only for numeric features; a categorical shift is
                        # visible in the summary table's chi-square row.
                        for col, report in drifts.items():
                            if report['feature_type'] != 'numeric':
                                continue
                            with st.expander(f"Feature: {col} - {'🔴' if report['drift_detected'] else '🟢'}", expanded=False):
                                fig = px.histogram(df_ref, x=col, color_discrete_sequence=['#2f80ed'], opacity=0.5, nbins=30, title=f"Distribution Shift: {col}")
                                fig.add_histogram(x=df_curr[col], name='Current', marker_color='#ef4444', opacity=0.5)
                                fig.update_layout(barmode='overlay')
                                st.plotly_chart(fig, use_container_width=True)

                        st.markdown("### 📋 Drift Summary Table")
                        st.dataframe(pd.DataFrame(drift_report), use_container_width=True)
