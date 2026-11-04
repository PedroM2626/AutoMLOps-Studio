"""Left navigation rail: section picker, system counters, DagsHub connection."""
from src import __version__
from src.ui.common import (
    JobStatus,
    get_cached_all_runs,
    get_cached_datasets,
    get_cached_registered_models,
    mask_tracking_uri,
    mlflow,
    os,
    st,
)


def render_sidebar():
    with st.sidebar:
        if os.environ.get('IS_ELECTRON_APP') == 'true':
            st.markdown('<span class="badge badge-queued">🖥️ Desktop</span>', unsafe_allow_html=True)
        st.markdown(f"""
    <div style='text-align:center; padding:10px 0;'>
        <h1 style='font-size:1.5rem; margin-bottom:0;'>🚀 AutoMLOps</h1>
        <p style='color:#8b949e; font-size:0.8rem;'>Studio v{__version__}</p>
    </div>
    """, unsafe_allow_html=True)

        NAV_ITEMS = [
            "🏠 Overview",
            "🗄️ Data",
            "⚙️ AutoML",
            "🤖 Reinforcement Learning",
            "🧪 Experiments",
            "📦 Registry & Deploy",
            "📉 Monitoring",
            "🔮 What-If Simulator",
        ]
        nav_default = st.session_state.get('main_nav', NAV_ITEMS[0])
        if nav_default not in NAV_ITEMS:
            nav_default = NAV_ITEMS[0]
        st.markdown("<p style='font-size:0.7rem;text-transform:uppercase;letter-spacing:1px;color:#8b949e;margin-bottom:8px;'>Navigation</p>", unsafe_allow_html=True)
        st.radio(
            "Main Navigation",
            NAV_ITEMS,
            index=NAV_ITEMS.index(nav_default),
            key="main_nav",
            label_visibility="collapsed"
        )

        # Pre-fetch sidebar data with cache
        all_runs_sidebar = get_cached_all_runs()
        reg_models_sidebar = get_cached_registered_models()

        # Correctly access job manager from session state if available, or create transient one
        if 'job_manager' in st.session_state:
            jm_sidebar = st.session_state['job_manager']
            active_jobs_count = len(jm_sidebar.list_jobs(status=JobStatus.RUNNING))
        else:
            active_jobs_count = 0

        st.markdown("<p style='font-size:0.7rem;text-transform:uppercase;letter-spacing:1px;color:#8b949e;margin-bottom:8px;'>SYSTEM OVERVIEW</p>", unsafe_allow_html=True)
        m1, m2 = st.columns(2)
        with m1:
            st.markdown(f"""
        <div class='ui-metric' style='border-left-color:#2f80ed;'>
          <div class='metric-value'>{len(all_runs_sidebar)}</div>
          <div class='metric-label'>🧪 Experiments</div>
        </div>""", unsafe_allow_html=True)
        with m2:
            st.markdown(f"""
        <div class='ui-metric' style='border-left-color:#27ae60;'>
          <div class='metric-value'>{len(reg_models_sidebar)}</div>
          <div class='metric-label'>📦 Models</div>
        </div>""", unsafe_allow_html=True)

        st.markdown('<br>', unsafe_allow_html=True)
        m3, m4 = st.columns(2)
        with m3:
            datasets_count = len(get_cached_datasets())
            st.markdown(f"""
        <div class='ui-metric' style='border-left-color:#8b5cf6;'>
          <div class='metric-value'>{datasets_count}</div>
          <div class='metric-label'>🗄️ Datasets</div>
        </div>""", unsafe_allow_html=True)
        with m4:
            active_badge = f"<span class='badge badge-{'running' if active_jobs_count > 0 else 'done'}'>{active_jobs_count} active</span>" if active_jobs_count > 0 else "<span class='badge badge-done'>idle</span>"
            st.markdown(f"""
        <div class='ui-metric' style='border-left-color:#f59e0b;'>
          <div class='metric-value' style='font-size:1.2rem;'>{active_badge}</div>
          <div class='metric-label'>⚙️ Engine</div>
        </div>""", unsafe_allow_html=True)

        st.divider()
        st.markdown("<p style='font-size:0.7rem;text-transform:uppercase;letter-spacing:1px;color:#8b949e;margin-bottom:8px;'>ACTIVE DATASET</p>", unsafe_allow_html=True)
        if 'train_df' in st.session_state:
            tdf = st.session_state['train_df']
            task_lbl = st.session_state.get('current_task', 'N/A')
            st.markdown(f"""
        <div class='ui-card' style='padding:12px;margin-bottom:8px;border-left:3px solid #27ae60;'>
          <div style='font-size:0.72rem;color:#8b949e;'>TRAIN SET</div>
          <div style='font-weight:600;'>{tdf.shape[0]:,} rows × {tdf.shape[1]} cols</div>
          <span class='badge badge-running' style='margin-top:6px;display:inline-block;'>{task_lbl}</span>
        </div>""", unsafe_allow_html=True)
        elif 'df' in st.session_state:
            df_s = st.session_state['df']
            st.markdown(f"""
        <div class='ui-card' style='padding:12px;margin-bottom:8px;'>
          <div style='font-size:0.72rem;color:#8b949e;'>DATASET</div>
          <div style='font-weight:600;'>{df_s.shape[0]:,} rows × {df_s.shape[1]} cols</div>
        </div>""", unsafe_allow_html=True)
        else:
            st.markdown("<div style='color:#8b949e;font-size:0.82rem;'>⚠️ No dataset loaded</div>", unsafe_allow_html=True)

        st.divider()

        # DagsHub Integration
        with st.expander("☁️ DagsHub Integration"):
            st.caption("Connect to your DagsHub repository to save experiments remotely.")
            env_user = os.environ.get("MLFLOW_TRACKING_USERNAME", "")
            env_pass = os.environ.get("MLFLOW_TRACKING_PASSWORD", "")
            env_uri = os.environ.get("MLFLOW_TRACKING_URI", "")
            default_repo = ""
            if "dagshub.com" in env_uri:
                try:
                    parts = env_uri.split("dagshub.com/")
                    if len(parts) > 1:
                        repo_part = parts[1].split(".mlflow")[0]
                        if "/" in repo_part:
                            default_repo = repo_part.split("/")[1]
                except:
                    pass

            dh_user = st.text_input("DagsHub Username", value=env_user, key="dh_user_input")
            dh_repo = st.text_input("Repository Name", value=default_repo, key="dh_repo_input")
            # The token is never pre-filled: a widget value is sent to every client that opens
            # this page, which is fine on a laptop and a leak on a hosted Space. The environment
            # credential is used directly when the field is left empty.
            dh_token = st.text_input(
                "DagsHub Token (API Key)",
                value="",
                type="password",
                key="dh_token_input",
                help="From the environment" if env_pass else "Required to connect",
            )

            col_dh1, col_dh2 = st.columns(2)
            with col_dh1:
                if st.button("Connect", key="dh_connect_btn"):
                    effective_token = dh_token or env_pass
                    if dh_user and dh_repo and effective_token:
                        try:
                            os.environ["MLFLOW_TRACKING_USERNAME"] = dh_user
                            os.environ["MLFLOW_TRACKING_PASSWORD"] = effective_token
                            remote_uri = f"https://dagshub.com/{dh_user}/{dh_repo}.mlflow"
                            os.environ["MLFLOW_TRACKING_URI"] = remote_uri
                            mlflow.set_tracking_uri(remote_uri)
                            try:
                                mlflow.search_experiments(max_results=1)
                                st.session_state['dagshub_connected'] = True
                                st.session_state['mlflow_uri'] = remote_uri
                                st.success("Connected!")
                            except Exception as e:
                                st.error(f"Failed: {e}")
                                local_uri = "sqlite:///mlflow.db"
                                mlflow.set_tracking_uri(local_uri)
                                os.environ["MLFLOW_TRACKING_URI"] = local_uri
                        except Exception as e:
                            st.error(f"Error: {e}")
                    else:
                        st.warning("Fill all fields.")
            with col_dh2:
                is_dagshub = "dagshub.com" in mlflow.get_tracking_uri()
                if st.button("Disconnect", disabled=not is_dagshub, key="dh_disconnect_btn"):
                    local_uri = "sqlite:///mlflow.db"
                    mlflow.set_tracking_uri(local_uri)
                    os.environ["MLFLOW_TRACKING_URI"] = local_uri
                    if "MLFLOW_TRACKING_USERNAME" in os.environ:
                        del os.environ["MLFLOW_TRACKING_USERNAME"]
                    if "MLFLOW_TRACKING_PASSWORD" in os.environ:
                        del os.environ["MLFLOW_TRACKING_PASSWORD"]
                    st.session_state['dagshub_connected'] = False
                    st.info("Disconnected.")
                    st.rerun()

            current_uri = mlflow.get_tracking_uri()
            if "dagshub.com" in current_uri:
                st.success("🟢 Connected to DagsHub")
            else:
                st.info("⚪ Local MLflow (SQLite)")

        current_uri = mlflow.get_tracking_uri()
        st.caption(f"Tracking URI: `{mask_tracking_uri(current_uri)}`")
