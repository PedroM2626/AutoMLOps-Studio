"""Overview section."""
from src.ui.common import (
    JobStatus,
    get_cached_all_runs,
    get_cached_datasets,
    get_cached_registered_models,
    st,
)


def render():
    st.markdown("""
        <div class='hero-header'>
            <div class='hero-title'>🏠 Overview</div>
            <div class='hero-subtitle'>Operational snapshot of datasets, experiments, registry, and training activity.</div>
        </div>""", unsafe_allow_html=True)

    ov_runs = get_cached_all_runs()
    ov_models = get_cached_registered_models()
    ov_datasets = get_cached_datasets()
    ov_active_jobs = 0
    if 'job_manager' in st.session_state:
            ov_active_jobs = len(st.session_state['job_manager'].list_jobs(status=JobStatus.RUNNING))

    o1, o2, o3, o4 = st.columns(4)
    with o1:
            st.markdown(f"""
                <div class='ui-metric' style='border-left-color:#2f80ed;'>
                    <div class='metric-value'>{len(ov_runs)}</div>
                    <div class='metric-label'>Experiments</div>
                </div>""", unsafe_allow_html=True)
    with o2:
            st.markdown(f"""
                <div class='ui-metric' style='border-left-color:#27ae60;'>
                    <div class='metric-value'>{len(ov_models)}</div>
                    <div class='metric-label'>Models</div>
                </div>""", unsafe_allow_html=True)
    with o3:
            st.markdown(f"""
                <div class='ui-metric' style='border-left-color:#8b5cf6;'>
                    <div class='metric-value'>{len(ov_datasets)}</div>
                    <div class='metric-label'>Datasets</div>
                </div>""", unsafe_allow_html=True)
    with o4:
            st.markdown(f"""
                <div class='ui-metric' style='border-left-color:#f59e0b;'>
                    <div class='metric-value'>{ov_active_jobs}</div>
                    <div class='metric-label'>Active Jobs</div>
                </div>""", unsafe_allow_html=True)

    st.markdown("""
        <div class='ui-card' style='margin-top:14px;'>
            <div style='font-weight:700;margin-bottom:8px;'>Quick Start</div>
            <div style='color:#8b949e;'>1. Go to Data and load a dataset.</div>
            <div style='color:#8b949e;'>2. Configure the AutoML wizard and submit an experiment.</div>
            <div style='color:#8b949e;'>3. Track progress in Experiments and deploy from Registry.</div>
        </div>""", unsafe_allow_html=True)
