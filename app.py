import sys
import os

# Ensure repository root is on sys.path so `src` package imports work
# when Streamlit/other runners change the current working directory.
ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


def main():
    from src.ui.common import TrainingJobManager, st  # importing it also loads .env
    from src.ui.theme import apply_theme
    from src.ui.sidebar import render_sidebar
    from src.ui.sections import overview, data, monitoring, automl, reinforcement_learning, experiments, registry, whatif

    # 🎨 Page config & full dark design system
    try:
        st.set_page_config(
            page_title="AutoMLOps Studio",
            page_icon="🚀",
            layout="wide",
            initial_sidebar_state="expanded"
        )
    except st.errors.StreamlitAPIException:
        print("ERROR: This app must be run with Streamlit.")
        print("Please run: streamlit run app.py")
        sys.exit(1)


    apply_theme()
    render_sidebar()

    # 🎨 Hero Header
    st.markdown("""
<div class='hero-header'>
  <div class='hero-title'>AutoMLOps Studio</div>
  <div class='hero-subtitle'>Automated Machine Learning & MLOps Platform</div>
</div>
""", unsafe_allow_html=True)

    # Session state initialization
    if 'trials_data' not in st.session_state: st.session_state['trials_data'] = []
    if 'best_model' not in st.session_state: st.session_state['best_model'] = None
    if 'job_manager' not in st.session_state or not isinstance(st.session_state.get('job_manager'), TrainingJobManager):
        # Streamlit hot-reload can keep stale instances from an older class object,
        # which breaks multiprocessing pickling on Windows spawn.
        st.session_state['job_manager'] = TrainingJobManager()
    if 'mlflow_cache' not in st.session_state:
        st.session_state['mlflow_cache'] = {}
    # Pipeline wizard state
    if 'automl_step' not in st.session_state: st.session_state['automl_step'] = 0
    if 'automl_config' not in st.session_state: st.session_state['automl_config'] = {}

    # poll_updates moved to Experiments tab fragment for performance


    SECTIONS = {
        "🏠 Overview": overview.render,
        "🗄️ Data": data.render,
        "⚙️ AutoML": automl.render,
        "🤖 Reinforcement Learning": reinforcement_learning.render,
        "🧪 Experiments": experiments.render,
        "📦 Registry & Deploy": registry.render,
        "📉 Monitoring": monitoring.render,
        "🔮 What-If Simulator": whatif.render,
    }

    current_main_section = st.session_state.get('main_nav', '🏠 Overview')
    SECTIONS.get(current_main_section, overview.render)()


# Streamlit runs this file as "__main__". A training job is a new process that imports it again
# as "__mp_main__", and demo/streamlit_app.py imports main() from it.
# The job must not load and draw the whole interface before it begins to train.
if __name__ == "__main__":
    main()
