"""Reinforcement learning section."""
from src.ui.common import (
    ROOT_DIR,
    AutoMLOrchestrator,
    D3RLPY_AVAILABLE,
    DataLake,
    OfflineRLTrainer,
    RLTrainer,
    STABLE_BASELINES_AVAILABLE,
    TrainingJobManager,
    datetime,
    get_available_rl_environments,
    mlflow,
    os,
    pd,
    px,
    safe_upload_filename,
    st,
)


def render():
    st.markdown("""
    <div class='hero-header'>
      <div class='hero-title'>🤖 Reinforcement Learning</div>
      <div class='hero-subtitle'>Train intelligent agents that learn from interaction with environments (Online) or from existing trajectories (Offline).</div>
    </div>""", unsafe_allow_html=True)

    if not STABLE_BASELINES_AVAILABLE:
        st.error("""
        Stable Baselines3 and Gymnasium are not installed!
        
        Please install them with:
        ```
        pip install stable-baselines3[extra] gymnasium optuna psutil pyyaml
        ```
        """)
    else:
        if 'rl_training_history' not in st.session_state:
            st.session_state['rl_training_history'] = []

        rl_tab1, rl_tab2, rl_tab3 = st.tabs(["🤖 Online RL", "📦 Offline RL", "📊 Visualize Trajectories"])

        with rl_tab1:
            col_config, col_visuals = st.columns([1, 1])

            with col_config:
                st.markdown("<div class='ui-card'>", unsafe_allow_html=True)
                st.subheader("⚙️ Agent Configuration")

                use_custom_env = st.checkbox("Use custom environment", value=False)
                custom_env_path = None

                if use_custom_env:
                    uploaded_file = st.file_uploader("Upload .py file with gym.Env class", type=['py'])
                    if uploaded_file:
                        custom_env_dir = os.path.join(ROOT_DIR, "tmp")
                        os.makedirs(custom_env_dir, exist_ok=True)
                        # The browser-supplied filename is attacker-controlled: keep only a
                        # flat .py basename so it cannot escape tmp/ via separators or "..".
                        safe_env_name = safe_upload_filename(uploaded_file.name, "py")
                        if safe_env_name is None:
                            st.error("❌ Invalid environment file name. Use a plain name like cartpole_env.py")
                        else:
                            custom_env_path = os.path.join(custom_env_dir, safe_env_name)
                            with open(custom_env_path, "wb") as f:
                                f.write(uploaded_file.getbuffer())
                            st.success(f"✅ File saved to: {custom_env_path}")

                available_envs = get_available_rl_environments()
                env_id = st.selectbox(
                    "🌍 Environment",
                    available_envs,
                    index=0,
                    disabled=use_custom_env
                )

                algorithm = st.selectbox(
                    "🤖 Algorithm",
                    list(RLTrainer.ALGORITHM_DISPLAY_NAMES.keys()),
                    format_func=lambda x: RLTrainer.ALGORITHM_DISPLAY_NAMES[x]
                )

                total_timesteps = st.number_input(
                    "⏱️ Total Timesteps",
                    min_value=1000,
                    max_value=10_000_000,
                    value=10_000,
                    step=10_000
                )

                policy = st.selectbox(
                    "🧠 Policy (Neural Network)",
                    ["MlpPolicy", "CnnPolicy"],
                    index=0
                )

                use_optuna = st.checkbox("Use Optuna for hyperparameter optimization", value=False)
                if use_optuna:
                    optuna_trials = st.number_input(
                        "Number of Optuna trials",
                        min_value=5,
                        max_value=100,
                        value=20,
                        step=5
                    )

                save_trajectories = st.checkbox("Save trajectories to Data Lake", value=False)

            st.divider()
            st.subheader("📦 Wrappers")

            wrappers = []
            use_framestack = st.checkbox("FrameStack", value=False)
            if use_framestack:
                n_stack = st.number_input("Number of frames", min_value=2, max_value=8, value=4, step=1)
                wrappers.append({"name": "FrameStack", "params": {"n_stack": n_stack}})

            use_grayscale = st.checkbox("GrayScaleObservation", value=False)
            if use_grayscale:
                wrappers.append({"name": "GrayScaleObservation", "params": {}})

            use_resize = st.checkbox("ResizeObservation", value=False)
            if use_resize:
                resize_shape = st.number_input("Image size", min_value=32, max_value=256, value=84, step=4)
                wrappers.append({"name": "ResizeObservation", "params": {"shape": resize_shape}})

            use_norm_obs = st.checkbox("NormalizeObservation", value=False)
            if use_norm_obs:
                wrappers.append({"name": "NormalizeObservation", "params": {}})

            use_norm_rew = st.checkbox("NormalizeReward", value=False)
            if use_norm_rew:
                wrappers.append({"name": "NormalizeReward", "params": {}})

            st.divider()
            st.subheader("📊 Hyperparameters")

            if algorithm == "ppo":
                lr = st.number_input("Learning Rate", value=3e-4, format="%.6f")
                gamma = st.number_input("Gamma", value=0.99, format="%.2f")
                n_steps = st.number_input("N Steps", value=2048, min_value=32, step=256)
                batch_size = st.number_input("Batch Size", value=64, min_value=8, step=8)
                clip_range = st.number_input("Clip Range", value=0.2, format="%.2f")
                hyperparams = {
                    "learning_rate": lr,
                    "gamma": gamma,
                    "n_steps": n_steps,
                    "batch_size": batch_size,
                    "clip_range": clip_range
                }
            elif algorithm == "dqn":
                lr = st.number_input("Learning Rate", value=1e-3, format="%.6f")
                gamma = st.number_input("Gamma", value=0.99, format="%.2f")
                buffer_size = st.number_input("Buffer Size", value=1_000_000, min_value=10_000, step=100_000)
                learning_starts = st.number_input("Learning Starts", value=50_000, min_value=1000, step=10_000)
                target_update_interval = st.number_input("Target Update Interval", value=10_000, min_value=1000, step=1000)
                hyperparams = {
                    "learning_rate": lr,
                    "gamma": gamma,
                    "buffer_size": buffer_size,
                    "learning_starts": learning_starts,
                    "target_update_interval": target_update_interval
                }
            else:
                lr = st.number_input("Learning Rate", value=3e-4, format="%.6f")
                gamma = st.number_input("Gamma", value=0.99, format="%.2f")
                hyperparams = {
                    "learning_rate": lr,
                    "gamma": gamma
                }

            st.markdown("</div>", unsafe_allow_html=True)

            col_train, col_eval, col_save, col_job = st.columns(4)
            with col_train:
                if st.button("🚀 Start Training", type="primary", use_container_width=True):
                    progress_bar = st.progress(0)
                    status_text = st.empty()

                    try:
                        orchestrator = AutoMLOrchestrator({
                            'env_id': env_id,
                            'algorithm': algorithm,
                            'total_timesteps': total_timesteps,
                            'policy': policy,
                            'custom_env_path': custom_env_path,
                            'wrappers': wrappers,
                            'use_optuna': use_optuna,
                            'optuna_trials': optuna_trials if use_optuna else 20,
                            'save_trajectories': save_trajectories,
                            'hyperparams': hyperparams,
                            'data_lake_base_path': os.path.join(ROOT_DIR, "data_lake")
                        })

                        status_text.text("Training...")
                        trainer, model, eval_results = orchestrator.run_rl_training()

                        st.session_state['rl_trainer'] = trainer

                        if trainer.callback:
                            history_entry = {
                                'timestamp': datetime.now().isoformat(),
                                'env_id': env_id,
                                'algorithm': algorithm,
                                'total_timesteps': total_timesteps,
                                'metrics': trainer.callback.metrics
                            }
                            st.session_state['rl_training_history'].append(history_entry)

                        progress_bar.progress(100)
                        status_text.text("Training completed!")
                        st.success("✅ Training completed!")
                    except Exception as e:
                        st.error(f"Error during training: {str(e)}")
                        import traceback
                        traceback.print_exc()

            with col_eval:
                if 'rl_trainer' in st.session_state:
                    if st.button("📊 Evaluate Agent", use_container_width=True):
                        trainer = st.session_state['rl_trainer']
                        with st.spinner("Evaluating agent..."):
                            results = trainer.evaluate(n_eval_episodes=5)
                            st.session_state['rl_eval_results'] = results
                            st.success("✅ Evaluation completed!")

            with col_save:
                if 'rl_trainer' in st.session_state:
                    if st.button("💾 Save Agent", use_container_width=True):
                        trainer = st.session_state['rl_trainer']
                        save_path = os.path.join(ROOT_DIR, "models", f"rl_agent_{env_id}_{algorithm}")
                        try:
                            trainer.save(save_path)
                            st.success(f"✅ Agent saved to: {save_path}")
                        except Exception as e:
                            st.error(f"Error saving agent: {str(e)}")
            with col_job:
                if st.button("🧪 Send to Job Manager", use_container_width=True):
                    jm: TrainingJobManager = st.session_state['job_manager']

                    job_config = {
                        'type': 'rl',
                        'env_id': env_id,
                        'algorithm': algorithm,
                        'total_timesteps': total_timesteps,
                        'policy': policy,
                        'use_optuna': use_optuna,
                        'optuna_trials': optuna_trials if use_optuna else 20,
                        'save_trajectories': save_trajectories,
                        'wrappers': wrappers,
                        'custom_env_path': custom_env_path,
                        'data_lake_base_path': os.path.join(ROOT_DIR, "data_lake"),
                        'save_dir': os.path.join(ROOT_DIR, "models", "rl"),
                        'mlflow_tracking_uri': mlflow.get_tracking_uri(),
                        'target_metric_name': 'MEAN_REWARD'
                    }

                    job_id = jm.submit_job(
                        config=job_config,
                        name=f"RL_{env_id}_{algorithm}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                    )

                    st.success(f"✅ RL Job submitted successfully! Job ID: {job_id}")
                    st.info("Go to 'Experiments' page to monitor progress!")

        with col_visuals:
            tab1, tab2 = st.tabs(["📊 Monitoring", "📜 History"])

            with tab1:
                st.markdown("<div class='ui-card'>", unsafe_allow_html=True)
                st.subheader("📈 Real-Time Results")

                if 'rl_trainer' in st.session_state and st.session_state['rl_trainer'].callback:
                    callback = st.session_state['rl_trainer'].callback
                    metrics = callback.metrics

                    m1, m2, m3 = st.columns(3)
                    with m1:
                        if metrics['episode_reward']:
                            val = metrics['mean_reward_100'][-1]
                        else:
                            val = 0
                        st.markdown(f"""
                        <div class='ui-metric' style='border-left-color:#27ae60;'>
                            <div class='metric-value'>{val:.2f}</div>
                            <div class='metric-label'>Mean Reward (100)</div>
                        </div>""", unsafe_allow_html=True)
                    with m2:
                        if metrics['timesteps']:
                            val = metrics['timesteps'][-1]
                        else:
                            val = 0
                        st.markdown(f"""
                        <div class='ui-metric' style='border-left-color:#f59e0b;'>
                            <div class='metric-value'>{val}</div>
                            <div class='metric-label'>Timesteps</div>
                        </div>""", unsafe_allow_html=True)
                    with m3:
                        if metrics['memory_usage']:
                            val = metrics['memory_usage'][-1]
                        else:
                            val = 0
                        st.markdown(f"""
                        <div class='ui-metric' style='border-left-color:#8b5cf6;'>
                            <div class='metric-value'>{val:.1f} MB</div>
                            <div class='metric-label'>Memory Used</div>
                        </div>""", unsafe_allow_html=True)

                    st.divider()

                    if metrics['episode_reward']:
                        df = pd.DataFrame({
                            "Timestep": metrics['timesteps'],
                            "Reward": metrics['episode_reward'],
                            "Moving Average (100)": metrics['mean_reward_100']
                        })

                        fig = px.line(
                            df,
                            x="Timestep",
                            y=["Reward", "Moving Average (100)"],
                            title="Learning Curve",
                            color_discrete_sequence=['#2f80ed', '#27ae60']
                        )

                        fig.update_layout(
                            paper_bgcolor='rgba(0,0,0,0)',
                            plot_bgcolor='rgba(0,0,0,0)',
                            font_color='#e6edf3',
                            title_font_size=14,
                            margin=dict(t=30, b=10, l=10, r=10)
                        )

                        st.plotly_chart(fig, use_container_width=True)

                    st.divider()

                    if 'rl_eval_results' in st.session_state:
                        st.subheader("📋 Evaluation Results")
                        results = st.session_state['rl_eval_results']

                        eval_m1, eval_m2, eval_m3, eval_m4 = st.columns(4)
                        with eval_m1:
                            st.metric("Mean", f"{results['mean_reward']:.2f}")
                        with eval_m2:
                            st.metric("Std Dev", f"{results['std_reward']:.2f}")
                        with eval_m3:
                            st.metric("Min", f"{results['min_reward']:.2f}")
                        with eval_m4:
                            st.metric("Max", f"{results['max_reward']:.2f}")

                        st.divider()

                        eval_tab1, eval_tab2 = st.tabs(["Bar Chart", "Reward Histogram"])

                        with eval_tab1:
                            eval_df = pd.DataFrame({
                                "Episode": list(range(1, len(results['rewards']) + 1)),
                                "Reward": results['rewards']
                            })

                            eval_fig = px.bar(
                                eval_df,
                                x="Episode",
                                y="Reward",
                                title="Reward per Evaluation Episode",
                                color_discrete_sequence=['#2f80ed']
                            )

                            eval_fig.update_layout(
                                paper_bgcolor='rgba(0,0,0,0)',
                                plot_bgcolor='rgba(0,0,0,0)',
                                font_color='#e6edf3',
                                title_font_size=14,
                                margin=dict(t=30, b=10, l=10, r=10)
                            )

                            st.plotly_chart(eval_fig, use_container_width=True)

                        with eval_tab2:
                            hist_fig = px.histogram(
                                results['rewards'],
                                nbins=10,
                                title="Reward Distribution",
                                color_discrete_sequence=['#8b5cf6']
                            )

                            hist_fig.update_layout(
                                paper_bgcolor='rgba(0,0,0,0)',
                                plot_bgcolor='rgba(0,0,0,0)',
                                font_color='#e6edf3',
                                title_font_size=14,
                                xaxis_title="Reward",
                                yaxis_title="Count",
                                margin=dict(t=30, b=10, l=10, r=10)
                            )

                            st.plotly_chart(hist_fig, use_container_width=True)
                else:
                    st.info("Train an agent to view real-time results!")
                st.markdown("</div>", unsafe_allow_html=True)

            with tab2:
                st.markdown("<div class='ui-card'>", unsafe_allow_html=True)
                st.subheader("📜 Training History")

                if st.session_state['rl_training_history']:
                    history_df = pd.DataFrame(st.session_state['rl_training_history'])
                    st.dataframe(history_df[['timestamp', 'env_id', 'algorithm', 'total_timesteps']])

                    if len(st.session_state['rl_training_history']) > 1:
                        st.divider()
                        st.subheader("📊 Compare Trainings")

                        selected_indices = st.multiselect(
                            "Select trainings to compare",
                            list(range(len(st.session_state['rl_training_history']))),
                            default=[0, 1] if len(st.session_state['rl_training_history']) > 1 else [0]
                        )

                        if selected_indices:
                            dfs = []
                            for i in selected_indices:
                                entry = st.session_state['rl_training_history'][i]
                                metrics = entry['metrics']
                                temp_df = pd.DataFrame({
                                    "Timestep": metrics['timesteps'],
                                    "Reward": metrics['episode_reward'],
                                    "Training": f"{entry['algorithm']} - {entry['env_id']} ({i+1})"
                                })
                                dfs.append(temp_df)

                            comp_df = pd.concat(dfs, ignore_index=True)
                            comp_fig = px.line(
                                comp_df,
                                x="Timestep",
                                y="Reward",
                                color="Training",
                                title="Training Comparison"
                            )
                            comp_fig.update_layout(
                                paper_bgcolor='rgba(0,0,0,0)',
                                plot_bgcolor='rgba(0,0,0,0)',
                                font_color='#e6edf3',
                                title_font_size=14
                            )
                            st.plotly_chart(comp_fig, use_container_width=True)
                else:
                    st.info("No training runs recorded yet!")
                st.markdown("</div>", unsafe_allow_html=True)

        with rl_tab2:
            st.markdown("<div class='ui-card'>", unsafe_allow_html=True)
            st.subheader("📦 Offline Reinforcement Learning")

            if not D3RLPY_AVAILABLE:
                st.error("""
                d3rlpy is not installed! Please install it with:
                ```
                pip install d3rlpy==2.3.0
                ```
                """)
            else:
                col_off_config, col_off_results = st.columns([1,1])

                with col_off_config:
                    st.markdown("<div class='ui-card'>", unsafe_allow_html=True)

                    available_datasets = []
                    data_lake = DataLake(base_path=os.path.join(ROOT_DIR, "data_lake"))
                    dataset_root = data_lake.base_path

                    if dataset_root.exists():
                        for dataset_dir in dataset_root.iterdir():
                            if dataset_dir.is_dir() and dataset_dir.name.startswith("rl_trajectories_"):
                                for file in dataset_dir.iterdir():
                                    if file.suffix == ".csv":
                                        available_datasets.append(f"{dataset_dir.name}/{file.name}")

                    if not available_datasets:
                        st.info("No trajectories found in Data Lake! Train an Online agent with 'Save trajectories' enabled.")
                    else:
                        selected_dataset = st.selectbox("📊 Trajectories Dataset", available_datasets, index=0)
                        off_algorithm = st.selectbox("🤖 Offline Algorithm", list(OfflineRLTrainer.ALGORITHM_DISPLAY_NAMES.keys()), format_func=lambda x: OfflineRLTrainer.ALGORITHM_DISPLAY_NAMES[x])
                        n_epochs = st.number_input("⏱️ Training Epochs", min_value=1, max_value=1000, value=100, step=10)
                        n_steps_per_epoch = st.number_input("Steps per Epoch", min_value=100, max_value=10000, value=1000, step=100)

                        if st.button("🚀 Train Offline Agent", type="primary"):
                            dataset_path = dataset_root / selected_dataset
                            df_trajectories = pd.read_csv(dataset_path)

                            with st.spinner("Training offline agent..."):
                                trainer = OfflineRLTrainer(algorithm=off_algorithm)
                                model = trainer.train(df_trajectories, n_epochs=n_epochs, n_steps_per_epoch=n_steps_per_epoch)

                                save_dir = os.path.join(ROOT_DIR, "models", "offline_rl")
                                os.makedirs(save_dir, exist_ok=True)
                                save_path = os.path.join(save_dir, f"offline_agent_{off_algorithm}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
                                trainer.save(save_path)

                                st.success(f"✅ Offline Agent trained and saved to {save_path}!")
                    st.markdown("</div>", unsafe_allow_html=True)

                with col_off_results:
                    st.markdown("<div class='ui-card'>", unsafe_allow_html=True)
                    st.info("Train an offline agent to view results!")
                    st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)

        with rl_tab3:
            st.markdown("<div class='ui-card'>", unsafe_allow_html=True)
            st.subheader("📊 Visualize Trajectories")

            data_lake = DataLake(base_path=os.path.join(ROOT_DIR, "data_lake"))
            dataset_root = data_lake.base_path
            available_datasets = []

            if dataset_root.exists():
                for dataset_dir in dataset_root.iterdir():
                    if dataset_dir.is_dir() and dataset_dir.name.startswith("rl_trajectories_"):
                        for file in dataset_dir.iterdir():
                            if file.suffix == ".csv":
                                available_datasets.append(f"{dataset_dir.name}/{file.name}")

            if not available_datasets:
                st.info("No trajectories found in Data Lake!")
            else:
                selected_dataset = st.selectbox("Select Dataset", available_datasets, index=0, key="traj_select")
                dataset_path = dataset_root / selected_dataset
                df_trajectories = pd.read_csv(dataset_path)

                st.divider()
                st.subheader("📈 Summary Statistics")
                t1, t2, t3, t4 = st.columns(4)
                with t1:
                    st.metric("Total Timesteps", len(df_trajectories))
                with t2:
                    st.metric("Total Reward", f"{df_trajectories['reward'].sum():.2f}")
                with t3:
                    st.metric("Mean Reward", f"{df_trajectories['reward'].mean():.2f}")
                with t4:
                    st.metric("Episodes", df_trajectories['done'].sum())

                st.divider()

                traj_tab1, traj_tab2, traj_tab3 = st.tabs(["📋 Data Table", "📊 Charts", "ℹ️ Dataset Info"])

                with traj_tab1:
                    st.dataframe(df_trajectories, use_container_width=True)

                with traj_tab2:
                    fig_reward = px.line(df_trajectories, x='timestep', y='reward', title='Reward per Timestep', color_discrete_sequence=['#2f80ed'])
                    fig_reward.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#e6edf3')
                    st.plotly_chart(fig_reward, use_container_width=True)

                    fig_done = px.histogram(df_trajectories, x='done', title='Done Distribution', color_discrete_sequence=['#8b5cf6'])
                    fig_done.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#e6edf3')
                    st.plotly_chart(fig_done, use_container_width=True)

                with traj_tab3:
                    st.markdown(f"**Dataset Path**: {dataset_path}")
                    st.markdown(f"**Size**: {dataset_path.stat().st_size / 1024:.2f} KB")
                    st.markdown(f"**Columns**: {list(df_trajectories.columns)}")
                    st.dataframe(df_trajectories.describe(), use_container_width=True)

            st.markdown("</div>", unsafe_allow_html=True)
