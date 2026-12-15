"""What-If simulator section."""
from src.ui.common import (
    get_cached_registered_models,
    pd,
    st,
)


def render():
    st.markdown('''<div class='hero-header'>
        <div class='hero-title'>🔮 What-If Simulator</div>
        <div class='hero-subtitle'>Interactive dashboard to simulate live predictions and explain decisions with SHAP.</div>
    </div>''', unsafe_allow_html=True)

    models = get_cached_registered_models()
    if not models:
        st.warning("No models registered in MLflow. Please train and register a model first.")
    else:
        model_names = [m.name for m in models]
        selected_model = st.selectbox("Select Model", model_names)

        from src.tracking.mlflow import get_model_signature, load_registered_model

        signature = get_model_signature(selected_model)
        if not signature:
            st.error("No model signature found. The What-If Simulator requires models logged with input schemas.")
        else:
            model = load_registered_model(selected_model)
            if model is None:
                st.error(
                    f"Could not load '{selected_model}' from the registry, "
                    "so it cannot be simulated here."
                )

            st.markdown("### 🎛️ Dynamic Inputs")
            st.markdown("Tweak the values below to simulate a prediction in real-time.")

            inputs = {}
            cols = st.columns(3)
            col_idx = 0

            # External engines say which values a text column was trained on, so nothing is guessed.
            engine_columns = {column["name"]: column for column in (getattr(model, "manifest", None) or {}).get("features", [])}

            for input_col in signature.inputs:
                name = input_col.name
                type_name = input_col.type.name.lower() if hasattr(input_col.type, 'name') else str(input_col.type).lower()
                with cols[col_idx % 3]:
                    choices = engine_columns.get(name, {}).get("values")
                    if choices:
                        inputs[name] = st.selectbox(name, choices)
                    elif "bool" in type_name:
                        inputs[name] = st.checkbox(name)
                    elif engine_columns.get(name, {}).get("kind") == "datetime":
                        inputs[name] = str(st.date_input(name))
                    elif "float" in type_name or "double" in type_name:
                        inputs[name] = st.number_input(name, value=0.0)
                    elif "int" in type_name or "long" in type_name:
                        inputs[name] = st.number_input(name, value=0, step=1)
                    else:
                        inputs[name] = st.text_input(name, value="")
                col_idx += 1

            if st.button("🔮 Simulate Prediction", type="primary") and model is not None:
                input_df = pd.DataFrame([inputs])
                try:
                    pred = model.predict(input_df)
                    prob = None
                    if hasattr(model, "predict_proba"):
                        prob = model.predict_proba(input_df)

                    st.markdown("---")
                    st.markdown("### 🎯 Simulation Result")

                    r1, r2 = st.columns([1, 2])
                    with r1:
                        st.metric("Predicted Value", str(pred[0]))
                        if prob is not None:
                            st.write("**Probabilities:**", prob[0])

                    with r2:
                        import shap
                        import matplotlib.pyplot as plt
                        from src.utils.explainers import build_waterfall
                        st.markdown("#### 💡 SHAP Local Explanation")
                        if engine_columns:
                            st.info("SHAP explanations cover models of the Studio engine only.")
                        else:
                            try:
                                explainer = shap.TreeExplainer(model)
                                raw_values = explainer.shap_values(input_df)
                                # Regression returns (rows, features); classification adds an output
                                # axis, so the class has to be picked before plotting.
                                explanation = build_waterfall(
                                    raw_values,
                                    explainer.expected_value,
                                    input_df.iloc[0],
                                    input_df.columns,
                                    focus_class=1 if prob is not None else None,
                                )
                                shap.waterfall_plot(explanation, show=False)
                                st.pyplot(plt.gcf())
                                plt.close("all")
                            except Exception as e:
                                plt.close("all")
                                st.info(
                                    "No local SHAP explanation for this model "
                                    f"({type(e).__name__}: {e}). Waterfall plots need a tree-based "
                                    "estimator; other models are explained on the Experiments page."
                                )
                except Exception as e:
                    st.error(f"Prediction failed: {e}")
