"""Registry and deploy section."""
from src.ui.common import (
    get_model_details,
    get_registered_models,
    load_registered_model,
    np,
    os,
    st,
    time,
)


def render():
    _render_models()
    _render_onnx_file()


def _render_onnx_file():
    """Predict with an .onnx file, whether or not this app wrote it."""
    import pandas as pd

    from src.core.onnx_inference import OnnxTableModel

    st.divider()
    with st.expander("🧊 Predict with an ONNX file"):
        st.caption("For models that read table rows. The file runs on this machine; nothing is registered.")
        model_file = st.file_uploader("ONNX model", type=["onnx"], key="onnx_model_file")
        rows_file = st.file_uploader("Rows (CSV or Excel)", type=["csv", "xlsx", "xls"], key="onnx_rows_file")
        if not model_file:
            return
        try:
            model = OnnxTableModel(model_file.getvalue())
        except ValueError as error:
            st.error(str(error))
            return
        st.caption("Inputs: " + "; ".join(f"`{i.name}` {i.type} {i.shape}" for i in model.inputs))
        if model.features:
            st.caption("Columns it was trained on: " + ", ".join(model.features))
        if not rows_file:
            return
        try:
            is_csv = rows_file.name.lower().endswith(".csv")
            frame = pd.read_csv(rows_file) if is_csv else pd.read_excel(rows_file)
            frame.columns = [str(name) for name in frame.columns]
            columns = None
            if model.matrix:
                columns = st.multiselect(
                    "Columns, in the order the model expects", list(frame.columns),
                    default=model.default_columns(frame), key=f"onnx_columns_{model_file.name}_{rows_file.name}")
            if st.button("🏃 Predict", type="primary", key="onnx_predict"):
                answers = model.predict(frame, columns)
                table = pd.concat([frame, answers.add_prefix("onnx_")], axis=1)
                st.dataframe(table, use_container_width=True)
                st.download_button("Download Predictions", table.to_csv(index=False).encode("utf-8"),
                                   "onnx_predictions.csv", "text/csv", key="onnx_download")
        except Exception as error:
            st.error(f"ONNX prediction failed: {error}")


def _offer_studio_onnx(model_name, version):
    """Convert a model of the Studio engine and show its download button."""
    from mlflow.sklearn import load_model as ml_load_skl
    from src.engines.classical import export_model_to_onnx
    from src.tracking.mlflow import get_model_signature

    signature = get_model_signature(model_name, version)
    input_cols = None
    if signature is not None and signature.inputs is not None:
        # input_names() covers every stored schema; pandas_schema is only
        # filled in when mlflow persisted pandas metadata, and a JSON schema
        # has none - the feature count is the same information either way.
        input_cols = list(signature.inputs.input_names() or [])
        if not input_cols and getattr(signature.inputs, "pandas_schema", None) is not None:
            input_cols = list(signature.inputs.pandas_schema.columns)

    if not input_cols:
        st.error("This registered model's signature does not name its inputs, so the "
                 "feature count cannot be inferred. Export ONNX from the "
                 "Experiments page while its dataset is loaded.")
    else:
        skl_model = ml_load_skl(f"models:/{model_name}/{version}")
        export_dir = os.path.join(os.getcwd(), "tmp", "exports")
        os.makedirs(export_dir, exist_ok=True)
        onnx_filename = os.path.join(export_dir, f"exported_{model_name}_v{version}.onnx")
        export_model_to_onnx(skl_model, np.zeros((1, len(input_cols))), onnx_filename)
        with open(onnx_filename, "rb") as onnx_fh:
            st.download_button("📥 Click to Download ONNX", onnx_fh, file_name=os.path.basename(onnx_filename))
        st.success(f"Converted {len(input_cols)} inputs to ONNX.")


def _render_models():
    st.markdown("""
    <div class='hero-header'>
      <div class='hero-title'>📦 Model Registry & Deployment</div>
      <div class='hero-subtitle'>Versioning, artifact management, and model serving.</div>
    </div>""", unsafe_allow_html=True)

    st.subheader("🚀 Model Deployment Center")

    models = get_registered_models()
    if not models:
        st.warning("No models found in Registry. Please register a model from Experiments first.")
    else:
        col_dep1, col_dep2 = st.columns([1, 2])

        with col_dep1:
            st.markdown("<div class='ui-card'>", unsafe_allow_html=True)
            st.markdown("##### 🔍 1. Select Artifact")
            model_names = [m.name for m in models]
            selected_model_name = st.selectbox("Registered Model", model_names, key="deploy_model_sel")

            from mlflow.tracking import MlflowClient
            client = MlflowClient()
            versions = client.search_model_versions(f"name='{selected_model_name}'")
            version_nums = [v.version for v in versions]
            selected_version = st.selectbox("Version", version_nums, key="deploy_ver_sel")

            model_details = get_model_details(selected_model_name, selected_version)
            st.markdown(f"""
            <div style='background:#0d1117; padding:12px; border-radius:8px; border:1px solid #30363d; margin-top:10px;'>
              <div style='font-size:0.75rem; color:#8b949e; text-transform:uppercase;'>Current Stage</div>
              <div style='font-weight:700; color:#2f80ed;'>{model_details.get('current_stage', 'None')}</div>
              <div style='font-size:0.7rem; color:#8b949e; margin-top:4px;'>Updated: {model_details.get('last_updated_timestamp', 'Unknown')}</div>
            </div>""", unsafe_allow_html=True)

            st.markdown("<div style='margin-top: 16px; font-weight: 600;'>💻 How to Consume</div>", unsafe_allow_html=True)
            code_snippet = f'''import mlflow
# Load model as a PyFuncModel.
loaded_model = mlflow.pyfunc.load_model("models:/{selected_model_name}/{selected_version}")
'''
            st.code(code_snippet, language="python")

            st.markdown("</div>", unsafe_allow_html=True)

        with col_dep2:
            st.markdown("<div class='ui-card'>", unsafe_allow_html=True)
            st.markdown("##### ⚙️ 2. Deployment Configuration")
            st.caption("Starts the same self-contained FastAPI bundle the export below produces, served locally, and reports what the service really answers.")

            running_endpoint = st.session_state.get('active_endpoint')
            serve_col, stop_col = st.columns(2)
            with serve_col:
                if st.button("🚀 Deploy / Update Service", type="primary", use_container_width=True):
                    with st.spinner(f"Building the bundle and starting uvicorn for {selected_model_name} v{selected_version}..."):
                        try:
                            from src.core.api_exporter import start_local_service
                            st.session_state['active_endpoint'] = start_local_service(selected_model_name, selected_version)
                            st.rerun()
                        except Exception as e:
                            st.error(f"Deployment failed: {e}")
            with stop_col:
                if running_endpoint and st.button("⏹ Stop service", use_container_width=True):
                    from src.core.api_exporter import stop_local_service
                    stop_local_service(running_endpoint)
                    del st.session_state['active_endpoint']
                    running_endpoint = None
                    st.info("Service stopped and its working directory removed.")

            if running_endpoint:
                health_payload = running_endpoint.get('health') or {}
                st.success(f"Serving `{running_endpoint['model']}` v{running_endpoint['version']} at "
                           f"`{running_endpoint['url']}/predict` — /health answered "
                           f"`{health_payload.get('status', 'unknown')}` (model loaded: {health_payload.get('model_loaded')}).")

            st.divider()
            st.markdown("##### 📥 Export Format")

            # Layout the buttons in columns
            exp_col1, exp_col2 = st.columns(2)

            with exp_col1:
                if st.button("🧊 Download as ONNX", use_container_width=True):
                    with st.spinner("Converting to ONNX..."):
                        try:
                            run_tags = (model_details or {}).get("tags") or {}
                            if run_tags.get("external_engine") == "true":
                                if run_tags.get("engine") != "flaml":
                                    raise ValueError("among the external engines, only FLAML models can be exported. "
                                                     "Use the API bundle instead")
                                from src.ui.external import offer_flaml_onnx
                                offer_flaml_onnx(f"models:/{selected_model_name}/{selected_version}",
                                                  f"{selected_model_name}_v{selected_version}")
                            else:
                                _offer_studio_onnx(selected_model_name, selected_version)
                        except Exception as e:
                            st.error(f"ONNX conversion failed: {e}")

            with exp_col2:
                if st.button("🐳 Generate API Bundle (Docker + FastAPI)", use_container_width=True):
                    with st.spinner("Bundling model API..."):
                        try:
                            from src.core.api_exporter import export_model_api
                            zip_path = export_model_api(selected_model_name, selected_version)
                            st.session_state['api_bundle_path'] = zip_path
                        except Exception as e:
                            st.error(f"API Export failed: {e}")

            if 'api_bundle_path' in st.session_state:
                st.markdown("<br/>", unsafe_allow_html=True)
                with open(st.session_state['api_bundle_path'], "rb") as f:
                    st.download_button(
                        label="⬇️ Download API Bundle (.zip)",
                        data=f,
                        file_name=f"{selected_model_name}_v{selected_version}_api.zip",
                        mime="application/zip",
                        use_container_width=True,
                        type="primary"
                    )

            st.markdown("</div>", unsafe_allow_html=True)

        st.divider()

        # 3. Integrated Testing Interface
        st.subheader("🎮 Inference Playground")

        if 'active_endpoint' in st.session_state:
            st.markdown("<div class='ui-card'>", unsafe_allow_html=True)
            endpoint_health = (st.session_state['active_endpoint'].get('health') or {}).get('status', 'unreachable')
            st.markdown(f"**Local service**: `{st.session_state['active_endpoint']['url']}/predict` "
                        f"<span class='badge badge-done'>{endpoint_health}</span>", unsafe_allow_html=True)
            # The playground below scores in this process; the URL above is for external
            # callers. Saying "Connected Endpoint" implied the playground went through it.
            st.caption("The checks below run in this process. Use the URL above to call the service from outside.")

            # Use model tags to determine task type
            is_cv = False
            is_external_model = False
            task_type = 'unknown'
            try:
                from mlflow.tracking import MlflowClient
                client = MlflowClient()

                # Get the registered model version's run ID to fetch tags
                version_info = client.get_model_version(selected_model_name, selected_version)
                run_info = client.get_run(version_info.run_id)
                tags = run_info.data.tags
                is_cv = tags.get("is_cv", "false") == "true"
                task_type = tags.get("task_type", "unknown")
                is_external_model = tags.get("external_engine") == "true"
            except Exception:
                pass

            if is_cv:
                st.info(f"Target is a Computer Vision Model (Task: {task_type}).")
                input_type = "Image"
            else:
                input_type = st.radio("Input Format", ["JSON/Text (Real-Time)", "CSV or Excel File (Batch)"], horizontal=True)

            if input_type == "JSON/Text (Real-Time)":
                input_data = st.text_area("Input Payload / Text", value='{"feature1": 0.5, "feature2": 1.2}', height=100)
                if st.button("🔌 Send API Request", type="primary"):
                    try:
                        import json
                        import pandas as pd
                        data = json.loads(input_data)
                    except json.JSONDecodeError:
                        # Assume it's text for NLP depending on the payload
                        data = {'text_input': input_data}

                    try:
                        with st.spinner("Invoking model..."):
                            loaded_model = load_registered_model(selected_model_name, selected_version)
                            df_in = pd.DataFrame([data])
                            started_at = time.perf_counter()
                            pred = loaded_model.predict(df_in)
                            elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)
                            st.json({"prediction": pred.tolist(), "latency_ms": elapsed_ms, "model_version": selected_version})
                    except Exception as e:
                        st.error(f"Inference Error: {e}")

            elif input_type == "CSV or Excel File (Batch)":
                up_file = st.file_uploader("Upload Batch File", type=["csv", "xlsx", "xls"], key="deploy_test_csv")
                if up_file:
                    try:
                        import pandas as pd
                        is_csv = up_file.name.lower().endswith(".csv")
                        df_test = pd.read_csv(up_file) if is_csv else pd.read_excel(up_file)
                        st.write("Preview of Input Data:")
                        st.dataframe(df_test.head(3))
                        if st.button("🏃 Run Batch Inference", type="primary"):
                            with st.spinner("Processing batch..."):
                                loaded_model = load_registered_model(selected_model_name, selected_version)
                                preds = np.asarray(loaded_model.predict(df_test))
                                if preds.ndim == 2 and preds.shape[1] > 1:
                                    names = getattr(loaded_model, "targets", None) or range(preds.shape[1])
                                    for position, name in enumerate(names):
                                        df_test[f'prediction_{name}'] = preds[:, position]
                                else:
                                    df_test['prediction'] = preds.ravel()
                                st.success("Batch Processing Complete!")
                                st.dataframe(df_test, use_container_width=True)

                                # Option to download
                                csv = df_test.to_csv(index=False).encode('utf-8')
                                st.download_button("Download Predictions", csv, f"predictions_{selected_model_name}_v{selected_version}.csv", "text/csv")
                    except Exception as e:
                         st.error(f"Batch inference failed: {e}")

            elif input_type == "Image":
                test_img = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"], key="deploy_cv_image")
                if test_img:
                    st.image(test_img, caption="Input Data", width=300)
                    if is_external_model:
                        show_map = st.checkbox(
                            "Show the regions that matter", key="deploy_cv_map",
                            help="Covers the image patch by patch and measures how much the predicted class loses. "
                                 "It scores 65 images, so it takes longer. Single-label models only.",
                        )
                        if st.button("🔍 Analyze Image", type="primary", key="deploy_cv_external"):
                            with st.spinner("Invoking Vision Model..."):
                                try:
                                    import base64
                                    import pandas as pd
                                    external_model = load_registered_model(selected_model_name, selected_version)
                                    row = pd.DataFrame({"image": [base64.b64encode(test_img.getvalue()).decode()]})
                                    answer = external_model.predict(row)[0]
                                    if hasattr(external_model, "predict_proba"):
                                        probabilities = external_model.predict_proba(row)[0]
                                        st.success(f"**Prediction:** {answer}")
                                        st.json({str(name): float(p) for name, p in zip(external_model.classes_, probabilities)})
                                        if show_map:
                                            from src.engines.external.saliency import occlusion_map
                                            overlay, winner, drops = occlusion_map(external_model, test_img.getvalue())
                                            if drops.max() > 0:
                                                st.image(overlay, caption=f"Red: regions that support '{winner}'", width=300)
                                            else:
                                                st.info("No single region changes this prediction.")
                                    else:
                                        st.json({name: int(value) for name, value in zip(external_model.targets, answer)})
                                except Exception as e:
                                    st.error(f"Vision Inference Error: {e}")
                    elif st.button("🔍 Analyze Image", type="primary"):
                        with st.spinner("Invoking Vision Model..."):
                            try:
                                import torch
                                import torchvision.transforms as T
                                from PIL import Image
                                loaded_model = load_registered_model(selected_model_name, selected_version)

                                img = Image.open(test_img).convert('RGB')
                                # Every vision model here was trained on ImageNet-normalised
                                # tensors, so skipping the normalise step fed this page pixels
                                # the model never saw and made every score it shows meaningless.
                                transform = T.Compose([
                                    T.Resize((224, 224)),
                                    T.ToTensor(),
                                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                                ])
                                img_t = transform(img).unsqueeze(0)

                                loaded_model.eval()
                                # A model logged from a GPU run comes back with CUDA weights, so
                                # the input has to follow the model: feeding it CPU tensors broke
                                # every vision task on this page whenever training used CUDA.
                                model_device = next(loaded_model.parameters()).device
                                img_t = img_t.to(model_device)
                                with torch.no_grad():
                                    if task_type in ['object_detection', 'pose_estimation']:
                                        outputs = loaded_model([img_t[0]])
                                    else:
                                        outputs = loaded_model(img_t)

                                if task_type in ['image_classification', 'image_anomaly_detection']:
                                    probs = torch.nn.functional.softmax(outputs, dim=1)[0]
                                    top_prob, top_class = torch.max(probs, dim=0)
                                    st.success(f"**Prediction Class Index:** {top_class.item()} (Confidence: {top_prob.item():.2%})")
                                    st.json({"probs": probs.tolist()})
                                elif task_type == 'image_multi_label':
                                    probs = torch.sigmoid(outputs)[0]
                                    st.success("Multi-label probabilities generated.")
                                    st.json({"probs": probs.tolist()})
                                elif task_type == 'image_segmentation':
                                    mask = outputs['out'].argmax(dim=1).squeeze().cpu().numpy() \
                                        if isinstance(outputs, dict) \
                                        else outputs.argmax(dim=1).squeeze().cpu().numpy()
                                    st.success("Segmentation Mask Generated!")
                                    mask_img = Image.fromarray((mask * (255 // (mask.max() if mask.max() > 0 else 1))).astype('uint8'))
                                    st.image(mask_img, caption="Predicted Mask")
                                elif task_type in ['object_detection', 'pose_estimation']:
                                    pred_obj = outputs[0] if isinstance(outputs, list) else outputs
                                    from src.engines.vision import draw_detections
                                    # The model was fed a 224x224 resize, so its coordinates
                                    # have to come back to this image's pixels before drawing.
                                    scale_x, scale_y = img.size[0] / 224.0, img.size[1] / 224.0
                                    boxes = pred_obj["boxes"].cpu().numpy()
                                    boxes[:, [0, 2]] *= scale_x
                                    boxes[:, [1, 3]] *= scale_y
                                    drawable = {"boxes": boxes,
                                                "scores": pred_obj["scores"].cpu().numpy(),
                                                "labels": pred_obj["labels"].cpu().numpy()}
                                    if "keypoints" in pred_obj:
                                        keypoints = pred_obj["keypoints"].cpu().numpy()
                                        keypoints[..., 0] *= scale_x
                                        keypoints[..., 1] *= scale_y
                                        drawable["keypoints"] = keypoints
                                    overlay, kept = draw_detections(img, drawable)
                                    st.image(overlay,
                                             caption=f"{kept} detection(s) above 0.50 confidence")
                                    if not kept:
                                        st.info("No box cleared the 0.50 threshold. An "
                                                "under-trained model often needs more epochs.")
                                else:
                                    st.success("Prediction Generated!")
                                    st.write(outputs.cpu().numpy())
                            except Exception as e:
                                st.error(f"Vision Inference Error: {e}")

            st.markdown("</div>", unsafe_allow_html=True)
