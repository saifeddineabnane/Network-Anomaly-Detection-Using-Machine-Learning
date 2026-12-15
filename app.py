import os
import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st

# Terminal page configuration
st.set_page_config(
    page_title="NIDS // TERMINAL CONSOLE",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")


@st.cache_resource
def load_artifacts():
    prep_path = os.path.join(MODELS_DIR, "preprocessor.joblib")
    lr_path = os.path.join(MODELS_DIR, "logistic_regression.joblib")
    rf_path = os.path.join(MODELS_DIR, "random_forest.joblib")
    metrics_path = os.path.join(MODELS_DIR, "metrics.json")

    if not (os.path.exists(prep_path) and os.path.exists(lr_path) and os.path.exists(rf_path)):
        return None, None, None, None

    preprocessor = joblib.load(prep_path)
    lr_model = joblib.load(lr_path)
    rf_model = joblib.load(rf_path)

    metrics = None
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            metrics = json.load(f)

    return preprocessor, lr_model, rf_model, metrics


# Monospace Cyber-Terminal CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700;800&family=Share+Tech+Mono&display=swap');

    /* Global Monospace Text (excluding icon elements) */
    html, body, p, h1, h2, h3, h4, h5, h6, label, code, pre, table, th, td {
        font-family: 'JetBrains Mono', 'Share Tech Mono', Consolas, 'Courier New', monospace !important;
    }

    /* Protect Streamlit icon fonts and ligatures from being broken */
    [data-testid*="stIcon"], [data-testid*="Icon"], [class*="material-symbols"], [class*="material-icons"], .material-symbols-rounded {
        font-family: 'Material Symbols Rounded', 'StreamlitSymbols', sans-serif !important;
    }

    .stApp {
        background-color: #05080f;
        color: #c9d1d9;
    }

    /* Terminal Window Header */
    .terminal-header {
        border-bottom: 2px solid #00ff66;
        padding-bottom: 12px;
        margin-bottom: 20px;
    }
    .terminal-title {
        font-size: 1.6rem;
        font-weight: 800;
        color: #00ff66;
        letter-spacing: 1px;
        text-transform: uppercase;
        font-family: 'JetBrains Mono', Consolas, monospace !important;
    }
    .terminal-subtitle {
        color: #64748b;
        font-size: 0.85rem;
        letter-spacing: 0.5px;
        font-family: 'JetBrains Mono', Consolas, monospace !important;
    }

    /* Terminal Console Cards */
    .term-box {
        background: #090d16;
        border: 1px solid #1e293b;
        border-left: 3px solid #00ff66;
        padding: 14px 18px;
        margin-bottom: 15px;
        font-size: 0.85rem;
    }
    .term-box-alert {
        background: #130a0d;
        border: 1px solid #7f1d1d;
        border-left: 3px solid #ef4444;
        padding: 14px 18px;
        margin-bottom: 15px;
        color: #fca5a5;
    }

    /* Status Badges */
    .status-normal {
        display: inline-block;
        padding: 4px 12px;
        background: #022c22;
        color: #34d399;
        border: 1px solid #059669;
        font-weight: 700;
        font-size: 0.8rem;
        letter-spacing: 1px;
    }
    .status-anomaly {
        display: inline-block;
        padding: 4px 12px;
        background: #450a0a;
        color: #f87171;
        border: 1px solid #dc2626;
        font-weight: 700;
        font-size: 0.8rem;
        letter-spacing: 1px;
    }

    /* Sidebar terminal frame */
    section[data-testid="stSidebar"] {
        background-color: #080c14;
        border-right: 1px solid #1e293b;
    }

    /* Buttons */
    .stButton>button {
        font-family: 'JetBrains Mono', Consolas, monospace !important;
        background-color: #0f172a;
        color: #38bdf8;
        border: 1px solid #334155;
        border-radius: 2px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        transition: all 0.2s ease;
    }
    .stButton>button:hover {
        background-color: #0284c7;
        color: #ffffff;
        border-color: #38bdf8;
    }

    /* File Uploader Dropzone Styling */
    [data-testid="stFileUploaderDropzone"] {
        background-color: #090d16 !important;
        border: 1px dashed #334155 !important;
        border-radius: 2px !important;
        padding: 16px 20px !important;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #00ff66 !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background-color: #0f172a !important;
        color: #00ff66 !important;
        border: 1px solid #00ff66 !important;
        border-radius: 2px !important;
        font-family: 'JetBrains Mono', Consolas, monospace !important;
        font-weight: 700 !important;
    }
    [data-testid="stFileUploaderDropzone"] button:hover {
        background-color: #00ff66 !important;
        color: #05080f !important;
    }

    /* Inputs */
    input, select, textarea {
        font-family: 'JetBrains Mono', Consolas, monospace !important;
        background-color: #090d16 !important;
        border: 1px solid #334155 !important;
        border-radius: 2px !important;
        color: #e2e8f0 !important;
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        font-family: 'JetBrains Mono', Consolas, monospace !important;
        font-size: 0.85rem !important;
        font-weight: 700 !important;
        letter-spacing: 1px !important;
        text-transform: uppercase !important;
    }
</style>
""", unsafe_allow_html=True)

preprocessor, lr_model, rf_model, metrics = load_artifacts()

# Sidebar: Terminal Command Deck
with st.sidebar:
    st.markdown("```text\n[SYSTEM CONTROL DECK]\nNODE: ids-core-01\nSTATUS: ONLINE\n```")
    st.markdown("---")

    model_choice = st.selectbox(
        "ACTIVE ENGINE",
        ["Random Forest", "Logistic Regression", "Dual Comparison"],
        help="Select inference engine architecture."
    )

    threshold = st.slider(
        "ANOMALY THRESHOLD",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Decision boundary cutoff."
    )

    st.markdown("---")
    st.markdown("```text\n[DATASET SPECIFICATION]\n```")
    if metrics:
        st.caption(f"TRAIN RECORDS : {metrics.get('n_train', 0):,}")
        st.caption(f"TEST RECORDS  : {metrics.get('n_test', 0):,}")
        st.caption(f"TOTAL DIMS    : {metrics.get('n_features', 0)}")
        st.caption("BENCHMARK     : NSL-KDD")
    else:
        st.caption("STATUS: LOADING BINARIES...")

    st.markdown("---")
    st.caption("SEC_CONSOLE v2.1 // AUTHORIZED SESSION")

# Main Terminal Header
st.markdown("""
<div class="terminal-header">
    <div class="terminal-title">NETWORK INTRUSION DETECTION SYSTEM // CONSOLE</div>
    <div class="terminal-subtitle">root@ids-node-01:~$ exec nids_inspect --mode=realtime --stream=active</div>
</div>
""", unsafe_allow_html=True)

if preprocessor is None or rf_model is None:
    st.error("[ERROR]: Artifact binaries not located. Run training pipeline first.")
    st.stop()

# Terminal Tabs
tab_batch, tab_single, tab_eval = st.tabs([
    "[01] BATCH_PCAP_CSV",
    "[02] PACKET_SIMULATOR",
    "[03] BENCHMARK_METRICS"
])

# ==========================================
# TAB 1: BATCH INSPECTION
# ==========================================
with tab_batch:
    st.markdown("```text\n[TASK]: INGEST AND PARSE BATCH CONNECTION LOGS (.CSV)\n```")

    sample_csv_path = os.path.join(MODELS_DIR, "sample_test.csv")
    col_act1, col_act2 = st.columns(2)
    with col_act1:
        if os.path.exists(sample_csv_path):
            with open(sample_csv_path, "rb") as f:
                st.download_button(
                    label="[GET_TEST_LOGS] DOWNLOAD SAMPLE TRAFFIC (100 PACKETS)",
                    data=f,
                    file_name="sample_network_traffic.csv",
                    mime="text/csv",
                    use_container_width=True
                )
    with col_act2:
        direct_load = st.button("[DIRECT_SCAN] ANALYZE BUILT-IN SAMPLE LOGS (1-CLICK)", use_container_width=True)

    uploaded_file = st.file_uploader("SOURCE FILE (.CSV)", type=["csv"])

    input_df = None
    if direct_load:
        if os.path.exists(sample_csv_path):
            input_df = pd.read_csv(sample_csv_path)
            st.session_state["batch_data"] = input_df
    elif uploaded_file is not None:
        try:
            input_df = pd.read_csv(uploaded_file)
            st.session_state["batch_data"] = input_df
        except Exception as e:
            st.error(f"[PARSE_ERROR]: {e}")
    elif "batch_data" in st.session_state:
        input_df = st.session_state["batch_data"]

    if input_df is not None:
        try:
            st.code(f"[SYSTEM]: INGESTED {len(input_df):,} RECORDS // RUNNING INFERENCE PIPELINE...", language="text")

            eval_df = input_df.copy()
            if "label" in eval_df.columns:
                eval_df = eval_df.drop(columns=["label"])
            if "difficulty_level" in eval_df.columns:
                eval_df = eval_df.drop(columns=["difficulty_level"])

            X_proc = preprocessor.transform(eval_df)

            active_model = rf_model if "Random Forest" in model_choice else lr_model
            probabilities = active_model.predict_proba(X_proc)[:, 1]
            predictions = (probabilities >= threshold).astype(int)

            results_df = input_df.copy()
            results_df["PROBABILITY_%"] = np.round(probabilities * 100, 2)
            results_df["STATUS"] = np.where(predictions == 1, "[ANOMALY]", "[NORMAL]")

            n_total = len(results_df)
            n_anomalies = int(np.sum(predictions == 1))
            n_normal = n_total - n_anomalies
            anomaly_rate = (n_anomalies / n_total) * 100

            st.markdown("---")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("FLOWS_INSPECTED", f"{n_total:,}")
            col2.metric("CLEAN_PACKETS", f"{n_normal:,}")
            col3.metric("THREATS_FLAGGED", f"{n_anomalies:,}")
            col4.metric("ANOMALY_RATE", f"{anomaly_rate:.1f}%")

            if anomaly_rate > 30:
                st.markdown(f'<div class="term-box-alert">[CRITICAL ALERT]: Threat rate at {anomaly_rate:.1f}%. Coordinated intrusion signatures flagged.</div>', unsafe_allow_html=True)
            elif anomaly_rate > 10:
                st.markdown(f'<div class="term-box">[WARNING]: Elevated threat rate at {anomaly_rate:.1f}%.</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="term-box">[SYSTEM NORMAL]: Threat rate at {anomaly_rate:.1f}%. Traffic within normal tolerances.</div>', unsafe_allow_html=True)

            filter_choice = st.radio(
                "CONSOLE DISPLAY FILTER:",
                ["ALL RECORDS", "ANOMALIES ONLY", "NORMAL ONLY"],
                horizontal=True
            )

            display_df = results_df
            if filter_choice == "ANOMALIES ONLY":
                display_df = results_df[results_df["STATUS"] == "[ANOMALY]"]
            elif filter_choice == "NORMAL ONLY":
                display_df = results_df[results_df["STATUS"] == "[NORMAL]"]

            cols_order = ["STATUS", "PROBABILITY_%"] + [c for c in display_df.columns if c not in ["STATUS", "PROBABILITY_%"]]
            st.dataframe(display_df[cols_order], use_container_width=True, height=350)

            col_exp1, col_exp2 = st.columns([1, 1])
            with col_exp1:
                csv_data = results_df[cols_order].to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="[EXPORT_CSV] DOWNLOAD ANALYSIS LOGS",
                    data=csv_data,
                    file_name="nids_terminal_report.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            with col_exp2:
                if st.button("[CLEAR_BUFFER] RESET CURRENT DATA", use_container_width=True):
                    del st.session_state["batch_data"]
                    st.rerun()

        except Exception as e:
            st.error(f"[INFERENCE_ERROR]: {e}")


# ==========================================
# TAB 2: PACKET SIMULATOR
# ==========================================
with tab_single:
    st.markdown("```text\n[TASK]: MANUAL CONNECTION PARAMETER SIMULATION & DISSECTION\n```")

    col_p1, col_p2, col_p3 = st.columns(3)
    preset = None
    if col_p1.button("[LOAD_PROFILE] HTTP_GET_SESSION"):
        preset = "normal"
    if col_p2.button("[LOAD_PROFILE] SYN_FLOOD_ATTACK"):
        preset = "dos"
    if col_p3.button("[LOAD_PROFILE] ICMP_PROBE_SWEEP"):
        preset = "probe"

    if preset == "normal":
        def_proto, def_serv, def_flag = "tcp", "http", "SF"
        def_dur, def_src, def_dst = 0, 230, 4500
        def_count, def_serror = 5, 0.0
    elif preset == "dos":
        def_proto, def_serv, def_flag = "tcp", "private", "S0"
        def_dur, def_src, def_dst = 0, 0, 0
        def_count, def_serror = 280, 1.0
    elif preset == "probe":
        def_proto, def_serv, def_flag = "icmp", "eco_i", "SF"
        def_dur, def_src, def_dst = 0, 8, 0
        def_count, def_serror = 120, 0.0
    else:
        def_proto, def_serv, def_flag = "tcp", "http", "SF"
        def_dur, def_src, def_dst = 0, 181, 5450
        def_count, def_serror = 8, 0.0

    with st.form("terminal_simulator_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            proto = st.selectbox("PROTOCOL", ["tcp", "udp", "icmp"], index=["tcp", "udp", "icmp"].index(def_proto))
            service = st.selectbox("SERVICE", ["http", "smtp", "ftp", "ftp_data", "dns", "telnet", "private", "eco_i", "other"], index=0 if def_serv not in ["http", "smtp", "ftp", "ftp_data", "dns", "telnet", "private", "eco_i", "other"] else ["http", "smtp", "ftp", "ftp_data", "dns", "telnet", "private", "eco_i", "other"].index(def_serv))
            flag = st.selectbox("CONN_FLAG", ["SF", "S0", "REJ", "RSTO", "RSTR", "SH"], index=0 if def_flag not in ["SF", "S0", "REJ", "RSTO", "RSTR", "SH"] else ["SF", "S0", "REJ", "RSTO", "RSTR", "SH"].index(def_flag))
            duration = st.number_input("DURATION (SEC)", min_value=0, max_value=60000, value=def_dur)

        with c2:
            src_bytes = st.number_input("SRC_BYTES", min_value=0, max_value=10000000, value=def_src)
            dst_bytes = st.number_input("DST_BYTES", min_value=0, max_value=10000000, value=def_dst)
            logged_in = st.selectbox("AUTH_LOGGED_IN", [1, 0], index=0 if preset == "normal" else 1)
            count = st.number_input("SRV_COUNT_2SEC", min_value=0, max_value=1000, value=def_count)

        with c3:
            serror_rate = st.slider("SYN_ERROR_RATE", 0.0, 1.0, float(def_serror), step=0.05)
            same_srv_rate = st.slider("SAME_SRV_RATE", 0.0, 1.0, 1.0 if preset == "normal" else 0.05, step=0.05)
            dst_host_count = st.number_input("DST_HOST_COUNT", min_value=0, max_value=255, value=255 if preset in ["dos", "probe"] else 30)
            dst_host_srv_count = st.number_input("DST_HOST_SRV_COUNT", min_value=0, max_value=255, value=10 if preset in ["dos", "probe"] else 255)

        run_eval = st.form_submit_button("[EXECUTE] SCAN_PACKET", use_container_width=True)

    if run_eval:
        from preprocess import FEATURE_COLUMNS
        row_dict = {col: 0 for col in FEATURE_COLUMNS}
        row_dict.update({
            "protocol_type": proto,
            "service": service,
            "flag": flag,
            "duration": duration,
            "src_bytes": src_bytes,
            "dst_bytes": dst_bytes,
            "logged_in": logged_in,
            "count": count,
            "serror_rate": serror_rate,
            "same_srv_rate": same_srv_rate,
            "dst_host_count": dst_host_count,
            "dst_host_srv_count": dst_host_srv_count,
            "diff_srv_rate": 0.0 if preset == "normal" else 0.8,
            "dst_host_same_srv_rate": 1.0 if preset == "normal" else 0.05,
            "dst_host_diff_srv_rate": 0.0 if preset == "normal" else 0.7,
            "dst_host_serror_rate": serror_rate,
            "srv_serror_rate": serror_rate
        })

        sample_df = pd.DataFrame([row_dict])
        X_sample = preprocessor.transform(sample_df)

        rf_prob = rf_model.predict_proba(X_sample)[0, 1]
        lr_prob = lr_model.predict_proba(X_sample)[0, 1]

        chosen_prob = rf_prob if "Random Forest" in model_choice else lr_prob
        is_anomaly = chosen_prob >= threshold

        st.markdown("---")
        st.markdown("```text\n[ANALYSIS REPORT]\n```")

        rc1, rc2 = st.columns([1, 1])
        with rc1:
            if is_anomaly:
                st.markdown('<div class="status-anomaly">[STATUS: INTRUSION_DETECTED]</div>', unsafe_allow_html=True)
                st.write(f"MALICIOUS CONFIDENCE : **{chosen_prob * 100:.2f}%**")
                st.progress(chosen_prob)
                st.markdown("```text\n[SIGNATURE]: ABERRANT BYTE RATIOS / PERSISTENT SYN ERROR FLAGS\n[ACTION]   : PACKET REJECTION RECOMMENDED\n```")
            else:
                st.markdown('<div class="status-normal">[STATUS: BENIGN_TRAFFIC]</div>', unsafe_allow_html=True)
                st.write(f"NORMALITY CONFIDENCE : **{(1.0 - chosen_prob) * 100:.2f}%**")
                st.progress(chosen_prob)
                st.markdown("```text\n[SIGNATURE]: CONFORMING TCP/IP THREE-WAY HANDSHAKE STATE\n[ACTION]   : ALLOW TRAFFIC PASS-THROUGH\n```")

        with rc2:
            st.markdown("```text\n[DUAL ENGINE CORRELATION]\n```")
            comp_df = pd.DataFrame({
                "ENGINE": ["RANDOM FOREST", "LOGISTIC REGRESSION"],
                "ANOMALY_PROB": [f"{rf_prob * 100:.2f}%", f"{lr_prob * 100:.2f}%"],
                "VERDICT": ["[ANOMALY]" if rf_prob >= threshold else "[NORMAL]",
                            "[ANOMALY]" if lr_prob >= threshold else "[NORMAL]"]
            })
            st.table(comp_df)


# ==========================================
# TAB 3: BENCHMARKS
# ==========================================
with tab_eval:
    st.markdown("```text\n[TASK]: QUANTITATIVE BENCHMARK MATRIX (UNSEEN TEST PARTITION: KDDTest+)\n```")

    if metrics:
        lr_m = metrics.get("logistic_regression", {})
        rf_m = metrics.get("random_forest", {})

        bm_col1, bm_col2 = st.columns(2)
        with bm_col1:
            st.markdown("```text\n┌─ [ENGINE: RANDOM FOREST]\n│\n")
            st.markdown(f"│ ACCURACY    : {rf_m.get('accuracy', 0)*100:.2f}%\n"
                        f"│ PRECISION   : {rf_m.get('precision', 0)*100:.2f}%\n"
                        f"│ RECALL      : {rf_m.get('recall', 0)*100:.2f}%\n"
                        f"│ F1-SCORE    : {rf_m.get('f1', 0)*100:.2f}%\n"
                        f"│ ROC-AUC     : {rf_m.get('roc_auc', 0):.4f}\n"
                        f"└──────────────────────────────────────\n```")

        with bm_col2:
            st.markdown("```text\n┌─ [ENGINE: LOGISTIC REGRESSION]\n│\n")
            st.markdown(f"│ ACCURACY    : {lr_m.get('accuracy', 0)*100:.2f}%\n"
                        f"│ PRECISION   : {lr_m.get('precision', 0)*100:.2f}%\n"
                        f"│ RECALL      : {lr_m.get('recall', 0)*100:.2f}%\n"
                        f"│ F1-SCORE    : {lr_m.get('f1', 0)*100:.2f}%\n"
                        f"│ ROC-AUC     : {lr_m.get('roc_auc', 0):.4f}\n"
                        f"└──────────────────────────────────────\n```")

    st.markdown("---")
    st.markdown("```text\n[DIAGNOSTIC VISUALIZATIONS]\n```")

    img_col1, img_col2 = st.columns(2)
    cm_path = os.path.join(OUTPUTS_DIR, "confusion_matrices.png")
    roc_path = os.path.join(OUTPUTS_DIR, "roc_curves.png")
    fi_path = os.path.join(OUTPUTS_DIR, "feature_importance.png")

    if os.path.exists(cm_path):
        img_col1.image(cm_path, caption="[PLOT]: CONFUSION MATRICES", use_container_width=True)
    if os.path.exists(roc_path):
        img_col2.image(roc_path, caption="[PLOT]: RECEIVER OPERATING CHARACTERISTIC (ROC)", use_container_width=True)
    if os.path.exists(fi_path):
        st.image(fi_path, caption="[PLOT]: GINI FEATURE IMPORTANCE (RANDOM FOREST)", use_container_width=True)
