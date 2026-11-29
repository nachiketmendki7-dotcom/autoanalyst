"""AutoAnalyst web app.   Start it with:  streamlit run app.py

Pick a benchmark dataset (or upload a CSV), choose the column to predict,
press Run, and see the profile, each attempt's code and errors, the score,
the cost and the findings report.
"""
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from autoanalyst.agent import AutoAnalyst
from autoanalyst.config import PROJECT_ROOT, load_config
from autoanalyst.data_utils import split_and_save
from autoanalyst.metrics import score
from autoanalyst.profiler import guess_task
from autoanalyst.sandbox import DockerSandbox

st.set_page_config(page_title="AutoAnalyst", layout="wide")
st.title("AutoAnalyst")
st.caption("An LLM agent that profiles a table, writes and debugs code in a locked-down "
           "Docker sandbox, trains a model and reports insights.")

config = load_config()
model_profile = st.sidebar.selectbox("LLM (from config.yaml)", list(config["models"]),
                                     index=list(config["models"]).index(config["active_model"]))
sb = config["sandbox"]
st.sidebar.markdown(f"**Sandbox:** no network · {sb['cpus']} CPU · {sb['memory']} memory · "
                    f"{sb['timeout_seconds']} s limit · up to {config['agent']['max_attempts']} attempts")

# ---- Choose the data -----------------------------------------------------
source = st.radio("Data", ["Benchmark dataset", "Upload a CSV"], horizontal=True)
target = None
if source == "Benchmark dataset":
    manifest = pd.read_csv(PROJECT_ROOT / "data" / "MANIFEST.csv")
    name = st.selectbox("Dataset", manifest["dataset"])
    info = manifest[manifest["dataset"] == name].iloc[0]
    target, task = info["target"], info["task"]
    data_dir = PROJECT_ROOT / "data" / name
    st.write(f"Predict **{target}** ({task}): {info['train_rows']} training rows, "
             f"{info['test_rows']} hidden test rows.")
    st.dataframe(pd.read_csv(data_dir / "train.csv").head(), use_container_width=True)
else:
    uploaded = st.file_uploader("CSV file", type="csv")
    if uploaded:
        df = pd.read_csv(uploaded)
        st.dataframe(df.head(), use_container_width=True)
        target = st.selectbox("Column to predict", df.columns, index=len(df.columns) - 1)
        task = st.radio("Problem type", ["classification", "regression"], horizontal=True,
                        index=0 if guess_task(df[target]) == "classification" else 1)
        st.caption("20% of rows are held back so the result can be scored on unseen data.")

# ---- Run -----------------------------------------------------------------
if st.button("Run AutoAnalyst", type="primary", disabled=target is None):
    config = load_config(model_override=model_profile)
    try:
        DockerSandbox(config["sandbox"]).check_ready()
        if source == "Benchmark dataset":
            y_hidden = pd.read_csv(PROJECT_ROOT / "eval" / "labels" / f"{name}.csv")[target]
        else:
            data_dir = PROJECT_ROOT / "runs" / "_uploads" / f"{datetime.now():%Y%m%d-%H%M%S}"
            y_hidden = split_and_save(df, target, task, data_dir)
        with st.spinner("Working: profiling, writing code, running it in the sandbox... (1-3 min)"):
            s = AutoAnalyst(config).run(data_dir, target, task, run_name="app")
    except Exception as e:
        st.error(f"{type(e).__name__}: {e}")
        st.stop()

    with st.expander("Step 1 · Data profile"):
        st.text(s["profile"])
    for a in s["attempts"]:
        label = "worked" if a["ok"] else "failed: " + " ".join(a["problems"])
        with st.expander(f"Attempt {a['attempt']} · {label}"):
            st.code(a["code"], language="python")
            if a["error_tail"]:
                st.code(a["error_tail"], language="text")

    if not s["success"]:
        st.error(s["error"] or "No valid result within the allowed attempts.")
        st.stop()

    preds = pd.read_csv(s["predictions_path"])["prediction"]
    cost = s["llm"]["cost_usd"]
    c = st.columns(5)
    c[0].metric(f"Test {s['metric']}", f"{score(s['task'], y_hidden, preds):.3f}")
    c[1].metric("Attempts", s["attempts_used"])
    c[2].metric("LLM calls", s["llm"]["llm_calls"])
    c[3].metric("Cost (list price)", "n/a" if cost is None else f"${cost:.4f}")
    c[4].metric("Time", f"{s['seconds']:.0f} s")
    st.markdown(s["report"])
    st.download_button("Download predictions.csv", Path(s["predictions_path"]).read_bytes(),
                       file_name="predictions.csv")
