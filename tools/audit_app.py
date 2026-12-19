"""Human audit of Qwen attribute labels: you label ~50 test images yourself, blind.

Why: VLM labels are "silver" labels. To know how accurate they are, compare them with
human ("gold") labels on a sample. Qwen's answers are NOT shown, to avoid anchoring
(people tend to agree with an answer they have already seen).

Run: streamlit run tools/audit_app.py
Labels are saved to data/audit_labels.csv after every image, so you can stop and resume.
"""

import math
import random
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

N_IMAGES = 50
SEED = 42
OUT = Path("data/audit_labels.csv")
KEYS = ["colour", "fabric", "work", "occasion"]


@st.cache_data
def load_setup() -> tuple[pd.DataFrame, dict, dict, Path]:
    """Pick the audit images once: class-balanced, fixed seed (same 50 every time)."""
    data_cfg = yaml.safe_load(open("configs/data.yaml"))
    attr_cfg = yaml.safe_load(open("configs/attributes.yaml"))
    products = pd.read_csv(data_cfg["products"]["out_csv"]).set_index("id")
    labelled = pd.read_csv("data/attributes.csv")[["id", "class"]]  # test ids Qwen labelled

    rng = random.Random(SEED)
    classes = sorted(labelled["class"].unique())
    per_class, extra = divmod(N_IMAGES, len(classes))
    ids = []
    for i, label in enumerate(classes):
        pool = labelled.loc[labelled["class"] == label, "id"].tolist()
        ids += rng.sample(pool, per_class + (1 if i < extra else 0))
    sample = products.loc[ids, ["path", "class"]].reset_index()
    root = Path(data_cfg["dataset_root"]).expanduser()
    return sample, attr_cfg["choices"], data_cfg["class_names"], root


def done_ids() -> set[str]:
    return set(pd.read_csv(OUT)["id"]) if OUT.exists() else set()


st.set_page_config(page_title="Attribute audit", layout="centered")
sample, choices, class_names, root = load_setup()
todo = sample[~sample["id"].isin(done_ids())]

st.title("Attribute audit")
st.progress((len(sample) - len(todo)) / len(sample), text=f"{len(sample) - len(todo)} / {len(sample)} labelled")

if todo.empty:
    st.success("All done. Tell Claude to compare your labels with Qwen's.")
    st.stop()

row = todo.iloc[0]
st.subheader(f"{class_names[row['class']]}  ·  {row['id']}")
st.caption("Label the garment itself, not the background or other clothes. Use 'unknown' if you can't tell.")
st.image(str(root / row["path"]), width=360)

with st.form(key=row["id"], clear_on_submit=True):
    answers = {k: st.selectbox(k, choices[k], index=None, placeholder=f"choose {k}") for k in KEYS}
    if st.form_submit_button("Save & next", type="primary"):
        if None in answers.values():
            st.error("Pick a value for every field (use 'unknown' if unsure).")
        else:
            pd.DataFrame([{"id": row["id"], "class": row["class"], **answers}]).to_csv(
                OUT, mode="a", header=not OUT.exists(), index=False)
            st.rerun()
