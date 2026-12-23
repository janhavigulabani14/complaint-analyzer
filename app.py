"""Demo: streamlit run app.py"""
import os
from pathlib import Path

import joblib
import streamlit as st

from complaints.data import clean_text
from complaints.model import NOT_SURE

MODEL = Path(os.environ.get("COMPLAINT_MODEL", "artifacts/model.joblib"))

st.set_page_config(page_title="Complaint analyzer")
st.title("Complaint analyzer")
st.write("Routes a financial complaint, suggests the issue, and says so when it isn't sure.")

if not MODEL.exists():
    st.warning("No trained model yet. Run `python run.py train` first.")
    st.stop()


@st.cache_resource
def load_model(path: str):
    return joblib.load(path)


model = load_model(str(MODEL))
TEAM_MODEL = MODEL.parent / "product" / "model.joblib"
team_model = load_model(str(TEAM_MODEL)) if TEAM_MODEL.exists() else None
text = st.text_area("Complaint", height=160, placeholder="Describe what happened")

if st.button("Analyze", type="primary"):
    text = clean_text(text)
    if len(text) < 30:
        st.info("Please write at least a sentence.")
        st.stop()
    # Route by product when that model exists. Otherwise fall back to the issue.
    router = team_model or model
    labels, confidence = router.predict([text])
    sure = confidence[0] >= router.threshold
    st.subheader(labels[0] if sure else NOT_SURE)
    st.caption(f"Confidence {confidence[0]:.0%}" + ("" if sure else f". Best guess: {labels[0]}"))
    heading = "Most likely issues" if sure else "Possible issues (low confidence)"
    st.markdown(f"**{heading}**\n" + "".join(f"\n1. {name}" for name in model.top([text])[0]))

    st.markdown("**Similar past complaints**")
    for row in model.similar(text).itertuples():
        with st.expander(f"{row.issue} | {row.company} | {row.date:%b %d, %Y}"):
            st.text(row.text[:1500])
            st.caption(f"Complaint {row.id}, similarity {row.similarity:.2f}")
