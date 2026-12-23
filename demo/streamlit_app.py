"""Public demo. Uses the small TF-IDF models made by: python run.py demo"""
import json
import os
import sys
from pathlib import Path

import joblib
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from complaints.data import clean_text  # noqa: E402
from complaints.model import NOT_SURE  # noqa: E402

FOLDER = Path(os.environ.get("COMPLAINT_DEMO", HERE))
REPO = "https://github.com/janhavigulabani14/complaint-analyzer"
EXAMPLES = {
    "Clear example": "A collection agency keeps calling me about a medical bill I already paid. "
                     "I asked them for proof in writing and they never sent anything.",
    "Vague example": "I am very unhappy with how this company treated me.",
}

st.set_page_config(page_title="Complaint router")


@st.cache_resource
def load():
    models = joblib.load(FOLDER / "models.joblib")
    return models["product"], models["issue"], json.loads((FOLDER / "results.json").read_text())


team_model, issue_model, results = load()
scores = results["product"]

st.title("Complaint router")
st.write(
    f"Sends a consumer finance complaint to the right team, or to a person when it isn't sure. "
    f"On {results['test_rows']:,} complaints it had never seen, this version routed "
    f"{scores['share_answered']:.0%} on its own and was right "
    f"{scores['accuracy_when_answering']:.0%} of the time."
)


st.markdown(f"Trained on public CFPB complaints. [See the code and full results]({REPO})")


def use_example(example: str) -> None:
    st.session_state["text"] = example


for column, (label, example) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
    column.button(label, on_click=use_example, args=(example,), use_container_width=True)

text = st.text_area("Complaint", key="text", height=140, placeholder="Describe what happened")
st.caption("Please don't enter names, account numbers or other personal details.")

if st.button("Route it", type="primary") or text in EXAMPLES.values():
    cleaned = clean_text(text)
    if len(cleaned) < 30:
        st.info("Please write at least a sentence.")
        st.stop()
    team, confidence = team_model.predict([cleaned])
    sure = confidence[0] >= team_model.threshold
    st.subheader(team[0] if sure else NOT_SURE)
    if confidence[0] == 0:
        st.write("There isn't enough detail here to choose a team.")
        st.stop()
    st.caption(f"Confidence {confidence[0]:.0%}. It answers at {team_model.threshold:.0%} or higher.")
    if sure:
        st.markdown("**Most likely issues**\n" + "".join(
            f"\n1. {name}" for name in issue_model.top([cleaned])[0]))
    else:
        st.write(f"Its best guess is {team[0]}, but not strongly enough to act on.")

