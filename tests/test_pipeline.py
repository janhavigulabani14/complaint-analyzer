"""Tests run on made-up complaints, so they need no download.

Scores on this data mean nothing. They only show that the code works.
"""
import random
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from complaints.data import clean_text, load, time_split
from complaints.embeddings import Embedder
from complaints.model import BlendModel, EmbeddingModel, TfidfModel
from run import main

TOPICS = {
    "Incorrect information on your report": "credit report bureau wrong account error dispute score",
    "Attempts to collect debt not owed": "collector debt calls owe letter validate agency paid",
    "Managing an account": "checking bank deposit fee overdraft branch locked funds",
}


def fake_encode(self, texts):
    """Stand-in for the real network: which topic's words does the text use?"""
    words = [set(v.split()) for v in TOPICS.values()]
    rows = np.array([[1 + sum(w in topic for w in t.lower().split()) for topic in words] for t in texts])
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


@pytest.fixture(autouse=True)
def no_real_network(monkeypatch, tmp_path_factory):
    monkeypatch.setattr(Embedder, "_encode", fake_encode)
    monkeypatch.chdir(tmp_path_factory.mktemp("work"))


@pytest.fixture
def raw_dir(tmp_path):
    rng = random.Random(0)
    rows = []
    for i in range(600):
        issue = rng.choice(list(TOPICS))
        words = rng.choices(TOPICS[issue].split(), k=10) + rng.choices("my the please help on they".split(), k=6)
        rows.append({
            "Date received": f"2026-{5 + i // 200:02d}-{1 + (i % 200) // 8:02d}",
            "Product": "Debt" if "debt" in issue else "Other", "Issue": issue, "Company": "Example Bank",
            "Consumer complaint narrative": " ".join(words), "Complaint ID": str(i),
        })
    rows.append({**rows[0], "Complaint ID": "copy", "Date received": "2026-07-25",
                 "Consumer complaint narrative": rows[0]["Consumer complaint narrative"].upper() + "!!"})
    rows.append({**rows[0], "Complaint ID": "empty", "Consumer complaint narrative": None})
    with zipfile.ZipFile(tmp_path / "sample.zip", "w") as archive:
        archive.writestr("sample.csv", pd.DataFrame(rows).to_csv(index=False))
    return tmp_path


def test_clean_text_removes_redactions():
    assert clean_text("On XX/XX/2026 XXXX  called me") == "On /2026 called me"


def test_load_drops_copies_and_empty_rows(raw_dir):
    ids = set(load(raw_dir)["id"])
    assert "0" in ids and "copy" not in ids and "empty" not in ids


def test_time_split_never_trains_on_the_future(raw_dir):
    first, second, third = time_split(load(raw_dir))
    assert first["date"].max() < second["date"].min()
    assert second["date"].max() < third["date"].min()


def test_missing_column_is_explained(tmp_path):
    with zipfile.ZipFile(tmp_path / "bad.zip", "w") as archive:
        archive.writestr("bad.csv", "Product,Issue\na,b\n")
    with pytest.raises(ValueError, match="missing columns"):
        load(tmp_path)


def test_train_beats_guessing(raw_dir, tmp_path):
    summary = main(["train", "--raw", str(raw_dir), "--out", str(tmp_path / "out")])
    assert summary["models"]["tfidf"]["test"]["accuracy"] > summary["always_guess_most_common_accuracy"]
    assert (tmp_path / "out" / "model.joblib").exists()


def test_compare_then_overlaps(raw_dir, tmp_path):
    out = str(tmp_path / "out")
    summary = main(["compare", "--raw", str(raw_dir), "--out", out])
    assert set(summary["models"]) == {"tfidf", "embeddings", "blend"}
    pd.DataFrame({"issue": ["a", "a", "b", "b"], "predicted": ["b", "a", "a", "a"]}).to_csv(
        tmp_path / "out" / "validation_predictions.csv", index=False)
    top = main(["overlaps", "--out", out]).iloc[0]
    assert (top["a_called_b"], top["b_called_a"], top["total"]) == (1, 2, 3)


def test_product_label_and_top3(raw_dir, tmp_path):
    out = str(tmp_path / "out")
    summary = main(["compare", "--label", "product", "--raw", str(raw_dir), "--out", out])
    assert summary["labels_learned"] == 2
    assert (tmp_path / "out" / "product" / "model.joblib").exists()
    assert summary["models"]["blend"]["test"]["top3_accuracy"] == 1.0
    assert list(joblib.load(tmp_path / "out" / "product" / "model.joblib").classes_) == ["Debt", "Other"]


def test_blend_averages_and_survives_saving(raw_dir, tmp_path):
    frame = load(raw_dir)
    first, second = TfidfModel().fit(frame), EmbeddingModel().fit(frame)
    blend = BlendModel(first, second)
    joblib.dump(blend, tmp_path / "blend.joblib")
    again = joblib.load(tmp_path / "blend.joblib")
    texts = list(frame["text"][:5])
    expected = (first.probabilities(texts) + second.probabilities(texts)) / 2
    assert np.allclose(again.probabilities(texts), expected)
    assert len(again.similar(texts[0])) == 3


def test_embeddings_are_reused(monkeypatch, tmp_path):
    embedder, texts = Embedder(tmp_path), [f"debt number {i}" for i in range(120)]
    saved = embedder(texts)
    monkeypatch.setattr(Embedder, "_encode", lambda *a: pytest.fail("should use the saved copy"))
    assert np.array_equal(embedder(texts), saved)


def test_model_abstains_when_target_is_out_of_reach(raw_dir):
    first, second, _ = time_split(load(raw_dir))
    model = TfidfModel().fit(first)
    wrong = second.assign(issue="Something never seen")
    assert model.choose_threshold(wrong) is False
    assert (model.predict(second["text"])[1] < model.threshold).all()


def test_similar_returns_matching_topic(raw_dir):
    model = TfidfModel().fit(load(raw_dir))
    found = model.similar("collector calls about a debt the agency says I owe")
    assert set(found["issue"]) == {"Attempts to collect debt not owed"}


def test_app(raw_dir, tmp_path, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    main(["compare", "--raw", str(raw_dir), "--out", str(tmp_path / "out")])
    main(["compare", "--label", "product", "--raw", str(raw_dir), "--out", str(tmp_path / "out")])
    monkeypatch.setenv("COMPLAINT_MODEL", str(tmp_path / "out" / "model.joblib"))
    app = testing.AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30).run()
    app.text_area[0].set_value("The debt collector calls about a debt I already paid to the agency")
    app.button[0].click().run()
    assert not app.exception
    assert app.subheader[0].value in ("Debt", "Not sure (send to a person)") and app.expander
    assert any("1. Attempts to collect debt" in m.value for m in app.markdown)


def test_public_demo(raw_dir, tmp_path, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    folder = tmp_path / "demo"
    main(["demo", "--raw", str(raw_dir), "--demo-dir", str(folder)])
    for model in joblib.load(folder / "models.joblib").values():
        assert model.library is None and model.matrix is None
    assert "scikit-learn==" in (folder / "requirements.txt").read_text()

    monkeypatch.setenv("COMPLAINT_DEMO", str(folder))
    script = Path(__file__).parents[1] / "demo" / "streamlit_app.py"
    app = testing.AppTest.from_file(str(script), default_timeout=30).run()
    assert not app.exception and not app.subheader
    app.button[0].click().run()
    assert not app.exception
    assert app.subheader[0].value in ("Debt", "Not sure (send to a person)")


def test_too_little_detail_goes_to_a_person(raw_dir):
    model = TfidfModel().fit(load(raw_dir))
    model.min_terms = 5
    _, confidence = model.predict(["debt", "collector debt calls owe letter validate agency paid"])
    assert confidence[0] == 0 and confidence[1] > 0
