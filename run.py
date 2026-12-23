"""Command line: python run.py download | train | compare | overlaps | demo

download   get the complaint files
train      train and score the fast TF-IDF model
compare    train TF-IDF, embeddings and a blend, and keep the best
           add --label product to predict the product (which team) instead
overlaps   list the issues the saved model mixes up most
demo       build the small models used by the public demo
"""
from __future__ import annotations

import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import f1_score

from complaints.data import download, load, time_split
from complaints.model import BlendModel, EmbeddingModel, TfidfModel


def score(model, frame) -> dict:
    truth = frame["issue"].to_numpy()
    labels, confidence = model.predict(frame["text"])
    answered = confidence >= model.threshold
    right = labels == truth
    return {
        "accuracy": float(right.mean()),
        "top3_accuracy": float((model.top(frame["text"]) == truth[:, None]).any(axis=1).mean()),
        "macro_f1": float(f1_score(truth, labels, average="macro", zero_division=0)),
        "share_answered": float(answered.mean()),
        "accuracy_when_answering": float(right[answered].mean()) if answered.any() else None,
    }


def save(model, results: dict, val_set, out_dir: Path) -> None:
    """Save the model, its scores and its most confident validation mistakes.

    Mistakes come from validation, not test: we use them to make changes, and
    the test set has to stay untouched to remain a fair exam.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / "model.joblib")
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    labels, confidence = model.predict(val_set["text"])
    checked = val_set.assign(predicted=labels, confidence=confidence)
    checked.to_csv(out_dir / "validation_predictions.csv", index=False)
    wrong = checked[checked["issue"] != checked["predicted"]]
    wrong.sort_values("confidence", ascending=False).head(200).to_csv(
        out_dir / "mistakes.csv", index=False
    )


def run_models(args, build) -> dict:
    frame = load(args.raw, args.max_rows)
    if args.label == "product":
        # Same pipeline, broader question: which team should get this?
        frame = frame.dropna(subset=["product"])
        frame["issue"] = frame["product"]
    train_set, val_set, test_set = time_split(frame)
    print(f"train {len(train_set):,} | validation {len(val_set):,} | test {len(test_set):,}")
    models, results = {}, {}
    for name, make in build:
        started = time.time()
        models[name] = model = make(models, train_set)
        if not model.choose_threshold(val_set, args.target):
            print(f"{name}: never reached {args.target:.0%} on validation, so it will not answer")
        results[name] = {"validation": score(model, val_set), "test": score(model, test_set)}
        print(f"{name}: done in {time.time() - started:.0f}s")

    # Choose on validation. The test columns are only for reporting.
    best = max(results, key=lambda n: (results[n]["validation"]["share_answered"],
                                       results[n]["validation"]["accuracy"]))
    most_common = train_set["issue"].mode()[0]
    summary = {
        "test_period": f"{test_set['date'].min():%Y-%m-%d} to {test_set['date'].max():%Y-%m-%d}",
        "rows": {"train": len(train_set), "validation": len(val_set), "test": len(test_set)},
        "label": args.label,
        "labels_learned": len(models[best].classes_),
        "target_accuracy_when_answering": args.target,
        "always_guess_most_common_accuracy": float((test_set["issue"] == most_common).mean()),
        "best_on_validation": best,
        "models": results,
    }
    save(models[best], summary, val_set, args.out)

    for part in ("validation", "test"):
        table = pd.DataFrame({name: r[part] for name, r in results.items()}).T.astype(float)
        print(f"\n{part.upper()}\n{table.to_string(float_format=lambda v: f'{v:.3f}')}")
    print(f"\nAlways guessing the most common {args.label}: "
          f"{summary['always_guess_most_common_accuracy']:.3f} on test")
    print(f"Saved the best model on validation: {best}")
    return summary


def overlaps(out_dir: Path, top: int = 15) -> pd.DataFrame:
    path = out_dir / "validation_predictions.csv"
    if not path.exists():
        raise SystemExit("Run `python run.py train` or `python run.py compare` first.")
    frame = pd.read_csv(path, usecols=["issue", "predicted"])
    sizes = frame["issue"].value_counts()
    wrong = frame[frame["issue"] != frame["predicted"]]
    # Count A->B and B->A together. Overlapping issues are mixed up both ways.
    counts: dict[tuple[str, str], list[int]] = {}
    for truth, guess in zip(wrong["issue"], wrong["predicted"]):
        pair = tuple(sorted((truth, guess)))
        counts.setdefault(pair, [0, 0])[0 if truth == pair[0] else 1] += 1
    rows = [
        {"issue_a": a, "issue_b": b, "a_called_b": ab, "b_called_a": ba, "total": ab + ba,
         "share_of_mistakes": (ab + ba) / len(wrong),
         "size_a": int(sizes.get(a, 0)), "size_b": int(sizes.get(b, 0))}
        for (a, b), (ab, ba) in counts.items()
    ]
    table = pd.DataFrame(rows).sort_values("total", ascending=False)
    table.to_csv(out_dir / "overlaps.csv", index=False)
    print(f"{len(wrong):,} mistakes in {len(frame):,} validation complaints. Most mixed-up pairs:\n")
    for row in table.head(top).itertuples():
        print(f"{row.total:>4} ({row.share_of_mistakes:.0%})  {row.issue_a}  [{row.size_a}]\n"
              f"            {row.issue_b}  [{row.size_b}]\n"
              f"            first called second: {row.a_called_b}, second called first: {row.b_called_a}")
    return table


def build_demo(args, demo_dir: Path) -> dict:
    """Small TF-IDF models with no complaint text inside, for a free web host."""
    frame = load(args.raw, args.max_rows)
    models, results = {}, {}
    for label in ("product", "issue"):
        data = frame.dropna(subset=[label]).assign(issue=lambda f: f[label])
        train_set, val_set, test_set = time_split(data)
        # min_df=10 keeps rare words, such as names, out of the published file.
        model = TfidfModel(args.min_count, max_features=20_000, min_df=10).fit(train_set).shrink()
        model.min_terms = 5
        model.choose_threshold(val_set, args.target)
        models[label], results[label] = model, score(model, test_set)
        results["test_rows"] = len(test_set)
    demo_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, demo_dir / "models.joblib", compress=3)
    (demo_dir / "results.json").write_text(json.dumps(results, indent=2))
    # The web host needs the same library versions that made the models.
    packages = ["joblib", "numpy", "pandas", "scikit-learn", "scipy", "streamlit"]
    (demo_dir / "requirements.txt").write_text(
        "".join(f"{name}=={version(name)}\n" for name in packages))
    size = (demo_dir / "models.joblib").stat().st_size / 1e6
    print(json.dumps(results, indent=2))
    print(f"Saved {demo_dir}/models.joblib ({size:.1f} MB)")
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["download", "train", "compare", "overlaps", "demo"])
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    parser.add_argument("--demo-dir", type=Path, default=Path("demo"))
    parser.add_argument("--max-rows", type=int, default=60_000)
    parser.add_argument("--target", type=float, default=0.90)
    parser.add_argument("--min-count", type=int, default=20)
    parser.add_argument("--label", choices=["issue", "product"], default="issue")
    args = parser.parse_args(argv)
    if args.label == "product":
        args.out = args.out / "product"

    tfidf = ("tfidf", lambda done, data: TfidfModel(args.min_count).fit(data))
    if args.command == "download":
        return download(args.raw)
    if args.command == "overlaps":
        return overlaps(args.out)
    if args.command == "demo":
        return build_demo(args, args.demo_dir)
    if args.command == "train":
        return run_models(args, [tfidf])
    return run_models(args, [
        tfidf,
        ("embeddings", lambda done, data: EmbeddingModel(args.min_count).fit(data)),
        ("blend", lambda done, data: BlendModel(done["tfidf"], done["embeddings"])),
    ])


if __name__ == "__main__":
    main()
