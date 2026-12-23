"""Download, load, clean and split the CFPB complaint narratives archive.

The live CFPB database stopped publishing narratives in September 2026. The
text is still public in the CFPB's narratives archive, which is used here.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import pandas as pd

BASE_URL = "https://files.consumerfinance.gov/f/documents/"
ARCHIVE_PAGE = (
    "https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/"
    "cfpb-consumer-complaint-database-narratives-archive/"
)
DEFAULT_FILES = [
    "CCDB_Export_18_May_2026.zip",
    "CCDB_Export_19_June_2026.zip",
    "CCDB_Export_20_July_2026.zip",
    "CCDB_Export_21_August_2026.zip",
]

# Our name -> header spellings we accept, compared in lowercase letters only.
COLUMNS = {
    "id": ["complaintid"],
    "date": ["datereceived"],
    "product": ["product"],
    "issue": ["issue"],
    "company": ["company"],
    "text": ["consumercomplaintnarrative", "complaintnarrative", "narrative"],
}


def download(raw_dir: Path, files: list[str] = DEFAULT_FILES) -> None:
    import requests

    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in files:
        target = raw_dir / name
        if target.exists():
            print(f"already have {name}")
            continue
        print(f"downloading {name} ...")
        part = target.with_suffix(".part")
        try:
            with requests.get(BASE_URL + name, stream=True, timeout=60) as response:
                response.raise_for_status()
                with open(part, "wb") as out:
                    for chunk in response.iter_content(1 << 20):
                        out.write(chunk)
        except requests.RequestException as error:
            raise SystemExit(
                f"Could not download {name}: {error}\n"
                f"Download it in your browser from {ARCHIVE_PAGE}\n"
                f"and put the zip in {raw_dir}/, then run this again."
            )
        part.rename(target)


def _match_columns(header) -> dict[str, str]:
    """Map the file's header names to ours, or explain what is missing."""
    simple = {re.sub(r"[^a-z]", "", str(c).lower()): c for c in header}
    found = {}
    for ours, options in COLUMNS.items():
        for option in options:
            if option in simple:
                found[simple[option]] = ours
                break
    missing = set(COLUMNS) - set(found.values())
    if missing:
        raise ValueError(f"missing columns {sorted(missing)}; file has {list(header)}")
    return found


def _read_zip(path: Path) -> pd.DataFrame:
    frames = []
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if not n.startswith("__MACOSX")]
        for name in names:
            if name.lower().endswith(".csv"):
                options = dict(dtype=str, encoding_errors="replace")
                with archive.open(name) as handle:
                    columns = _match_columns(pd.read_csv(handle, nrows=0, **options).columns)
                with archive.open(name) as handle:
                    chunks = pd.read_csv(
                        handle, usecols=list(columns), chunksize=100_000, **options
                    )
                    for chunk in chunks:
                        chunk = chunk.rename(columns=columns)
                        frames.append(chunk.dropna(subset=["text"]))
            elif name.lower().endswith(".xlsx"):
                with archive.open(name) as handle:
                    sheet = pd.read_excel(handle, dtype=str)
                columns = _match_columns(sheet.columns)
                sheet = sheet[list(columns)].rename(columns=columns)
                frames.append(sheet.dropna(subset=["text"]))
        if not frames:
            raise ValueError(f"no CSV or XLSX rows found in {path.name}; it contains {names}")
    return pd.concat(frames, ignore_index=True)


def clean_text(text: str) -> str:
    """Remove the CFPB's XXXX redaction marks and tidy whitespace."""
    text = re.sub(r"\bX{2,}(?:/X{2,})*\b", " ", str(text))
    return re.sub(r"\s+", " ", text).strip()


def duplicate_key(text: str) -> str:
    """Same key for letters that differ only in case, digits or punctuation."""
    return re.sub(r"[^a-z]+", " ", text.lower()).strip()


def load(raw_dir: Path, max_rows: int | None = 60_000, seed: int = 0) -> pd.DataFrame:
    """Load every archive zip, clean it, and drop copy-paste complaints.

    Many complaints are the same template letter sent again and again. Left in,
    copies land in both train and test and make the scores look better than
    they are, so only the earliest copy is kept.
    """
    paths = sorted(raw_dir.glob("*.zip"))
    if not paths:
        raise SystemExit(f"No zip files in {raw_dir}/. Run: python run.py download")
    frame = pd.concat([_read_zip(p) for p in paths], ignore_index=True)
    total = len(frame)

    frame["date"] = pd.to_datetime(frame["date"], errors="coerce", format="mixed")
    frame["text"] = frame["text"].map(clean_text)
    frame = frame.dropna(subset=["date", "issue"])
    frame = frame[frame["text"].str.len() >= 30].drop_duplicates("id")
    usable = len(frame)

    frame = frame.sort_values(["date", "id"])
    frame["key"] = frame["text"].map(duplicate_key)
    frame = frame.drop_duplicates("key").drop(columns="key")
    print(f"{total:,} narratives, {usable:,} usable, {len(frame):,} after removing copies")

    if max_rows and len(frame) > max_rows:
        frame = frame.sample(max_rows, random_state=seed)
        print(f"using a random sample of {max_rows:,}")
    return frame.sort_values(["date", "id"]).reset_index(drop=True)


def time_split(frame: pd.DataFrame, val: float = 0.15, test: float = 0.15):
    """Train on the oldest complaints, test on the newest, with no shared days."""
    dates = frame["date"].dt.normalize()
    val_start = dates.iloc[int(len(frame) * (1 - val - test))]
    test_start = dates.iloc[int(len(frame) * (1 - test))]
    parts = (
        frame[dates < val_start],
        frame[(dates >= val_start) & (dates < test_start)],
        frame[dates >= test_start],
    )
    if any(part.empty for part in parts):
        raise ValueError("not enough different dates to split; add another archive file")
    return parts
