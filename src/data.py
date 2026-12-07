"""UCI Diabetes 130-US Hospitals 1999-2008 (Strack et al., 2014), UCI id 296, CC BY 4.0."""
from __future__ import annotations

import io
import ssl
import urllib.request
import zipfile
from pathlib import Path

import certifi
import pandas as pd

DATA_URL = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_FILE = "diabetic_data.csv"
MAPPING_FILE = "IDS_mapping.csv"
EXPECTED_ROWS = 101_766
EXPECTED_COLUMNS = 50


def download_dataset(raw_dir: Path = RAW_DIR) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    if (raw_dir / DATA_FILE).exists() and (raw_dir / MAPPING_FILE).exists():
        return raw_dir
    # python.org builds on macOS ship without root certificates
    tls = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(DATA_URL, timeout=120, context=tls) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for member in archive.namelist():
            name = Path(member).name
            if name in (DATA_FILE, MAPPING_FILE):
                (raw_dir / name).write_bytes(archive.read(member))
    missing = [f for f in (DATA_FILE, MAPPING_FILE) if not (raw_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"Archive from {DATA_URL} did not contain {missing}")
    return raw_dir


def load_raw(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    download_dataset(raw_dir)
    # keep_default_na=False: 'None' in A1Cresult / max_glu_serum means "not tested", not NaN
    df = pd.read_csv(
        raw_dir / DATA_FILE, na_values=["?"], keep_default_na=False, low_memory=False
    )
    if df.shape != (EXPECTED_ROWS, EXPECTED_COLUMNS):
        raise ValueError(
            f"Unexpected shape {df.shape}; expected ({EXPECTED_ROWS}, {EXPECTED_COLUMNS})"
        )
    return df


def load_id_mapping(raw_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    """IDS_mapping.csv stacks three id -> description tables separated by blank lines."""
    download_dataset(raw_dir)
    text = (raw_dir / MAPPING_FILE).read_text()
    blocks = [b for b in text.replace("\r\n", "\n").split("\n,\n") if b.strip()]
    tables: dict[str, pd.DataFrame] = {}
    for block in blocks:
        table = pd.read_csv(io.StringIO(block.strip()), keep_default_na=False)
        id_col = table.columns[0]
        table[id_col] = table[id_col].astype(int)
        tables[id_col] = table.set_index(id_col)["description"]
    return tables
