"""Loaders for the two public datasets used here."""
from __future__ import annotations

import hashlib
import urllib.request

import numpy as np
import pandas as pd

from .paths import DATA_DIR, RAW_DIR

# Minnesota radon survey as used by Gelman and Hill (2007), from a pinned commit of the PyMC examples repository.
RADON_URL = (
    "https://raw.githubusercontent.com/pymc-devs/pymc-examples/"
    "3bbc6e0dd3e2d3e1d146e57a310f7fe560ce5070/examples/data/radon.csv"
)
RADON_SHA256 = "4101a87aa11d161b2eb85cb65bdc8a09cb3eddadbd4d34078a4e0329b3df8c77"
RADON_FILE = RAW_DIR / "radon.csv"


def download_radon(force: bool = False) -> None:
    if RADON_FILE.exists() and not force:
        return
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(RADON_URL, timeout=60) as response:
        payload = response.read()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != RADON_SHA256:
        raise RuntimeError(f"radon.csv checksum mismatch: got {digest}")
    RADON_FILE.write_bytes(payload)


def load_radon() -> pd.DataFrame:
    """One row per house: county name, county index (0..84), floor (0 basement, 1 ground floor), log radon."""
    if not RADON_FILE.exists():
        raise FileNotFoundError("data/raw/radon.csv is missing: run `python scripts/download_data.py` first")
    raw = pd.read_csv(RADON_FILE)
    df = pd.DataFrame({
        "county": raw["county"].str.strip(),
        "floor": raw["floor"].astype(int),
        "log_radon": raw["log_radon"].astype(float),
    })
    counties = sorted(df["county"].unique())
    df["county_idx"] = df["county"].map({c: i for i, c in enumerate(counties)}).astype(int)
    return df


def radon_stan_data(df: pd.DataFrame) -> dict:
    return {
        "N": len(df),
        "J": int(df["county_idx"].max()) + 1,
        "county": (df["county_idx"].to_numpy() + 1).tolist(),
        "floor": df["floor"].to_numpy().tolist(),
        "y": df["log_radon"].to_numpy().tolist(),
    }


def load_eight_schools() -> pd.DataFrame:
    """Estimated coaching effects and standard errors in eight schools (Rubin 1981)."""
    return pd.read_csv(DATA_DIR / "eight_schools.csv")


def county_values(df: pd.DataFrame, county: str) -> np.ndarray:
    return df.loc[df["county"] == county, "log_radon"].to_numpy()
