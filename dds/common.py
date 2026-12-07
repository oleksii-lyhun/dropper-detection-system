"""Спільні засоби пакета: розмічені дані, збереження артефактів, рішення з утриманням."""
from __future__ import annotations

import datetime as _dt
import gzip
import json
import os
import pickle

import numpy as np
import pandas as pd

ABSTAIN = "⊥"            # утримання від рішення


def now_iso() -> str:
    return _dt.datetime.now().replace(microsecond=0).isoformat()


def read_labels(labels_csv: str, meta_csv: str | None = None) -> pd.DataFrame:
    """Таблиця sha256, label, family (family — з meta або 'unknown')."""
    lab = pd.read_csv(labels_csv)
    if "sha256" not in lab or "label" not in lab:
        raise ValueError("labels CSV must have columns sha256,label")
    if "family" not in lab.columns:
        lab["family"] = np.nan
    if meta_csv:
        meta = pd.read_csv(meta_csv)
        if "family" in meta.columns:
            fam = dict(zip(meta.sha256, meta.family))
            lab["family"] = lab["family"].where(lab["family"].notna(),
                                                lab.sha256.map(fam))
    lab["family"] = lab["family"].fillna("unknown").astype(str)
    return lab[["sha256", "label", "family"]].drop_duplicates("sha256")


def labelled_streams(tok: dict, labels: pd.DataFrame):
    """Перетин потоків токенів і розмітки -> (shas, y, orig_label, family)."""
    have = set(tok["samples"])
    lab = labels[labels.sha256.isin(have)].reset_index(drop=True)
    if lab.empty:
        raise ValueError("no labelled samples among the token streams")
    shas = list(lab.sha256)
    y = (lab.label == "dropper").astype(int).to_numpy()
    orig = lab.label.to_numpy()
    fam = lab.family.to_numpy()
    return shas, y, orig, fam


def save_artifact(obj: dict, path: str) -> None:
    """Зберегти артефакт (модель, бібліотеку, стан вузлів) як стиснутий pickle."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "wb") as fh:
        pickle.dump(obj, fh, protocol=5)


def load_artifact(path: str) -> dict:
    with open(path, "rb") as fh:
        magic = fh.read(2)
    opener = gzip.open if magic == b"\x1f\x8b" else open
    with opener(path, "rb") as fh:
        return pickle.load(fh)


def jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def dump_json(obj, path: str | None):
    s = json.dumps(obj, ensure_ascii=False, indent=1, default=jsonable)
    if path:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(s + "\n")
    return s
