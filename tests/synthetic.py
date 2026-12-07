"""Синтетичний розмічений корпус потоків токенів для перевірки системи.

Жодних реальних трас: послідовності породжує генератор із фіксованим зерном.
Дропери містять ланцюжок «запис у TEMP -> запис PE -> створення процесу»;
інше зловмисне ПЗ — мережевий ланцюжок; легітимні програми — лише шум.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common.features import CATEGORIES, PREDICATES

CAT = {c: i for i, c in enumerate(CATEGORIES)}
PRED = {p: i for i, p in enumerate(PREDICATES)}
API = ["NtCreateFile", "NtWriteFile", "NtClose", "RegOpenKeyExW", "RegQueryValueExW",
       "LdrLoadDll", "LdrGetProcedureAddress", "GetSystemTimeAsFileTime", "NtAllocateVirtualMemory",
       "CreateProcessInternalW", "InternetOpenA", "HttpSendRequestW", "WriteProcessMemory",
       "CreateRemoteThread", "NtQueryInformationProcess", "GetTempPathW", "CryptAcquireContextW",
       "NtOpenKey", "NtReadFile", "RegSetValueExW"]
# (api, cat, pred)
NOISE = [(5, "process", "EXT_DLL"), (6, "process", "NONE"), (7, "other", "NONE"), (2, "filesystem", "NONE"),
         (3, "registry", "NONE"), (4, "registry", "NONE"), (14, "process", "NONE"), (17, "registry", "NONE"),
         (18, "filesystem", "NONE"), (0, "filesystem", "NONE")]
DROPPER_CHAIN = [(15, "filesystem", "PATH_TEMP"), (0, "filesystem", "PATH_TEMP"),
                 (1, "filesystem", "FILE_WRITE_PE"), (9, "process", "PROC_CREATE")]
OTHER_CHAIN = [(10, "network", "NONE"), (11, "network", "NET_HTTPS"), (16, "crypto", "CRYPTO_API"),
               (19, "registry", "REG_RUNKEY")]


def _emit(rng, chain, length):
    api, cat, pred = [], [], []
    pos = sorted(rng.choice(length - len(chain) - 1, size=1, replace=False).tolist()) if chain else []
    i = 0
    while len(api) < length:
        if chain and pos and i == pos[0]:
            for a, c, p in chain:
                api.append(a); cat.append(CAT[c]); pred.append(PRED[p])
                if rng.random() < 0.3:              # розрив у ланцюжку
                    a2, c2, p2 = NOISE[rng.integers(len(NOISE))]
                    api.append(a2); cat.append(CAT[c2]); pred.append(PRED[p2])
            pos.pop(0)
        a, c, p = NOISE[rng.integers(len(NOISE))]
        api.append(a); cat.append(CAT[c]); pred.append(PRED[p])
        i += 1
    return (np.asarray(api[:length], dtype=np.int32), np.asarray(cat[:length], dtype=np.int8),
            np.asarray(pred[:length], dtype=np.int8))


def make_corpus(n_per_class=40, length=48, n_families=8, seed=1):
    rng = np.random.default_rng(seed)
    samples, rows = {}, []
    for label, chain in (("dropper", DROPPER_CHAIN), ("benign", None), ("malware_other", OTHER_CHAIN)):
        for i in range(n_per_class):
            sha = f"{label}_{i:03d}"
            api, cat, pred = _emit(rng, chain, length)
            samples[sha] = {"api": api, "cat": cat, "pred": pred}
            rows.append({"sha256": sha, "label": label, "family": f"{label}_fam{i % n_families}"})
    tok = {"api_vocab": list(API), "samples": samples, "errors": {},
           "predicates": list(PREDICATES), "categories": list(CATEGORIES), "source": ["synthetic"]}
    return tok, pd.DataFrame(rows)
