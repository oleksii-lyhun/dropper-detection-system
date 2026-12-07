"""Орієнтований граф викликів для графової моделі (обгортка над dropper_gat.graphs).

Зразок у форматі пакета ``dropper_gat``: словник з ключами sha256, label,
family, first_seen, processes (список процесів, кожен — список розширених
записів викликів ``parse_reports._norm_call``) і trace_len. Граф будує
``dropper_gat.graphs.sample_to_graph``: вузли — виклики API з 17 ознаками,
ребра — порядок і відношення між викликами з 4 ознаками.
"""
from __future__ import annotations

import os
import pickle
import time
from multiprocessing import Pool

from dropper_gat.graphs import build_vocab, sample_to_graph, make_pyg_dataset, load_samples  # noqa: F401
from dropper_gat.parse_reports import parse_report


def sample_from_report(path: str, label: str = "unknown", family: str = "unknown",
                       first_seen: str = "") -> dict:
    procs = parse_report(path)
    return {"sha256": os.path.basename(path)[:-5] if path.endswith(".json") else os.path.basename(path),
            "label": label, "family": family, "first_seen": first_seen,
            "processes": procs, "trace_len": sum(len(p) for p in procs)}


def _one(args):
    path, label, family = args
    try:
        return sample_from_report(path, label, family)
    except Exception as e:  # noqa: BLE001
        return {"sha256": os.path.basename(path)[:-5], "error": f"{type(e).__name__}: {e}"}


def build_samples(report_dirs, labels, out_pkl: str, jobs: int = 4, min_trace: int = 1,
                  quiet: bool = False) -> list:
    """Зразки для графової моделі лише для розмічених програм (labels: sha256, label, family)."""
    from dds.beh.tokens import list_reports
    lab = {r.sha256: (r.label, getattr(r, "family", "unknown") or "unknown")
           for r in labels.itertuples(index=False)}
    files = [(f, *lab[os.path.basename(f)[:-5]]) for f in list_reports(report_dirs)
             if os.path.basename(f)[:-5] in lab]
    if not quiet:
        print(f"[graphs] {len(files)} labelled reports, {jobs} workers", flush=True)
    t0 = time.time()
    out, errors = [], 0
    with Pool(jobs) as pool:
        for n, s in enumerate(pool.imap_unordered(_one, files, chunksize=2), 1):
            if "error" in s:
                errors += 1
            elif s["trace_len"] >= min_trace:
                out.append(s)
            if not quiet and n % 200 == 0:
                print(f"[graphs] {n}/{len(files)} ({time.time()-t0:.0f}s)", flush=True)
    out.sort(key=lambda s: s["sha256"])
    os.makedirs(os.path.dirname(os.path.abspath(out_pkl)), exist_ok=True)
    with open(out_pkl, "wb") as fh:
        pickle.dump(out, fh, protocol=5)
    if not quiet:
        print(f"[graphs] {len(out)} samples, {errors} errors, {time.time()-t0:.0f}s -> {out_pkl}")
    return out
