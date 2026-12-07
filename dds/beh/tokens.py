"""Потоки токенів «категорія виклику – предикат аргументу» за звітами CAPEv2.

Для кожного запису журналу обчислюють три коди:

    api  : int32 — код імені виклику у словнику корпусу (вхід оцінювача за
                   початковим фрагментом і опорного оцінювача);
    cat  : int8  — категорія дії (filesystem, registry, process, memory,
                   network, crypto, other);
    pred : int8  — предикат над аргументами (один на виклик; перший збіг за
                   фіксованим порядком перевірки, інакше NONE).

Токен методу формування правил = cat * |PRED| + pred. Порядок викликів той
самий, що в журналі (``dds.mon.observe``): процеси в порядку появи, виклики в
порядку виконання. Функція ``verify`` звіряє довжини потоків із ``trace_len``
у переліку корпусу; розходження означає, що засоби подання бачать різні
послідовності.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys
import time
from multiprocessing import Pool

import numpy as np

from dropper_gat.graphs import categorize, CATEGORIES
from dropper_gat.parse_reports import _arglist, _processes
from src.common.features import PREDICATES
from dds.beh.paths import norm_path, buffer_is_pe

CAT_IDX = {c: i for i, c in enumerate(CATEGORIES)}
PRED_IDX = {p: i for i, p in enumerate(PREDICATES)}
N_PRED = len(PREDICATES)

_IPV4 = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
_SCRIPT_EXT = {"ps1", "vbs", "vbe", "js", "jse", "bat", "cmd", "hta", "wsf", "wsh"}
_SELF_HANDLE = {"0xffffffff", "0xffffffffffffffff", "-1", "", "0x0"}

_SPAWN = {"createprocessinternalw", "createprocessw", "createprocessa",
          "ntcreateuserprocess", "shellexecuteexw", "shellexecutew",
          "shellexecuteexa", "winexec"}
_REMOTE_THREAD = {"createremotethread", "createremotethreadex", "ntcreatethreadex",
                  "rtlcreateuserthread", "queueuserapc", "ntqueueapcthread"}
_PWRITE = {"writeprocessmemory", "ntwritevirtualmemory"}
_ALLOC = {"virtualalloc", "virtualallocex", "ntallocatevirtualmemory",
          "virtualprotect", "virtualprotectex", "ntprotectvirtualmemory"}
_DNS = {"dnsquery_a", "dnsquery_w", "dnsquery_utf8", "getaddrinfo", "gethostbyname"}
_OPEN_PROC = {"openprocess", "ntopenprocess"}
_FILE_WRITE = {"writefile", "ntwritefile"}
_SIZE_ARGS = ("length", "size", "buffersize", "numberofbytestowrite")
_SVC = ("createservice",)
_CRYPTO = ("crypt", "bcrypt", "ncrypt")
_TASK_HINT = ("schtasks", "taskschd", "itaskservice", "\\tasks\\")


def predicate_for(api: str, args) -> str:
    """Один предикат на виклик: від специфічного до загального, перший збіг."""
    a = api.lower()
    names = {n.lower(): (pv, v) for n, pv, v in args}

    # --- дієслова процесів, пам'яті, потоків: за ім'ям виклику з уточненням за аргументами ---
    if a in _SPAWN:
        flags = (names.get("creationflags", ("", ""))[1]
                 or names.get("createflags", ("", ""))[1] or "")
        try:
            if int(str(flags), 0) & 0x4:          # CREATE_SUSPENDED
                return "PROC_CREATE_SUSPENDED"
        except (TypeError, ValueError):
            if "suspend" in str(flags).lower():
                return "PROC_CREATE_SUSPENDED"
        return "PROC_CREATE"
    if a in _REMOTE_THREAD:
        return "THREAD_REMOTE"
    if a in _PWRITE:
        h = names.get("processhandle", ("", ""))[1].lower()
        return "MEM_WRITE_FOREIGN" if h not in _SELF_HANDLE else "MEM_ALLOC_RWX"
    if a in _ALLOC:
        prot = (names.get("protection", ("", ""))[0] or "").lower()
        if "execute" in prot:
            return "MEM_ALLOC_RWX"
    if a in _OPEN_PROC:
        h = names.get("processhandle", ("", ""))[1].lower()
        if h not in _SELF_HANDLE:
            return "PROC_OPEN_FOREIGN"
    if a in _DNS:
        return "NET_DNS"
    if any(a.startswith(s) for s in _SVC):
        return "SVC_CREATE"

    # --- предикати за аргументами: один перегляд усіх значень ---
    for n, pv, v in args:
        nl, pvl, vl = n.lower(), (pv or "").lower(), (v or "").lower()
        blob = pvl or vl

        if nl in ("buffer", "data") and buffer_is_pe(pv or v) != "none":
            return "FILE_WRITE_PE"
        if blob.startswith("https://"):
            return "NET_HTTPS"
        if blob.startswith("http://"):
            return "NET_HTTP"
        if nl in ("hostname", "servername", "ipaddress", "url") and _IPV4.match(blob.strip()):
            return "NET_RAW_IP"
        if nl == "port":
            if vl.strip() in ("443",):
                return "NET_HTTPS"
            if vl.strip() in ("80", "8080"):
                return "NET_HTTP"

        if "\\policies\\" in blob:
            return "REG_POLICY"
        if "currentversion\\run" in blob:
            return "REG_RUNKEY"
        if "currentcontrolset\\services" in blob:
            return "REG_SERVICE"
        if any(t in blob for t in _TASK_HINT):
            return "TASK_CREATE"

        if nl in ("filename", "filepath", "path", "librarypath", "imagepath",
                  "applicationname", "commandline", "lpfilename", "desiredaccess",
                  "modulename", "targetfilename", "existingfilename"):
            if not blob:
                continue
            _canon, dir_token, ext, _kind = norm_path(pv or v)
            if "start menu\\programs\\startup" in blob:
                return "PATH_STARTUP"
            if ext in _SCRIPT_EXT:
                return "EXT_SCRIPT"
            if dir_token == "TEMP":
                return "PATH_TEMP"
            if dir_token == "SYSTEM":
                return "PATH_SYSTEM32"
            if dir_token == "PROGRAMDATA":
                return "PATH_PROGRAMDATA"
            if dir_token == "APPDATA":
                return "PATH_APPDATA"
            if dir_token == "USERPROFILE":
                return "PATH_USERPROFILE"
            if ext == "dll":
                return "EXT_DLL"
            if ext == "exe":
                return "EXT_EXE"

    # запис файла обсягом не менше 64 КіБ — за аргументом розміру, не за буфером
    if a in _FILE_WRITE:
        for n, _pv, v in args:
            if n.lower() in _SIZE_ARGS:
                try:
                    if int(str(v), 0) >= 65536:
                        return "SIZE_GE_64K"
                except (TypeError, ValueError):
                    pass

    if any(a.startswith(c) for c in _CRYPTO):
        return "CRYPTO_API"
    return "NONE"


def extract_token_stream(report: dict):
    """Звіт CAPEv2 -> (api_names, api_codes, cat_codes, pred_codes).

    ``api_names[i]`` — ім'я виклику з локальним кодом ``i``; коди ``api_codes``
    локальні для цього звіту й переводяться у словник корпусу в ``build``.
    """
    local: dict[str, int] = {}
    api_out, cat_out, pred_out = [], [], []
    for proc in _processes(report):
        for c in proc.get("calls") or proc.get("api_calls") or []:
            if not isinstance(c, dict):
                continue
            api = str(c.get("api") or c.get("name") or "")
            if not api:
                continue
            code = local.get(api)
            if code is None:
                code = local[api] = len(local)
            args = _arglist(c)
            api_out.append(code)
            cat_out.append(CAT_IDX[categorize(api, str(c.get("category") or ""))])
            pred_out.append(PRED_IDX[predicate_for(api, args)])
    inv = [""] * len(local)
    for name, i in local.items():
        inv[i] = name
    return (inv,
            np.asarray(api_out, dtype=np.int32),
            np.asarray(cat_out, dtype=np.int8),
            np.asarray(pred_out, dtype=np.int8))


def rule_tokens(cat, pred, collapse_repeats: bool = False) -> np.ndarray:
    """Токен методу правил = cat * |PRED| + pred; за потреби стискання повторів."""
    seq = cat.astype(np.int16) * N_PRED + pred.astype(np.int16)
    if collapse_repeats and len(seq) > 1:
        keep = np.ones(len(seq), dtype=bool)
        keep[1:] = seq[1:] != seq[:-1]
        seq = seq[keep]
    return seq


def remap_to_vocab(api_names, api_codes, vocab: dict) -> np.ndarray:
    """Локальні коди звіту -> коди словника корпусу (невідомі імена додаються)."""
    remap = np.empty(len(api_names), dtype=np.int32)
    for i, name in enumerate(api_names):
        g = vocab.get(name)
        if g is None:
            g = vocab[name] = len(vocab)
        remap[i] = g
    return remap[api_codes] if len(api_codes) else api_codes.astype(np.int32)


def _parse_one(path: str):
    """-> (sha256, api_names, api_codes, cat, pred) або (sha256, текст помилки)."""
    sha = os.path.basename(path)[:-5]
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            report = json.load(fh)
    except Exception as e:  # noqa: BLE001
        return sha, f"{type(e).__name__}: {e}"
    inv, api, cat, pred = extract_token_stream(report)
    return sha, inv, api, cat, pred


def list_reports(dirs) -> list[str]:
    """Усі *.json у заданих каталогах (рекурсивно), відсортовані за шляхом."""
    files = []
    for d in dirs:
        for root, _dirs, names in os.walk(d):
            files += [os.path.join(root, f) for f in names if f.endswith(".json")]
    return sorted(files)


def build(report_dirs, out_pkl: str, jobs: int = 8, limit: int | None = None,
          only: set | None = None, quiet: bool = False) -> dict:
    """Побудувати потоки токенів для каталогів звітів і зберегти у pickle."""
    files = list_reports(report_dirs)
    if only is not None:
        files = [f for f in files if os.path.basename(f)[:-5] in only]
    if limit:
        files = files[:limit]
    if not quiet:
        print(f"[tokens] {len(files)} reports, {jobs} workers", flush=True)

    vocab: dict[str, int] = {}
    samples, errors = {}, {}
    t0 = time.time()
    with Pool(jobs) as pool:
        for n, res in enumerate(pool.imap_unordered(_parse_one, files, chunksize=4), 1):
            if len(res) == 2:
                errors[res[0]] = res[1]
                continue
            sha, inv, api, cat, pred = res
            samples[sha] = {"api": remap_to_vocab(inv, api, vocab), "cat": cat, "pred": pred}
            if not quiet and n % 200 == 0:
                print(f"[tokens] {n}/{len(files)} ({time.time()-t0:.0f}s)", flush=True)

    inv_vocab = [""] * len(vocab)
    for name, i in vocab.items():
        inv_vocab[i] = name
    payload = {"api_vocab": inv_vocab, "samples": samples, "errors": errors,
               "predicates": list(PREDICATES), "categories": list(CATEGORIES),
               "source": [os.path.abspath(d) for d in report_dirs]}
    os.makedirs(os.path.dirname(os.path.abspath(out_pkl)), exist_ok=True)
    with open(out_pkl, "wb") as fh:
        pickle.dump(payload, fh, protocol=5)
    if not quiet:
        total = sum(len(v["api"]) for v in samples.values())
        print(f"[tokens] {len(samples)} samples, {total:,} calls, "
              f"{len(inv_vocab)} distinct APIs, {len(errors)} errors, "
              f"{time.time()-t0:.0f}s -> {out_pkl}")
    return payload


def load(path: str) -> dict:
    with open(path, "rb") as fh:
        return pickle.load(fh)


def verify(path: str, meta_csv: str) -> bool:
    """Звірити довжини потоків із trace_len переліку корпусу."""
    import pandas as pd
    d = load(path)
    meta = pd.read_csv(meta_csv)
    got = {s: len(v["api"]) for s, v in d["samples"].items()}
    meta["got"] = meta.sha256.map(got)
    present = meta[meta.got.notna()]
    miss = int(meta.got.isna().sum())
    same = int((present.got == present.trace_len).sum())
    print(f"[verify] {len(meta)} listed: {len(present)} present, {same} exact, {miss} absent")
    if same < len(present):
        bad = present[present.got != present.trace_len].head(5)
        print(bad[["sha256", "trace_len", "got"]].to_string(index=False))
    if d["samples"]:
        pred = np.concatenate([v["pred"] for v in d["samples"].values()])
        nz = float((pred != PRED_IDX["NONE"]).mean())
        print(f"[verify] {nz:.1%} of calls carry a non-NONE predicate")
    return same == len(present)


def main(argv=None):
    ap = argparse.ArgumentParser(description="dds.beh.tokens — потоки токенів зі звітів CAPEv2")
    ap.add_argument("report_dirs", nargs="*", help="каталоги зі звітами *.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--verify", metavar="META_CSV",
                    help="лише звірити --out з переліком корпусу")
    a = ap.parse_args(argv)
    if a.verify:
        sys.exit(0 if verify(a.out, a.verify) else 1)
    if not a.report_dirs:
        ap.error("потрібен принаймні один каталог звітів")
    build(a.report_dirs, a.out, a.jobs, a.limit)


if __name__ == "__main__":
    main()
