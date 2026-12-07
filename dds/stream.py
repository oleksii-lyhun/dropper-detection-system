"""Потокове раннє рішення: події надходять по одній, рішення — щойно їх K.

Формат події — один об'єкт JSON на рядок (той самий, що пише
``dds observe --journal``):

    {"pid": 3120, "ppid": 2780, "api": "NtCreateFile", "category": "filesystem",
     "ret": "0x0", "args": [["FileName", "C:\\\\...", "C:\\\\..."], ...]}

``args`` — список трійок [ім'я, подане значення, сире значення]; досить і
пари [ім'я, значення]. Джерелом може бути відтворення збереженого звіту або
будь-який монітор, що пише події в такому вигляді. Підсистема спостереження
не перехоплює виклики сама.
"""
from __future__ import annotations

import json
import sys
from typing import Iterable, Iterator

import numpy as np

from dropper_gat.graphs import categorize
from dds.beh.tokens import CAT_IDX, PRED_IDX, predicate_for
from dds.common import ABSTAIN


def replay(journal) -> Iterator[dict]:
    """Записи журналу (``dds.mon.journal``) -> події потоку, у порядку журналу."""
    for r in journal:
        yield {"pid": r.pid, "ppid": r.ppid, "api": r.api, "category": r.category,
               "ret": r.ret, "args": [list(a) for a in r.args]}


def write_events(events: Iterable[dict], fh) -> int:
    n = 0
    for e in events:
        fh.write(json.dumps(e, ensure_ascii=False) + "\n")
        n += 1
    return n


def read_events(fh) -> Iterator[dict]:
    for line in fh:
        line = line.strip()
        if line:
            yield json.loads(line)


def _args_of(e) -> list[tuple[str, str, str]]:
    out = []
    for a in e.get("args") or []:
        if isinstance(a, dict):
            n, v = str(a.get("name", "")), str(a.get("value", "") or "")
            pv = str(a.get("pretty_value", v) or v)
        elif isinstance(a, (list, tuple)) and len(a) >= 2:
            n, pv = str(a[0]), str(a[1] or "")
            v = str(a[2] if len(a) > 2 else a[1]) or ""
        else:
            continue
        out.append((n, pv, v))
    return out


class StreamState:
    """Накопичувач послідовності: імена викликів, коди категорій і предикатів."""

    def __init__(self):
        self.api_names: list[str] = []
        self.cat: list[int] = []
        self.pred: list[int] = []

    def push(self, e: dict) -> None:
        api = str(e.get("api") or e.get("name") or "")
        if not api:
            return
        self.api_names.append(api)
        self.cat.append(CAT_IDX[categorize(api, str(e.get("category") or ""))])
        self.pred.append(PRED_IDX[predicate_for(api, _args_of(e))])

    def __len__(self):
        return len(self.api_names)

    def codes(self, vocab: dict) -> np.ndarray:
        return np.array([vocab.get(n, -1) for n in self.api_names], dtype=np.int64)

    def cat_pred(self):
        return np.asarray(self.cat, dtype=np.int8), np.asarray(self.pred, dtype=np.int8)


def run_stream(events: Iterable[dict], early=None, rules=None, full=None, delta=0.2,
               stop_at_k: bool = True, out=sys.stdout) -> dict:
    """Споживати події; видати раннє рішення на K-му виклику і підсумкове в кінці."""
    from dds.cls import decide, score as early_score
    st = StreamState()
    k = early["K"] if early else None
    early_result = None
    n = 0
    for e in events:
        st.push(e)
        n = len(st)
        if early is not None and early_result is None and k and n >= k:
            early_result = decide(early, st.codes(early["api_vocab"]))
            out.write(json.dumps({"event": "early", "n_calls": n, **early_result},
                                 ensure_ascii=False) + "\n")
            out.flush()
            if stop_at_k:
                break
    final = {"event": "final", "n_calls": n}
    if early is not None and early_result is None:
        if n == 0:
            final["early"] = {"decision": ABSTAIN, "reason": "no events"}
        else:
            final["early"] = decide(early, st.codes(early["api_vocab"]), final=True)
            final["early"]["note"] = f"sequence ended before K={k}; decision on the final prefix"
    elif early_result is not None:
        final["early"] = early_result
    if rules is not None and n:
        from dds.pat import apply_library, cascade
        cat, pred = st.cat_pred()
        rr = apply_library(rules, cat, pred)
        final["rules"] = rr
        if full is not None:
            final["cascade"] = cascade(rr, delta, lambda: decide(full, st.codes(full["api_vocab"]), final=True))
    elif full is not None and n:
        final["full"] = decide(full, st.codes(full["api_vocab"]), final=True)
    for key in ("cascade", "rules", "full", "early"):
        if key in final and isinstance(final[key], dict) and "decision" in final[key]:
            final["decision"], final["decided_by"] = final[key]["decision"], key
            break
    out.write(json.dumps(final, ensure_ascii=False, default=str) + "\n")
    out.flush()
    return final
