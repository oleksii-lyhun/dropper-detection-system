"""Оцінювач за початковим фрагментом послідовності викликів і опорний оцінювач.

Процедура навчання повторює метод раннього виявлення (підрозділ 3.2 і
``src.method_e_early.run``), але замість оцінювального протоколу за
згортками будує одну модель для застосування:

1. розмічені потоки ділять на частину для навчання та налаштувальну частину
   без спільних груп споріднених реалізацій (``operating_point.family_disjoint_val``);
2. бюджет K обирають серед {16, 32, 64, 128, 256} за ROC-AUC на
   налаштувальній частині (або задають явно);
3. словник n-грам (уніграми й біграми кодів викликів) фіксують лише за
   навчальною частиною; випадковий ліс — 300 дерев, збалансовані ваги класів;
4. поріг θ — найменший, за якого частка хибнопозитивних рішень на
   налаштувальній частині не перевищує заданої (типово 0,10).

Рішення для нової послідовності: якщо спостережено менше ніж K викликів і
спостереження не завершено — утримання ⊥ («недостатньо подій»); інакше
оцінка ψ за першими K викликами і рішення [ψ ≥ θ].

``train_full`` будує тим самим рецептом оцінювач повної послідовності — засіб
поглибленого аналізу в каскаді (підрозділ 3.3).
"""
from __future__ import annotations

import numpy as np

from src.common import operating_point as OP
from src.method_e_early.run import ngram_dict
from dds.beh.prologue import BUDGETS, prefix
from dds.common import ABSTAIN, labelled_streams, now_iso

N_TREES = 300


def _fit(feats, idx, y, seed):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_extraction import DictVectorizer
    vec = DictVectorizer(sparse=True)
    X = vec.fit_transform([feats[i] for i in idx])
    clf = RandomForestClassifier(n_estimators=N_TREES, class_weight="balanced",
                                 n_jobs=-1, random_state=seed)
    clf.fit(X, y[idx])
    return vec, clf


def _scores(vec, clf, feats, idx):
    return clf.predict_proba(vec.transform([feats[i] for i in idx]))[:, 1]


def _train(tok, labels, budget, target_fpr, seed, kind):
    from sklearn.metrics import roc_auc_score
    shas, y, orig, fam = labelled_streams(tok, labels)
    fam_map = dict(zip(shas, fam))
    fit_sha, val_sha = OP.family_disjoint_val(shas, fam_map, seed=seed)
    by = {s: i for i, s in enumerate(shas)}
    fit = np.array([by[s] for s in fit_sha])
    val = np.array([by[s] for s in val_sha])
    if len(np.unique(y[fit])) < 2 or len(np.unique(y[val])) < 2:
        raise ValueError("fit and calibration parts must each contain both classes")

    def feats_for(k):
        if k is None:
            return [ngram_dict(tok["samples"][s]["api"]) for s in shas]
        return [ngram_dict(prefix(tok["samples"][s]["api"], k)) for s in shas]

    curve = {}
    if kind == "early" and budget is None:
        best_k, best_auc = None, -1.0
        for b in BUDGETS:
            f = feats_for(b)
            vec, clf = _fit(f, fit, y, seed)
            auc = float(roc_auc_score(y[val], _scores(vec, clf, f, val)))
            curve[b] = round(auc, 4)
            if auc > best_auc:
                best_auc, best_k = auc, b
        budget = best_k
    feats = feats_for(budget if kind == "early" else None)
    vec, clf = _fit(feats, fit, y, seed)
    vs = _scores(vec, clf, feats, val)
    thr = float(OP.threshold_at_fpr(vs, orig[val], target_fpr))
    val_auc = float(roc_auc_score(y[val], vs))
    return {"kind": kind, "K": int(budget) if kind == "early" else None,
            "threshold": thr, "target_fpr": float(target_fpr),
            "achieved": OP.achieved_fpr(vs, orig[val], thr),
            "val_auc": round(val_auc, 4), "val_curve": curve,
            "api_vocab": {name: i for i, name in enumerate(tok["api_vocab"])},
            "vectorizer": vec, "classifier": clf, "seed": int(seed),
            "n_fit": int(len(fit)), "n_val": int(len(val)),
            "created": now_iso(), "version": 1}


def train_early(tok, labels, budget=None, target_fpr=OP.TARGET_FPR_TOTAL, seed=0):
    """Оцінювач за початковим фрагментом; K добирається, якщо не задано."""
    return _train(tok, labels, budget, target_fpr, seed, "early")


def train_full(tok, labels, target_fpr=OP.TARGET_FPR_TOTAL, seed=0):
    """Опорний оцінювач повної послідовності (засіб поглибленого аналізу)."""
    return _train(tok, labels, None, target_fpr, seed, "full")


def codes_for_stream(model, api_names, api_codes) -> np.ndarray:
    """Локальні коди звіту -> коди словника моделі; невідомі імена -> -1."""
    vocab = model["api_vocab"]
    remap = np.array([vocab.get(n, -1) for n in api_names], dtype=np.int64)
    return remap[np.asarray(api_codes, dtype=np.int64)] if len(api_codes) else np.zeros(0, dtype=np.int64)


def score(model, codes) -> float:
    k = model["K"]
    seq = prefix(codes, k) if k else np.asarray(codes)
    X = model["vectorizer"].transform([ngram_dict(seq)])
    return float(model["classifier"].predict_proba(X)[0, 1])


def decide(model, codes, final: bool = False) -> dict:
    """Рішення {0, 1, ⊥} за послідовністю кодів викликів."""
    n = int(len(codes))
    k = model["K"]
    if k and n < k and not final:
        return {"decision": ABSTAIN, "score": None, "n_calls": n, "K": k,
                "reason": f"observed {n} < K={k} calls; observation not finished"}
    s = score(model, codes)
    return {"decision": int(s >= model["threshold"]), "score": round(s, 6),
            "n_calls": n, "K": k, "threshold": model["threshold"]}
