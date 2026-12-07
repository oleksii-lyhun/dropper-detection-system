"""Бібліотека поведінкових правил: формування, застосування, каскад.

Формування повторює метод формування правил (підрозділ 3.3,
``src.method_a_seqrules``): пошук послідовнісних правил з обмеженням розривів
серед дроперів навчальної частини, допуск за підтримкою, представленістю в
групах споріднених реалізацій і специфічністю щодо двох негативних підкласів
(легітимні програми та інше зловмисне програмне забезпечення), жадібний добір
за приростом покриття. Оцінювач — логістична регресія над вектором спрацювань
правил (варіант A′), константа регуляризації обирається за ROC-AUC на
налаштувальній частині, там само калібрується поріг θ_R за обмеженням частки
хибнопозитивних рішень.

Каскад (алгоритм 3.4): програму з |Q − θ_R| < Δ передають засобу поглибленого
аналізу (оцінювач повної послідовності), решту вирішує бібліотека правил.
"""
from __future__ import annotations

import numpy as np

from src.common import features as FE, operating_point as OP, progress as P
from src.method_a_seqrules import mining as MIN
from src.method_a_seqrules.run import build_library
from dds.beh.tokens import rule_tokens
from dds.common import ABSTAIN, labelled_streams, now_iso

DEFAULTS = dict(min_support=0.10, kappa_b=0.80, kappa_m=0.70, min_families=5,
                library_max=30, max_gap=5, occ_cap=128,
                max_candidates_level=20000, max_candidates_kappa=2500,
                mine_timeout_s=900.0)


def _hits(seqs, rules, max_gap, occ_cap, label="  hits"):
    pats = [tuple(r["tokens"]) for r in rules]
    return MIN.presence_matrix(list(seqs), pats, max_gap, occ_cap, label).astype(np.float64)


def _fit_combiner(Xf, yf, Xv, yv):
    """Логістична регресія над спрацюваннями правил; C — за ROC-AUC на val.

    Та сама процедура, що в ``src.method_a_seqrules.run.score_learned``, але
    з поверненням навчених об'єктів для подальшого застосування.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    if len(np.unique(yf)) < 2 or Xf.std() == 0:
        return None, None
    sc = StandardScaler().fit(Xf)
    Xf_, Xv_ = sc.transform(Xf), sc.transform(Xv)
    best_auc, best = -1.0, None
    for C in (0.1, 1.0, 10.0):
        clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(Xf_, yf)
        try:
            auc = roc_auc_score(yv, clf.predict_proba(Xv_)[:, 1]) if len(np.unique(yv)) == 2 else 0.5
        except ValueError:
            auc = 0.5
        if auc > best_auc:
            best_auc, best = auc, clf
    return sc, best


def mine_library(tok, labels, target_fpr=OP.TARGET_FPR_TOTAL, seed=0,
                 collapse_repeats=False, **params) -> dict:
    """Сформувати бібліотеку правил і відкалібрувати θ_R на налаштувальній частині."""
    cfgp = dict(DEFAULTS, **params)
    shas, y, orig, fam = labelled_streams(tok, labels)
    fam_map = dict(zip(shas, fam))
    seqs = [rule_tokens(tok["samples"][s]["cat"], tok["samples"][s]["pred"],
                        collapse_repeats) for s in shas]
    fit_sha, val_sha = OP.family_disjoint_val(shas, fam_map, seed=seed)
    by = {s: i for i, s in enumerate(shas)}
    fit = np.array([by[s] for s in fit_sha])
    val = np.array([by[s] for s in val_sha])

    cfg = dict(use_predicates=True, use_kappa_M=True, seeding="frequency_all",
               min_support_pos=cfgp["min_support"], kappa_B_min=cfgp["kappa_b"],
               kappa_M_min=cfgp["kappa_m"], min_families=cfgp["min_families"],
               library_max_rules=cfgp["library_max"], max_gap=cfgp["max_gap"],
               occ_cap=cfgp["occ_cap"], seed_frac=0.25, seed=seed,
               max_candidates_per_level=cfgp["max_candidates_level"],
               max_candidates_for_kappa=cfgp["max_candidates_kappa"],
               attention_weights=None)
    dl = P.Deadline(cfgp["mine_timeout_s"], "rules/mine")
    rules, diag = build_library(seqs, y, np.asarray(fam), orig, fit, cfg, "full", dl)
    lib = {"kind": "rules", "rules": rules, "max_gap": cfgp["max_gap"],
           "occ_cap": cfgp["occ_cap"], "collapse_repeats": bool(collapse_repeats),
           "n_pred": FE.VOCAB_SIZE, "token_names": [FE.token_name(i) for i in range(FE.VOCAB_SIZE)],
           "target_fpr": float(target_fpr), "diagnostics": diag, "seed": int(seed),
           "params": cfgp, "n_fit": int(len(fit)), "n_val": int(len(val)),
           "created": now_iso(), "version": 1,
           "scaler": None, "combiner": None, "theta": 1.0, "val_auc": None}
    if not rules:
        return lib
    Xf = _hits([seqs[i] for i in fit], rules, lib["max_gap"], lib["occ_cap"], "  fit")
    Xv = _hits([seqs[i] for i in val], rules, lib["max_gap"], lib["occ_cap"], "  val")
    sc, comb = _fit_combiner(Xf, y[fit], Xv, y[val])
    lib["scaler"], lib["combiner"] = sc, comb
    vs = _scores_from_hits(lib, Xv)
    lib["theta"] = float(OP.threshold_at_fpr(vs, orig[val], target_fpr))
    lib["achieved"] = OP.achieved_fpr(vs, orig[val], lib["theta"])
    if len(np.unique(y[val])) == 2:
        from sklearn.metrics import roc_auc_score
        lib["val_auc"] = round(float(roc_auc_score(y[val], vs)), 4)
    return lib


def _scores_from_hits(lib, H):
    if lib["combiner"] is None:                       # зважена сума (варіант A)
        w = np.asarray([r["weight"] for r in lib["rules"]])
        return H @ w
    return lib["combiner"].predict_proba(lib["scaler"].transform(H))[:, 1]


def apply_library(lib, cat, pred) -> dict:
    """Застосувати бібліотеку до однієї послідовності: Q, спрацювання, рішення."""
    if not lib["rules"]:
        return {"decision": ABSTAIN, "Q": None, "fired": [], "reason": "empty library"}
    seq = rule_tokens(np.asarray(cat), np.asarray(pred), lib["collapse_repeats"])
    H = _hits([seq], lib["rules"], lib["max_gap"], lib["occ_cap"], "  apply")
    q = float(_scores_from_hits(lib, H)[0])
    fired = [int(j) for j in np.flatnonzero(H[0] > 0)]
    return {"decision": int(q >= lib["theta"]), "Q": round(q, 6), "theta": lib["theta"],
            "fired": fired,
            "fired_rules": [" ".join(lib["token_names"][t] for t in lib["rules"][j]["tokens"])
                            for j in fired]}


def cascade(lib_result: dict, delta: float, deep) -> dict:
    """Каскад: |Q − θ_R| < Δ -> поглиблений аналіз ``deep()``; інакше рішення правил."""
    q = lib_result.get("Q")
    if q is None:
        d = deep()
        return {"stage": "deep", "rules": lib_result, "deep": d, "decision": d["decision"]}
    if abs(q - lib_result["theta"]) < delta:
        d = deep()
        return {"stage": "deep", "rules": lib_result, "deep": d, "decision": d["decision"]}
    return {"stage": "rules", "rules": lib_result, "decision": lib_result["decision"]}


def export_json(lib) -> dict:
    """Переносне подання бібліотеки (без навчених об'єктів) для обміну між вузлами."""
    return {"kind": "rules", "version": lib["version"], "created": lib["created"],
            "encoding": {"categories": list(FE.CATEGORIES), "predicates": list(FE.PREDICATES)},
            "max_gap": lib["max_gap"], "occ_cap": lib["occ_cap"],
            "collapse_repeats": lib["collapse_repeats"],
            "rules": [{"tokens": r["tokens"],
                       "text": " ".join(lib["token_names"][t] for t in r["tokens"]),
                       "kappa_B": r["kappa_B"], "kappa_M": r["kappa_M"],
                       "support_pos": r["support_pos"], "n_families": r["n_families"],
                       "weight": r["weight"]} for r in lib["rules"]]}
