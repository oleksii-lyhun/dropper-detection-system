"""Розподілений обмін оцінками та правилами між обчислювальними вузлами.

Імітація: вузли живуть в одному процесі, кожний навчається на власній частці
розмічених даних (``trustnet.make_shards``: випадкова, за групами
споріднених реалізацій або незбалансована). Довіра до вузла оновлюється за
його відповідями на приховані контрольні програми (Beta-модель, підрозділ
3.4); вузол може утриматись від оцінки для незнайомих програм; вузли з
довірою нижче порога й нижче медіани відсторонюють. Оцінки вузлів
об'єднують із вагами довіри; якщо всі утримались — рішення ⊥.

Одержані від іншого вузла правила приймають лише після повторної перевірки
специфічності на розмічених послідовностях вузла-отримувача
(``rule_validation.evaluate_rule``: однобічні межі Вілсона для часток
неспрацювань на легітимних програмах і на іншому зловмисному ПЗ).
"""
from __future__ import annotations

import numpy as np

from src.common import features as FE, operating_point as OP
from src.method_a_seqrules import mining as MIN
from src.method_b_trustnet import rule_validation as RV, trustnet as T
from src.method_b_trustnet.run import build_features
from dds.beh.tokens import rule_tokens
from dds.common import ABSTAIN, labelled_streams, now_iso

N_NODES = 5


def aggregate(nodes, X) -> tuple[np.ndarray, np.ndarray]:
    """Зважене за довірою об'єднання оцінок активних вузлів (⊥, якщо всі утримались)."""
    active = [nd for nd in nodes if not nd.evicted and nd.clf is not None]
    n = X.shape[0]
    if not active:
        return np.full(n, np.nan), np.ones(n, dtype=bool)
    Pm = np.full((len(active), n), np.nan)
    for r, nd in enumerate(active):
        p, _abst = nd.vote(X)
        Pm[r] = p
    W = np.array([nd.tau for nd in active])[:, None] * np.ones((1, n))
    W = np.where(np.isnan(Pm), 0.0, W)
    num = np.nansum(np.where(np.isnan(Pm), 0.0, Pm) * W, axis=0)
    den = W.sum(axis=0)
    unknown = den == 0
    return np.where(unknown, np.nan, num / np.maximum(den, 1e-12)), unknown


def simulate_nodes(tok, labels, n_nodes=N_NODES, scenario="random", k_comp=0,
                   alpha_eta=0.05, n_decoys=40, target_fpr=OP.TARGET_FPR_TOTAL,
                   seed=0) -> dict:
    """Навчити вузли, оновити довіру за прихованими контрольними програмами, відкалібрувати поріг.

    Контрольні програми (``n_decoys``, не більше десятої частини навчальних даних)
    відокремлюють від навчальної частини до поділу на частки; поріг об'єднаної
    оцінки калібрують на налаштувальній частині без спільних груп з навчальною.
    """
    shas, y, orig, fam = labelled_streams(tok, labels)
    fam_map = dict(zip(shas, fam))
    X = build_features(tok, shas)
    fit_sha, val_sha = OP.family_disjoint_val(shas, fam_map, seed=seed)
    by = {s: i for i, s in enumerate(shas)}
    fit = np.array([by[s] for s in fit_sha])
    val = np.array([by[s] for s in val_sha])
    rng = np.random.default_rng(seed)
    families = np.asarray(fam)
    # приховані контрольні програми відокремлюють від навчальної частини ДО поділу
    # на частки: вузли їх не бачать під час навчання, а їхні групи споріднених
    # реалізацій можуть траплятися у частках (інакше у сценарії family жоден
    # вузол не отримав би жодного контролю і довіра лишалась би апріорною)
    n_decoys = min(int(n_decoys), max(1, len(fit) // 10))
    decoys = rng.choice(fit, size=n_decoys, replace=False)
    fit = np.setdiff1d(fit, decoys)
    shards = T.make_shards(fit, families, n_nodes, scenario, rng)
    nodes = [T.Node(i, sh, {families[j] for j in sh}, alpha_eta=alpha_eta)
             for i, sh in enumerate(shards)]
    for nd in nodes:
        nd.fit(X, y, seed=seed * 1000 + nd.id)
    comp = rng.choice(n_nodes, size=k_comp, replace=False) if k_comp else []
    for c in comp:
        nodes[int(c)].compromised = True
    # раунд: оновлення довіри за контрольними програмами, відсторонення, оцінки на val
    vsc, _unk, taus = T.run_round(nodes, X, y, families, val, decoys, scenario)
    thr = float(OP.threshold_at_fpr(np.where(np.isnan(vsc), 0.0, vsc), orig[val], target_fpr))
    return {"kind": "nodes", "nodes": nodes, "api_vocab": {n: i for i, n in enumerate(tok["api_vocab"])},
            "n_api": len(tok["api_vocab"]), "threshold": thr, "scenario": scenario,
            "alpha_eta": float(alpha_eta), "n_decoys": int(len(decoys)),
            "trust": [round(float(t), 4) for t in taus],
            "evicted": [bool(nd.evicted) for nd in nodes],
            "compromised": [bool(nd.compromised) for nd in nodes],
            "shard_sizes": [int(len(sh)) for sh in shards],
            "seed": int(seed), "created": now_iso(), "version": 1}


def features_for_codes(state, codes):
    """Лічильники уніграм і біграм кодів викликів для однієї послідовності (формат вузлів)."""
    from scipy import sparse
    n_api = state["n_api"]
    a = np.asarray(codes, dtype=np.int64)
    a = a[a >= 0]
    cols, data = [], []
    if len(a):
        u, c = np.unique(a, return_counts=True)
        cols.append(u); data.append(c)
        if len(a) > 1:
            b = a[:-1] * n_api + a[1:]
            ub, cb = np.unique(b, return_counts=True)
            cols.append(ub + n_api); data.append(cb)
    shape = (1, n_api + n_api * n_api)
    if not data:
        return sparse.csr_matrix(shape, dtype=np.float32)
    cols = np.concatenate(cols); data = np.concatenate(data).astype(np.float32)
    return sparse.csr_matrix((data, (np.zeros(len(cols), dtype=int), cols)), shape=shape)


def decide(state, codes) -> dict:
    """Рішення мережі вузлів для однієї послідовності кодів викликів."""
    sc, unknown = aggregate(state["nodes"], features_for_codes(state, codes))
    if unknown[0]:
        return {"decision": ABSTAIN, "score": None, "reason": "every node abstained"}
    return {"decision": int(sc[0] >= state["threshold"]), "score": round(float(sc[0]), 6),
            "threshold": state["threshold"]}


def validate_received(received: dict, tok, labels, *, kappa_b_min=0.80, kappa_m_min=0.70,
                      delta_kappa=0.05, alpha_kappa=0.05, min_benign=20,
                      min_other_malware=20) -> dict:
    """Перевірити одержану бібліотеку правил на розмічених даних отримувача."""
    shas, y, orig, _fam = labelled_streams(tok, labels)
    enc = received.get("encoding", {})
    compatible = (enc.get("categories") == list(FE.CATEGORIES)
                  and enc.get("predicates") == list(FE.PREDICATES))
    seqs = {s: rule_tokens(tok["samples"][s]["cat"], tok["samples"][s]["pred"],
                           received.get("collapse_repeats", False)) for s in shas}
    b_idx = [i for i, o in enumerate(orig) if o == "benign"]
    m_idx = [i for i, o in enumerate(orig) if o == "malware_other"]
    pats = [tuple(r["tokens"]) for r in received["rules"]]
    hb = MIN.presence_matrix([seqs[shas[i]] for i in b_idx], pats, received["max_gap"],
                             received["occ_cap"], "  recv/B") if pats and b_idx else np.zeros((0, len(pats)))
    hm = MIN.presence_matrix([seqs[shas[i]] for i in m_idx], pats, received["max_gap"],
                             received["occ_cap"], "  recv/M") if pats and m_idx else np.zeros((0, len(pats)))
    out, states = [], []
    for j, r in enumerate(received["rules"]):
        nb, nm = len(b_idx), len(m_idx)
        fb = int(hb[:, j].sum()) if nb else 0
        fm = int(hm[:, j].sum()) if nm else 0
        d = RV.evaluate_rule(RV.SpecificityCounts(nb - fb, nb), RV.SpecificityCounts(nm - fm, nm),
                             compatible=compatible, kappa_b_min=kappa_b_min,
                             kappa_m_min=kappa_m_min, delta_kappa=delta_kappa,
                             alpha_kappa=alpha_kappa, min_benign=min_benign,
                             min_other_malware=min_other_malware)
        states.append(d.state)
        out.append({"rule": r.get("text") or r["tokens"], "state": d.state.value,
                    "reason": d.reason,
                    "kappa_B_local": None if not nb else round(1 - fb / nb, 4),
                    "kappa_M_local": None if not nm else round(1 - fm / nm, 4)})
    counts = RV.count_rule_states(states)
    return {"compatible": compatible, "n_benign": len(b_idx), "n_other_malware": len(m_idx),
            "accepted": counts.accepted, "rejected": counts.rejected,
            "deferred": counts.deferred, "incompatible": counts.incompatible,
            "rules": out}
