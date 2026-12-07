"""Графова модель з увагою над орієнтованим графом викликів (пакет dropper_gat).

Навчання повторює рецепт заморожених дослідів початкового набору
(``dropper_gat.train_gnn``): словник імен викликів лише за навчальною
частиною, 17 ознак вузла і 4 ознаки ребра, два шари уваги (8 голів, 64
приховані), зважена перехресна ентропія, рання зупинка за F1 на
налаштувальній частині. Як і для інших оцінювачів системи, поріг рішення
калібрується на налаштувальній частині без спільних груп споріднених
реалізацій за обмеженням частки хибнопозитивних рішень.
"""
from __future__ import annotations

import numpy as np

from src.common import operating_point as OP
from dropper_gat import graphs
from dropper_gat.train_gnn import _make_model, _predict, _train_one
from dds.common import ABSTAIN, now_iso

HPARAMS = dict(hidden=64, heads=8, dropout=0.4, lr=1e-3, epochs=100, patience=15, batch_size=32)


def _labelled(samples, labels):
    lab = {r.sha256: (r.label, getattr(r, "family", "unknown") or "unknown")
           for r in labels.itertuples(index=False)}
    out = []
    for s in samples:
        if s["sha256"] in lab:
            s = dict(s); s["label"], s["family"] = lab[s["sha256"]]
            out.append(s)
    return out


def _loader(data_list, idx, batch_size, shuffle=False):
    from torch_geometric.loader import DataLoader
    return DataLoader([data_list[i] for i in idx], batch_size=batch_size, shuffle=shuffle)


def train_gat(samples, labels, target_fpr=OP.TARGET_FPR_TOTAL, seed=0, **hp) -> dict:
    import torch
    from sklearn.metrics import roc_auc_score
    hp = dict(HPARAMS, **hp)
    torch.manual_seed(seed); np.random.seed(seed)
    S = _labelled(samples, labels)
    if not S:
        raise ValueError("no labelled samples")
    shas = [s["sha256"] for s in S]
    y = np.array([1 if s["label"] == "dropper" else 0 for s in S])
    orig = np.array([s["label"] for s in S])
    fam_map = {s["sha256"]: s["family"] for s in S}
    fit_sha, val_sha = OP.family_disjoint_val(shas, fam_map, seed=seed)
    by = {s: i for i, s in enumerate(shas)}
    fit = np.array([by[s] for s in fit_sha]); val = np.array([by[s] for s in val_sha])
    if len(np.unique(y[fit])) < 2 or len(np.unique(y[val])) < 2:
        raise ValueError("fit and calibration parts must each contain both classes")

    vocab = graphs.build_vocab(S, fit)
    label_map = graphs.default_label_map(binary=True)
    data_list, _ = graphs.make_pyg_dataset(S, vocab, label_map)
    num_apis = max(vocab.values()) if vocab else 1
    pos = max(1, int((y[fit] == 1).sum())); neg = int((y[fit] == 0).sum())
    class_w = torch.tensor([1.0, max(1.0, neg / pos)], dtype=torch.float)
    model = _make_model("gat", num_apis, 2, "cpu", hp["heads"], hp["hidden"], hp["dropout"])
    model = _train_one(model, _loader(data_list, fit, hp["batch_size"], shuffle=True),
                       _loader(data_list, val, hp["batch_size"]), "cpu",
                       hp["epochs"], hp["lr"], class_w, patience=hp["patience"])
    _yv, _pv, vs = _predict(model, _loader(data_list, val, hp["batch_size"]), "cpu")
    thr = float(OP.threshold_at_fpr(vs, orig[val], target_fpr))
    return {"kind": "gat", "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "vocab": vocab, "num_apis": num_apis, "hparams": hp, "threshold": thr,
            "target_fpr": float(target_fpr), "achieved": OP.achieved_fpr(vs, orig[val], thr),
            "val_auc": round(float(roc_auc_score(y[val], vs)), 4),
            "n_fit": int(len(fit)), "n_val": int(len(val)), "seed": int(seed),
            "created": now_iso(), "version": 1}


def _model(m):
    net = _make_model("gat", m["num_apis"], 2, "cpu", m["hparams"]["heads"],
                      m["hparams"]["hidden"], m["hparams"]["dropout"])
    net.load_state_dict(m["state_dict"]); net.eval()
    return net


def score(m, sample) -> float:
    import torch
    from torch_geometric.data import Data, Batch
    x, api_idx, edge_index, edge_attr = graphs.sample_to_graph(sample, m["vocab"])
    d = Data(x=torch.from_numpy(x), edge_index=torch.from_numpy(edge_index),
             edge_attr=torch.from_numpy(edge_attr))
    d.api_idx = torch.from_numpy(api_idx)
    batch = Batch.from_data_list([d])
    with torch.no_grad():
        logits = _model(m)(batch)
        return float(torch.softmax(logits, dim=1)[0, 1])


def decide(m, sample) -> dict:
    if sample.get("trace_len", 0) == 0:
        return {"decision": ABSTAIN, "score": None, "reason": "empty trace"}
    s = score(m, sample)
    return {"decision": int(s >= m["threshold"]), "score": round(s, 6), "threshold": m["threshold"]}
