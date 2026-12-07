"""Графова модель з увагою над орієнтованим графом викликів (пакет dropper_gat).

Навчання повторює рецепт заморожених дослідів початкового набору
(``dropper_gat.train_gnn``): словник імен викликів лише за навчальною
частиною, 17 ознак вузла і 4 ознаки ребра, два шари уваги (8 голів, 64
приховані), зважена перехресна ентропія, Adam з l2-регуляризацією. Відмінність
одна: рання зупинка — за ROC-AUC на налаштувальній частині, а не за F1 при
порозі 0,5, бо поріг системи калібрується окремо й F1 при 0,5 для цієї моделі
вироджена. Як і для інших оцінювачів, поріг рішення калібрується на
налаштувальній частині без спільних груп споріднених реалізацій за обмеженням
частки хибнопозитивних рішень.

У канонічних дослідах початкового набору (``results/gat_vs_rf_2004``) середній
ROC-AUC графової моделі за 25 розбиттями — 0,67, нижче за частотний опорний
класифікатор; це зафіксований у дисертації результат, і модель включено до
системи як засіб порівняння, а не як основний оцінювач.
"""
from __future__ import annotations

import numpy as np

from src.common import operating_point as OP
from dropper_gat import graphs
from dropper_gat.train_gnn import _make_model, _predict
from dds.common import ABSTAIN, now_iso

HPARAMS = dict(hidden=64, heads=8, dropout=0.4, lr=1e-3, epochs=100, patience=15, batch_size=32,
               min_epochs=10)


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
    model, curve = _fit_auc_stop(model, _loader(data_list, fit, hp["batch_size"], shuffle=True),
                                 _loader(data_list, val, hp["batch_size"]), class_w, hp)
    _yv, _pv, vs = _predict(model, _loader(data_list, val, hp["batch_size"]), "cpu")
    thr = float(OP.threshold_at_fpr(vs, orig[val], target_fpr))
    return {"kind": "gat", "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "vocab": vocab, "num_apis": num_apis, "hparams": hp, "threshold": thr,
            "val_curve": curve, "epochs_run": len(curve),
            "target_fpr": float(target_fpr), "achieved": OP.achieved_fpr(vs, orig[val], thr),
            "val_auc": round(float(roc_auc_score(y[val], vs)), 4),
            "n_fit": int(len(fit)), "n_val": int(len(val)), "seed": int(seed),
            "created": now_iso(), "version": 1}


def _fit_auc_stop(model, loader_tr, loader_val, class_w, hp):
    """Навчання з ранньою зупинкою за ROC-AUC на налаштувальній частині."""
    import sys
    import torch
    from sklearn.metrics import roc_auc_score
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=5e-4)
    lossf = torch.nn.CrossEntropyLoss(weight=class_w)
    best, best_state, bad, curve = -1.0, None, 0, []
    for ep in range(hp["epochs"]):
        model.train()
        for batch in loader_tr:
            opt.zero_grad()
            loss = lossf(model(batch), batch.y.view(-1))
            loss.backward(); opt.step()
        yv, _pv, sv = _predict(model, loader_val, "cpu")
        auc = float(roc_auc_score(yv, sv)) if len(np.unique(yv)) == 2 else 0.5
        curve.append(round(auc, 4))
        print(f"[gat] epoch {ep + 1} val AUC {auc:.3f}", file=sys.stderr, flush=True)
        if auc > best:
            best, bad = auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if ep + 1 >= hp["min_epochs"] and bad >= hp["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, curve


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
