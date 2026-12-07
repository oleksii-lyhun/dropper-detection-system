"""Наскрізна перевірка режимів навчання й застосування на синтетичному корпусі."""
import numpy as np
import pytest

from dds.cls import codes_for_stream, decide, train_early, train_full
from dds.common import ABSTAIN
from dds.net import simulate_nodes, validate_received
from dds.net.exchange import decide as net_decide
from dds.pat import apply_library, cascade, export_json, mine_library
from tests.synthetic import API, make_corpus


@pytest.fixture(scope="module")
def corpus():
    return make_corpus()


def test_early_model_selects_budget_and_decides(corpus):
    tok, labels = corpus
    m = train_early(tok, labels, seed=0)
    assert m["K"] in (16, 32, 64, 128, 256) and 0.0 <= m["threshold"] <= 1.0
    assert m["val_auc"] > 0.8
    s = tok["samples"]["dropper_000"]
    inv = list(API)
    codes = codes_for_stream(m, inv, s["api"])
    full = decide(m, codes, final=True)
    assert full["decision"] in (0, 1)
    short = decide(m, codes[: m["K"] - 1])
    assert short["decision"] == ABSTAIN
    assert decide(m, codes[: m["K"] - 1], final=True)["decision"] in (0, 1)
    # невідомі імена викликів не ламають рішення
    codes_unknown = codes_for_stream(m, ["NeverSeenApi"], np.zeros(40, dtype=int))
    assert decide(m, codes_unknown, final=True)["decision"] in (0, 1)


def test_rules_library_and_cascade(corpus):
    tok, labels = corpus
    lib = mine_library(tok, labels, seed=0, min_support=0.3, min_families=2,
                       kappa_b=0.8, kappa_m=0.7, library_max=10, mine_timeout_s=60)
    assert lib["rules"], lib["diagnostics"]
    assert all(r["kappa_B"] >= 0.8 and r["kappa_M"] >= 0.7 for r in lib["rules"])
    d = tok["samples"]["dropper_001"]
    res = apply_library(lib, d["cat"], d["pred"])
    assert res["decision"] in (0, 1) and res["fired_rules"]
    exp = export_json(lib)
    assert exp["rules"][0]["text"].count(":") >= 1
    full = train_full(tok, labels, seed=0)
    inv = list(API)
    deep = lambda: decide(full, codes_for_stream(full, inv, d["api"]), final=True)  # noqa: E731
    out = cascade(res, 0.0, deep)
    assert out["stage"] == "rules" and out["decision"] == res["decision"]
    out2 = cascade(res, 1.1, deep)
    assert out2["stage"] == "deep" and out2["decision"] in (0, 1)


def test_nodes_trust_and_received_rules(corpus):
    tok, labels = corpus
    st = simulate_nodes(tok, labels, n_nodes=3, scenario="random", k_comp=1,
                        alpha_eta=0.1, n_decoys=20, seed=0)
    assert len(st["trust"]) == 3 and sum(st["compromised"]) == 1
    assert all(0.0 <= t <= 1.0 for t in st["trust"])
    s = tok["samples"]["benign_002"]
    codes = np.array([st["api_vocab"].get(n, -1) for n in API])[s["api"]]
    r = net_decide(st, codes)
    assert r["decision"] in (0, 1, ABSTAIN)

    lib = mine_library(tok, labels, seed=1, min_support=0.3, min_families=2, library_max=5,
                       mine_timeout_s=60)
    received = export_json(lib)
    v = validate_received(received, tok, labels, min_benign=10, min_other_malware=10)
    assert v["compatible"] and v["accepted"] + v["rejected"] + v["deferred"] == len(received["rules"])
    received["encoding"]["predicates"] = ["X"]
    v2 = validate_received(received, tok, labels)
    assert v2["incompatible"] == len(received["rules"])
