"""Потоковий режим і транспорт між вузлами на синтетичному корпусі."""
import io
import json
import socket

import numpy as np
import pytest

from dds.cls import train_early
from dds.common import ABSTAIN
from dds.net import transport as TR
from dds.stream import StreamState, run_stream
from tests.synthetic import API, make_corpus


@pytest.fixture(scope="module")
def corpus():
    return make_corpus(n_per_class=50)


def _events(tok, sha):
    s = tok["samples"][sha]
    for a, c in zip(s["api"], s["cat"]):
        yield {"pid": 1, "api": API[int(a)], "category": "", "args": []}


def test_stream_decides_at_k_and_at_end(corpus):
    tok, labels = corpus
    m = train_early(tok, labels, budget=16, seed=0)
    out = io.StringIO()
    run_stream(_events(tok, "dropper_003"), early=m, out=out)
    lines = [json.loads(l) for l in out.getvalue().splitlines()]
    assert lines[0]["event"] == "early" and lines[0]["n_calls"] == 16
    assert lines[0]["decision"] in (0, 1)
    assert lines[-1]["event"] == "final" and lines[-1]["decided_by"] == "early"
    # коротший за K потік: рішення лише в кінці, з позначкою
    out = io.StringIO()
    run_stream(list(_events(tok, "benign_001"))[:5], early=m, out=out)
    fin = json.loads(out.getvalue().splitlines()[-1])
    assert fin["event"] == "final" and "note" in fin["early"]
    st = StreamState()
    st.push({"api": "CreateProcessInternalW", "category": "process",
             "args": [{"name": "CreationFlags", "value": "0x4"}]})
    assert st.pred[0] == __import__("dds.beh.tokens", fromlist=["PRED_IDX"]).PRED_IDX["PROC_CREATE_SUSPENDED"]


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def test_nodes_over_http(corpus):
    tok, labels = corpus
    n_nodes = 3
    states = [TR.train_node(tok, labels, i, n_nodes, "random", n_decoys=15, alpha_eta=0.1, seed=0)
              for i in range(n_nodes)]
    decoys = TR.make_decoys(tok, labels, n_nodes, "random", n_decoys=15, seed=0)
    # контрольні програми не входять до жодної частки
    shard_shas = {s for st in states for s in st["own_streams"]}
    assert not ({d["sha256"] for d in decoys["items"]} & shard_shas)
    assert sum(st["shard_size"] for st in states) + len(decoys["items"]) <= len(labels)
    # один вузол навмисно спотворює оцінки
    states[2]["node"].compromised = True
    servers, peers = [], []
    for st in states:
        port = _free_port()
        servers.append(TR.serve(st, "127.0.0.1", port, background=True))
        peers.append(f"http://127.0.0.1:{port}")
    try:
        co = TR.Coordinator(peers)
        pr = co.probe(decoys)
        assert len(pr["trust"]) == 3 and pr["trust"][2] < min(pr["trust"][:2])
        thr = co.calibrate(decoys)
        assert 0.0 <= thr <= 1.0
        names = [API[int(a)] for a in tok["samples"]["dropper_007"]["api"]]
        d = co.decide(names)
        assert d["decision"] in (0, 1, ABSTAIN)
        # недоступний вузол не ламає рішення
        co2 = TR.Coordinator(peers + ["http://127.0.0.1:1"])
        co2.probe(decoys)
        assert co2.unreachable[-1] and co2.decide(names)["decision"] in (0, 1, ABSTAIN)
        # обмін правилами через вузол
        from dds.pat import export_json, mine_library
        lib = export_json(mine_library(tok, labels, seed=0, min_support=0.3, min_families=2,
                                       library_max=5, mine_timeout_s=60))
        states[0]["rules"] = lib
        pulled = co.pull_rules(0)
        assert pulled["rules"]
        v = TR.node_validate(states[1], pulled, min_benign=5, min_other_malware=5)
        assert v["accepted"] + v["rejected"] + v["deferred"] == len(pulled["rules"])
    finally:
        for s in servers:
            s.shutdown(); s.server_close()
