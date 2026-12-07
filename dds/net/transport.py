"""Обмін між обчислювальними вузлами як окремими процесами: HTTP/JSON.

Кожний вузол (``dds node serve``) тримає власний оцінювач, навчений на своїй
частці розмічених даних, і за запитом повертає оцінку або утримання для
надісланої послідовності, віддає свою бібліотеку правил і перевіряє одержану
бібліотеку на власних розмічених даних. Координатор (``dds net coordinate``)
тримає стан довіри до вузлів (Beta-модель, як у ``trustnet.Node``), оновлює
її за прихованими контрольними програмами, відсторонює вузли з низькою
довірою і зважує оцінки для нової програми. Самі програми між вузлами не
передаються — лише послідовності кодів викликів, оцінки та правила.

Поділ даних між вузлами детермінований (``partition``): виклики ``node train``
для різних ``--node-id`` з однаковими зерном, кількістю вузлів і сценарієм
дають частки одного й того самого поділу, а ``node decoys`` — ті самі
приховані контрольні програми, що відокремлені від усіх часток.
"""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from src.common import operating_point as OP
from src.method_b_trustnet import trustnet as T
from src.method_b_trustnet.run import build_features
from dds.common import ABSTAIN, labelled_streams, now_iso
from dds.net.exchange import features_for_codes, validate_received

TAU_MIN, EVICT_MARGIN = T.TAU_MIN, T.EVICT_MARGIN


# ----------------------------------------------------------------- поділ даних
def partition(tok, labels, n_nodes: int, scenario: str, n_decoys: int, seed: int):
    """-> dict(shas, y, orig, fam, X, fit, val, decoys, shards). Детерміновано за зерном."""
    shas, y, orig, fam = labelled_streams(tok, labels)
    fam_map = dict(zip(shas, fam))
    fit_sha, val_sha = OP.family_disjoint_val(shas, fam_map, seed=seed)
    by = {s: i for i, s in enumerate(shas)}
    fit = np.array([by[s] for s in fit_sha]); val = np.array([by[s] for s in val_sha])
    rng = np.random.default_rng(seed)
    families = np.asarray(fam)
    n_decoys = min(int(n_decoys), max(1, len(fit) // 10))
    decoys = rng.choice(fit, size=n_decoys, replace=False)
    fit = np.setdiff1d(fit, decoys)
    shards = T.make_shards(fit, families, n_nodes, scenario, rng)
    return {"shas": shas, "y": y, "orig": orig, "fam": families, "fit": fit, "val": val,
            "decoys": decoys, "shards": shards, "tok": tok}


def train_node(tok, labels, node_id: int, n_nodes: int, scenario: str = "random",
               n_decoys: int = 40, alpha_eta: float = 0.05, seed: int = 0, rules=None) -> dict:
    """Навчити один вузол на своїй частці; зберегти його розмічені потоки для перевірки правил."""
    p = partition(tok, labels, n_nodes, scenario, n_decoys, seed)
    X = build_features(tok, p["shas"])
    sh = p["shards"][node_id]
    nd = T.Node(node_id, sh, {p["fam"][j] for j in sh}, alpha_eta=alpha_eta)
    nd.fit(X, p["y"], seed=seed * 1000 + node_id)
    own = {p["shas"][j]: {"cat": tok["samples"][p["shas"][j]]["cat"],
                          "pred": tok["samples"][p["shas"][j]]["pred"]} for j in sh}
    own_labels = [{"sha256": p["shas"][j], "label": p["orig"][j], "family": p["fam"][j]} for j in sh]
    return {"kind": "node", "node_id": int(node_id), "n_nodes": int(n_nodes), "scenario": scenario,
            "seed": int(seed), "node": nd, "api_vocab": {n: i for i, n in enumerate(tok["api_vocab"])},
            "n_api": len(tok["api_vocab"]), "shard_size": int(len(sh)),
            "own_streams": own, "own_labels": own_labels, "rules": rules,
            "created": now_iso(), "version": 1}


def make_decoys(tok, labels, n_nodes: int, scenario: str = "random", n_decoys: int = 40,
                seed: int = 0) -> dict:
    """Приховані контрольні програми того самого поділу (мітки відомі лише координатору)."""
    p = partition(tok, labels, n_nodes, scenario, n_decoys, seed)
    items = [{"sha256": p["shas"][j], "y": int(p["y"][j]), "orig": str(p["orig"][j]),
              "api_names": [tok["api_vocab"][c] for c in tok["samples"][p["shas"][j]]["api"]]}
             for j in p["decoys"]]
    return {"kind": "decoys", "items": items, "seed": int(seed), "n_nodes": int(n_nodes),
            "scenario": scenario, "created": now_iso()}


# ----------------------------------------------------------------- вузол: сервер
def node_vote(state, api_names) -> dict:
    nd = state["node"]
    codes = np.array([state["api_vocab"].get(n, -1) for n in api_names], dtype=np.int64)
    X = features_for_codes(state, codes)
    p, abst = nd.vote(X)
    if abst[0] or np.isnan(p[0]):
        return {"score": None, "abstain": True}
    return {"score": float(p[0]), "abstain": False}


def node_validate(state, received: dict, **policy) -> dict:
    """Перевірити одержану бібліотеку на власних розмічених потоках вузла."""
    import pandas as pd
    tok = {"samples": state["own_streams"], "api_vocab": []}
    labels = pd.DataFrame(state["own_labels"])
    return validate_received(received, tok, labels, **policy)


class _Handler(BaseHTTPRequestHandler):
    state: dict = {}

    def log_message(self, *a):          # тихо
        pass

    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        st = self.state
        if self.path == "/info":
            self._send(200, {"node_id": st["node_id"], "n_nodes": st["n_nodes"],
                             "scenario": st["scenario"], "shard_size": st["shard_size"],
                             "has_rules": st.get("rules") is not None,
                             "trained": st["node"].clf is not None})
        elif self.path == "/rules":
            self._send(200 if st.get("rules") else 404, st.get("rules") or {"error": "no rules"})
        else:
            self._send(404, {"error": "unknown path"})

    def do_POST(self):
        st = self.state
        try:
            body = self._read()
            if self.path == "/vote":
                self._send(200, node_vote(st, body.get("api_names") or []))
            elif self.path == "/rules":
                policy = body.get("policy") or {}
                self._send(200, node_validate(st, body["library"], **policy))
            else:
                self._send(404, {"error": "unknown path"})
        except Exception as e:  # noqa: BLE001
            self._send(500, {"error": f"{type(e).__name__}: {e}"})


def serve(state: dict, host: str = "127.0.0.1", port: int = 8001, background: bool = False):
    handler = type("NodeHandler", (_Handler,), {"state": state})
    srv = ThreadingHTTPServer((host, port), handler)
    if background:
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        return srv
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return srv


# ----------------------------------------------------------------- координатор
def _call(url: str, path: str, payload=None, timeout: float = 60.0):
    req = urllib.request.Request(url.rstrip("/") + path,
                                 data=None if payload is None else json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"},
                                 method="GET" if payload is None else "POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class Coordinator:
    """Стан довіри до вузлів і зважене об'єднання їхніх оцінок."""

    def __init__(self, peers: list[str], tau_min: float = TAU_MIN, margin: float = EVICT_MARGIN):
        self.peers = list(peers)
        self.alpha = np.ones(len(peers)); self.beta = np.ones(len(peers))
        self.evicted = np.zeros(len(peers), dtype=bool)
        self.unreachable = np.zeros(len(peers), dtype=bool)
        self.tau_min, self.margin = tau_min, margin
        self.threshold = 0.5

    @property
    def tau(self):
        return self.alpha / (self.alpha + self.beta)

    def votes(self, api_names):
        out = []
        for i, url in enumerate(self.peers):
            try:
                v = _call(url, "/vote", {"api_names": list(api_names)})
                out.append(None if v.get("abstain") else float(v["score"]))
                self.unreachable[i] = False
            except (urllib.error.URLError, OSError, ValueError, KeyError):
                out.append(None); self.unreachable[i] = True
        return out

    def probe(self, decoys: dict) -> dict:
        """Оновити довіру за контрольними програмами; утримання довіри не змінює."""
        n_voted = np.zeros(len(self.peers), dtype=int)
        for d in decoys["items"]:
            for i, s in enumerate(self.votes(d["api_names"])):
                if s is None:
                    continue
                n_voted[i] += 1
                if int(s >= 0.5) == int(d["y"]):
                    self.alpha[i] += 1
                else:
                    self.beta[i] += 1
        taus = self.tau; med = float(np.median(taus))
        self.evicted = (taus < self.tau_min) & (taus < med - self.margin)
        return {"trust": [round(float(t), 4) for t in taus], "evicted": self.evicted.tolist(),
                "unreachable": self.unreachable.tolist(), "n_voted": n_voted.tolist(),
                "n_decoys": len(decoys["items"])}

    def calibrate(self, decoys: dict, target_fpr: float = OP.TARGET_FPR_TOTAL) -> float:
        """Поріг об'єднаної оцінки за обмеженням частки хибнопозитивних на контрольних програмах."""
        sc, orig = [], []
        for d in decoys["items"]:
            s, _unknown = self.aggregate(d["api_names"])
            sc.append(0.0 if s is None else s); orig.append(d["orig"])
        self.threshold = float(OP.threshold_at_fpr(np.asarray(sc), np.asarray(orig), target_fpr))
        return self.threshold

    def aggregate(self, api_names):
        v = self.votes(api_names)
        num = den = 0.0
        for i, s in enumerate(v):
            if s is None or self.evicted[i]:
                continue
            num += self.tau[i] * s; den += self.tau[i]
        if den == 0:
            return None, True
        return num / den, False

    def decide(self, api_names) -> dict:
        s, unknown = self.aggregate(api_names)
        if unknown:
            return {"decision": ABSTAIN, "score": None, "reason": "every reachable node abstained"}
        return {"decision": int(s >= self.threshold), "score": round(float(s), 6),
                "threshold": self.threshold}

    def pull_rules(self, peer_index: int):
        return _call(self.peers[peer_index], "/rules")

    def state(self) -> dict:
        return {"peers": self.peers, "trust": [round(float(t), 4) for t in self.tau],
                "evicted": self.evicted.tolist(), "unreachable": self.unreachable.tolist(),
                "threshold": self.threshold}
