"""Консольний інтерфейс системи виявлення дроперів.

Режим навчання (рисунок 2.5): represent [--graphs] -> train early|full|gat|rules|nodes.
Режим застосування: observe -> detect (правила -> каскад -> оцінювачі; мережа вузлів),
stream (раннє рішення на K-му виклику з потоку подій).
Розподілений режим: node train|decoys|serve|validate, coordinate (довіра, зважені оцінки).
Обмін: exchange (перевірка одержаних правил). Оцінювальний протокол: evaluate.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from dds import __version__  # noqa: E402
from dds.common import dump_json, load_artifact, read_labels, save_artifact  # noqa: E402


def _progress_to_stderr():
    """Рядки прогресу з коду методів ідуть у stderr; stdout лишається для JSON-відповіді."""
    return contextlib.redirect_stdout(sys.stderr)


def _tokens_and_labels(a):
    from dds.beh.tokens import load
    if not getattr(a, "tokens", None) or not getattr(a, "labels", None):
        raise SystemExit("потрібні --tokens і --labels")
    return load(a.tokens), read_labels(a.labels, getattr(a, "meta", None))


def cmd_observe(a):
    from dds import mon
    rep = mon.load_report(a.report)
    J = mon.journal(rep)
    print(f"{mon.observe.sha_of(a.report)}: {len(J)} records, "
          f"{len({r.pid for r in J})} processes")
    for r in J[: a.head]:
        args = "; ".join(f"{n}={(pv or v)[:60]}" for n, pv, v in r.args[:3])
        print(f"  {r.pid:>6} {r.api:<32} {r.category:<12} {args}")
    if a.journal:
        with open(a.journal, "w", encoding="utf-8") as fh:
            for r in J:
                fh.write(json.dumps({"pid": r.pid, "ppid": r.ppid, "api": r.api,
                                     "category": r.category, "ret": r.ret,
                                     "args": [list(x) for x in r.args]}, ensure_ascii=False) + "\n")
        print(f"journal -> {a.journal}")


def cmd_submit(a):
    from dds import mon
    mon.submit(a.rest)


def cmd_represent(a):
    from dds.beh import tokens as T
    if a.verify:
        sys.exit(0 if T.verify(a.out, a.verify) else 1)
    if not a.report_dirs:
        raise SystemExit("represent: потрібен принаймні один каталог звітів")
    if a.graphs:
        if not a.labels:
            raise SystemExit("represent --graphs: потрібна розмітка --labels")
        from dds.beh.graph import build_samples
        build_samples(a.report_dirs, read_labels(a.labels, a.meta), a.out, a.jobs)
        return
    T.build(a.report_dirs, a.out, a.jobs, a.limit)


def cmd_train(a):
    with _progress_to_stderr():
        info = _train(a)
    print(dump_json(info, None))


def _train(a):
    if a.what == "gat":
        from dds.beh.graph import load_samples
        from dds.cls.gat import train_gat
        if not a.samples:
            raise SystemExit("train gat: потрібен --samples (вихід `represent --graphs`)")
        labels = read_labels(a.labels, a.meta)
        hp = {k: getattr(a, k) for k in ("epochs", "patience", "hidden", "heads", "dropout", "lr")
              if getattr(a, k) is not None}
        m = train_gat(load_samples(a.samples), labels, a.target_fpr, a.seed, **hp)
        info = {k: m[k] for k in ("kind", "threshold", "val_auc", "achieved", "n_fit", "n_val", "hparams")}
        save_artifact(m, a.out)
        info["out"] = a.out
        return info
    tok, labels = _tokens_and_labels(a)
    if a.what == "early":
        from dds.cls import train_early
        m = train_early(tok, labels, a.K, a.target_fpr, a.seed)
        info = {k: m[k] for k in ("kind", "K", "threshold", "val_auc", "val_curve", "achieved", "n_fit", "n_val")}
    elif a.what == "full":
        from dds.cls import train_full
        m = train_full(tok, labels, a.target_fpr, a.seed)
        info = {k: m[k] for k in ("kind", "threshold", "val_auc", "achieved", "n_fit", "n_val")}
    elif a.what == "rules":
        from dds.pat import export_json, mine_library
        params = {k: getattr(a, k) for k in ("min_support", "kappa_b", "kappa_m", "min_families",
                                             "library_max", "max_gap", "occ_cap", "mine_timeout_s")
                  if getattr(a, k) is not None}
        m = mine_library(tok, labels, a.target_fpr, a.seed, a.collapse_repeats, **params)
        info = {"kind": "rules", "n_rules": len(m["rules"]), "theta": m["theta"],
                "val_auc": m["val_auc"], "diagnostics": m["diagnostics"]}
        if a.export:
            dump_json(export_json(m), a.export)
            info["export"] = a.export
    else:
        from dds.net import simulate_nodes
        m = simulate_nodes(tok, labels, a.n_nodes, a.scenario, a.k_comp, a.alpha_eta,
                           a.n_decoys, a.target_fpr, a.seed)
        info = {k: m[k] for k in ("kind", "scenario", "threshold", "trust", "evicted",
                                  "compromised", "shard_sizes", "n_decoys")}
    save_artifact(m, a.out)
    info["out"] = a.out
    return info


def cmd_detect(a):
    with _progress_to_stderr():
        out = _detect(a)
    print(dump_json(out, None))


def _detect(a):
    import numpy as np
    from dds import mon
    from dds.beh import tokens as T
    rep = mon.load_report(a.report)
    inv, api, cat, pred = T.extract_token_stream(rep)
    out = {"report": mon.observe.sha_of(a.report), "n_calls": int(len(api))}
    rules_res = None
    if a.rules:
        from dds.pat import apply_library
        lib = load_artifact(a.rules)
        rules_res = apply_library(lib, cat, pred)
        out["rules"] = rules_res
    deep = None
    if a.full:
        from dds.cls import codes_for_stream, decide
        full = load_artifact(a.full)
        deep = lambda: decide(full, codes_for_stream(full, inv, api), final=True)  # noqa: E731
    if rules_res is not None and deep is not None:
        from dds.pat import cascade
        out["cascade"] = cascade(rules_res, a.delta, deep)
    elif deep is not None:
        out["full"] = deep()
    if a.early:
        from dds.cls import codes_for_stream, decide
        m = load_artifact(a.early)
        out["early"] = decide(m, codes_for_stream(m, inv, api), final=a.final)
    if a.gat:
        from dds.beh.graph import sample_from_report
        from dds.cls.gat import decide as gat_decide
        out["gat"] = gat_decide(load_artifact(a.gat), sample_from_report(a.report))
    if a.nodes:
        from dds.cls import codes_for_stream
        from dds.net.exchange import decide as net_decide
        st = load_artifact(a.nodes)
        codes = np.array([st["api_vocab"].get(n, -1) for n in inv])[api] if len(api) else np.zeros(0, int)
        out["nodes"] = net_decide(st, codes)
    # підсумкове рішення за порядком рисунка 2.5: каскад -> правила -> ранній оцінювач -> мережа
    for key in ("cascade", "rules", "full", "early", "gat", "nodes"):
        if key in out:
            out["decision"] = out[key]["decision"]
            out["decided_by"] = key
            break
    if "decision" not in out:
        raise SystemExit("detect: задайте принаймні один артефакт (--early/--rules/--full/--nodes)")
    return out


def cmd_exchange(a):
    from dds.net import validate_received
    tok, labels = _tokens_and_labels(a)
    with open(a.received, encoding="utf-8") as fh:
        received = json.load(fh)
    with _progress_to_stderr():
        res = validate_received(received, tok, labels, kappa_b_min=a.kappa_b, kappa_m_min=a.kappa_m,
                                delta_kappa=a.delta_kappa, alpha_kappa=a.alpha_kappa,
                                min_benign=a.min_benign, min_other_malware=a.min_other_malware)
    print(dump_json(res, a.out))


def cmd_stream(a):
    from dds.stream import read_events, run_stream
    early = load_artifact(a.early) if a.early else None
    rules = load_artifact(a.rules) if a.rules else None
    full = load_artifact(a.full) if a.full else None
    if not (early or rules or full):
        raise SystemExit("stream: задайте принаймні один артефакт (--early/--rules/--full)")
    fh = sys.stdin if a.events == "-" else open(a.events, encoding="utf-8")
    with _progress_to_stderr():
        run_stream(read_events(fh), early, rules, full, a.delta, stop_at_k=not a.cont, out=sys.__stdout__)


def cmd_node(a):
    from dds.net import transport as TR
    if a.action == "serve":
        st = load_artifact(a.state)
        if a.rules:
            with open(a.rules, encoding="utf-8") as fh:
                st["rules"] = json.load(fh)
        print(f"node {st['node_id']} of {st['n_nodes']} ({st['scenario']}, shard {st['shard_size']}) "
              f"listening on http://{a.host}:{a.port}", file=sys.stderr, flush=True)
        TR.serve(st, a.host, a.port)
        return
    if a.action == "validate":
        st = load_artifact(a.state)
        with open(a.received, encoding="utf-8") as fh:
            received = json.load(fh)
        with _progress_to_stderr():
            res = TR.node_validate(st, received)
        print(dump_json(res, a.out))
        return
    tok, labels = _tokens_and_labels(a)
    with _progress_to_stderr():
        if a.action == "train":
            rules = None
            if a.rules:
                with open(a.rules, encoding="utf-8") as fh:
                    rules = json.load(fh)
            st = TR.train_node(tok, labels, a.node_id, a.n_nodes, a.scenario, a.n_decoys,
                               a.alpha_eta, a.seed, rules)
            save_artifact(st, a.out)
            info = {k: st[k] for k in ("kind", "node_id", "n_nodes", "scenario", "shard_size")}
        else:                                           # decoys
            d = TR.make_decoys(tok, labels, a.n_nodes, a.scenario, a.n_decoys, a.seed)
            save_artifact(d, a.out)
            info = {"kind": "decoys", "n": len(d["items"]), "scenario": a.scenario}
    info["out"] = a.out
    print(dump_json(info, None))


def cmd_coordinate(a):
    from dds.net.transport import Coordinator
    from dds import mon
    from dds.beh import tokens as T
    co = Coordinator(a.peers.split(","))
    out = {"peers": co.peers}
    if a.decoys:
        decoys = load_artifact(a.decoys)
        out["probe"] = co.probe(decoys)
        out["threshold"] = co.calibrate(decoys, a.target_fpr)
    else:
        co.threshold = a.threshold
    if a.pull_rules is not None:
        out["pulled_rules"] = co.pull_rules(a.pull_rules)
        if a.rules_out:
            dump_json(out["pulled_rules"], a.rules_out)
    if a.report:
        inv, api, _cat, _pred = T.extract_token_stream(mon.load_report(a.report))
        out["report"] = mon.observe.sha_of(a.report)
        out["n_calls"] = int(len(api))
        out["decision"] = co.decide([inv[i] for i in api])
    out["state"] = co.state()
    print(dump_json(out, None))


def cmd_evaluate(a):
    from dds.evaluate import run
    run(a.series, a.rest)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dds", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"dds {__version__}")
    sp = p.add_subparsers(dest="cmd", required=True)

    s = sp.add_parser("observe", help="M_mon: журнал записів подій за звітом CAPEv2")
    s.add_argument("report"); s.add_argument("--head", type=int, default=10)
    s.add_argument("--journal", help="записати журнал у JSON Lines")
    s.set_defaults(fn=cmd_observe)

    s = sp.add_parser("submit", help="M_mon: подати зразки у пісочницю CAPEv2 (аргументи dropper_gat.submit_cape)")
    s.add_argument("rest", nargs=argparse.REMAINDER); s.set_defaults(fn=cmd_submit)

    s = sp.add_parser("represent", help="M_beh: потоки токенів зі звітів")
    s.add_argument("report_dirs", nargs="*"); s.add_argument("--out", required=True)
    s.add_argument("--jobs", type=int, default=8); s.add_argument("--limit", type=int)
    s.add_argument("--verify", metavar="META_CSV", help="звірити --out із переліком корпусу")
    s.add_argument("--graphs", action="store_true", help="зразки для графової моделі замість потоків токенів")
    s.add_argument("--labels", help="--graphs: розмітка sha256,label[,family]"); s.add_argument("--meta")
    s.set_defaults(fn=cmd_represent)

    s = sp.add_parser("train", help="режим навчання: early | full | rules | nodes")
    s.add_argument("what", choices=["early", "full", "gat", "rules", "nodes"])
    s.add_argument("--tokens", help="потоки токенів (усі, крім gat)"); s.add_argument("--labels", required=True)
    s.add_argument("--samples", help="gat: зразки з `represent --graphs`")
    for k, t in (("epochs", int), ("patience", int), ("hidden", int), ("heads", int), ("dropout", float), ("lr", float)):
        s.add_argument("--" + k, type=t, default=None, help="gat")
    s.add_argument("--meta", help="перелік корпусу з колонкою family")
    s.add_argument("--out", required=True)
    s.add_argument("--target-fpr", type=float, default=0.10); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--K", type=int, help="early: бюджет K (інакше добирається)")
    for k, t in (("min_support", float), ("kappa_b", float), ("kappa_m", float), ("min_families", int),
                 ("library_max", int), ("max_gap", int), ("occ_cap", int), ("mine_timeout_s", float)):
        s.add_argument("--" + k.replace("_", "-"), type=t, default=None, help="rules")
    s.add_argument("--collapse-repeats", action="store_true", help="rules: стискати повтори токенів")
    s.add_argument("--export", help="rules: записати переносну бібліотеку JSON")
    s.add_argument("--n-nodes", type=int, default=5); s.add_argument("--scenario", default="random",
                                                                     choices=["random", "family", "imbalanced"])
    s.add_argument("--k-comp", type=int, default=0, help="nodes: кількість скомпрометованих вузлів")
    s.add_argument("--alpha-eta", type=float, default=0.05); s.add_argument("--n-decoys", type=int, default=40)
    s.set_defaults(fn=cmd_train)

    s = sp.add_parser("detect", help="режим застосування: рішення для одного звіту")
    s.add_argument("report")
    s.add_argument("--early"); s.add_argument("--rules"); s.add_argument("--full"); s.add_argument("--nodes")
    s.add_argument("--gat", help="графова модель з увагою (train gat)")
    s.add_argument("--delta", type=float, default=0.20, help="ширина зони передавання на поглиблений аналіз")
    s.add_argument("--final", action="store_true", help="спостереження завершено: рішення й за коротшою послідовністю")
    s.set_defaults(fn=cmd_detect)

    s = sp.add_parser("exchange", help="M_net: перевірити одержану бібліотеку правил на власних даних")
    s.add_argument("--received", required=True, help="JSON від `train rules --export`")
    s.add_argument("--tokens", required=True); s.add_argument("--labels", required=True); s.add_argument("--meta")
    s.add_argument("--kappa-b", type=float, default=0.80); s.add_argument("--kappa-m", type=float, default=0.70)
    s.add_argument("--delta-kappa", type=float, default=0.05); s.add_argument("--alpha-kappa", type=float, default=0.05)
    s.add_argument("--min-benign", type=int, default=20); s.add_argument("--min-other-malware", type=int, default=20)
    s.add_argument("--out"); s.set_defaults(fn=cmd_exchange)

    s = sp.add_parser("stream", help="потокове раннє рішення з подій JSON Lines (файл або - для stdin)")
    s.add_argument("events"); s.add_argument("--early"); s.add_argument("--rules"); s.add_argument("--full")
    s.add_argument("--delta", type=float, default=0.20)
    s.add_argument("--continue", dest="cont", action="store_true",
                   help="не зупинятись на K-му виклику, дочитати потік і дати підсумкове рішення")
    s.set_defaults(fn=cmd_stream)

    s = sp.add_parser("node", help="обчислювальний вузол як окремий процес: train | decoys | serve | validate")
    s.add_argument("action", choices=["train", "decoys", "serve", "validate"])
    s.add_argument("--tokens"); s.add_argument("--labels"); s.add_argument("--meta")
    s.add_argument("--out"); s.add_argument("--state", help="serve/validate: артефакт вузла")
    s.add_argument("--node-id", type=int, default=0); s.add_argument("--n-nodes", type=int, default=5)
    s.add_argument("--scenario", default="random", choices=["random", "family", "imbalanced"])
    s.add_argument("--n-decoys", type=int, default=40); s.add_argument("--alpha-eta", type=float, default=0.05)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--rules", help="train/serve: переносна бібліотека JSON, яку вузол віддає іншим")
    s.add_argument("--received", help="validate: одержана бібліотека JSON")
    s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8001)
    s.set_defaults(fn=cmd_node)

    s = sp.add_parser("coordinate", help="координатор: довіра за контрольними програмами, зважене рішення")
    s.add_argument("--peers", required=True, help="адреси вузлів через кому, напр. http://127.0.0.1:8001,...")
    s.add_argument("--decoys", help="артефакт `node decoys`; оновлює довіру й калібрує поріг")
    s.add_argument("--target-fpr", type=float, default=0.10); s.add_argument("--threshold", type=float, default=0.5)
    s.add_argument("--report", help="звіт CAPEv2 для рішення")
    s.add_argument("--pull-rules", type=int, default=None, help="індекс вузла, у якого забрати бібліотеку правил")
    s.add_argument("--rules-out", help="куди записати забрану бібліотеку")
    s.set_defaults(fn=cmd_coordinate)

    s = sp.add_parser("evaluate", help="оцінювальний протокол розділу 4 (SNAPSHOT, run_id)")
    s.add_argument("series", choices=["early", "rules", "trust", "rule-exchange", "trust-criteria", "probes"])
    s.add_argument("rest", nargs=argparse.REMAINDER, help="аргументи сценарію після `--`")
    s.set_defaults(fn=cmd_evaluate)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    if getattr(a, "rest", None) and a.rest[:1] == ["--"]:
        a.rest = a.rest[1:]
    a.fn(a)


if __name__ == "__main__":
    main()
