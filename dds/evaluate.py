"""Оцінювальний протокол дисертації: виклик канонічних сценаріїв розділу 4.

Команда ``dds evaluate <серія> -- <аргументи>`` передає аргументи сценарію
відповідного методу без змін. Серії працюють зі знімком даних, обраним
змінною середовища SNAPSHOT (``src.common.snapshot``), і записують результати
у ``runs/repair/<метод>/<run_id>/``.
"""
from __future__ import annotations

SERIES = {
    "early": ("src.method_e_early.run", "раннє виявлення за початковим фрагментом (таблиці 4.x, В.1, В.3, В.4)"),
    "rules": ("src.method_a_seqrules.run", "метод формування правил (В.2, В.5)"),
    "trust": ("src.method_b_trustnet.run", "зважування оцінок вузлів за довірою (В.6, В.7)"),
    "rule-exchange": ("src.method_b_trustnet.run_r3", "обмін бібліотеками правил між вузлами (В.8)"),
    "trust-criteria": ("src.method_b_trustnet.criteria", "критерії серії довіри"),
    "probes": ("src.method_b_trustnet.probes", "кількість контрольних програм до відсторонення"),
}


def run(series: str, argv: list[str]) -> None:
    import importlib
    if series not in SERIES:
        raise SystemExit(f"unknown series {series!r}; known: {', '.join(SERIES)}")
    mod = importlib.import_module(SERIES[series][0])
    mod.main(argv)
