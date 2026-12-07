"""Журнал подій одного виконання за звітом пісочниці CAPEv2.

Підсистема спостереження не виконує програми сама: виконання відбувається в
ізольованому середовищі CAPEv2, а сюди надходить його звіт. Функція ``journal``
відтворює відображення obs: звіт -> упорядкована послідовність записів
(процеси в порядку появи у звіті, виклики в порядку виконання в межах
процесу). Той самий порядок використовують усі засоби побудови подань, тому
довжина журналу збігається з ``trace_len`` у переліках корпусу.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

from dropper_gat.parse_reports import _arglist, _proc_ids, _processes


@dataclass(frozen=True)
class Record:
    """Один запис події: ім'я виклику, категорія журналу, аргументи, процес."""
    api: str
    category: str
    args: tuple          # кортежі (name, pretty_value, value)
    pid: int
    ppid: int
    ret: str


def load_report(path: str) -> dict:
    """Прочитати звіт CAPEv2 (JSON) з диска."""
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        return json.load(fh)


def journal(report: dict) -> list[Record]:
    """Звіт -> упорядкований журнал записів J(ξ)."""
    out: list[Record] = []
    for proc in _processes(report):
        pid, ppid = _proc_ids(proc)
        for c in proc.get("calls") or proc.get("api_calls") or []:
            if not isinstance(c, dict):
                continue
            api = str(c.get("api") or c.get("name") or "")
            if not api:
                continue
            out.append(Record(api=api,
                              category=str(c.get("category") or ""),
                              args=tuple(_arglist(c)),
                              pid=pid, ppid=ppid,
                              ret=str(c.get("return", c.get("return_value", "")))))
    return out


def journal_from_file(path: str) -> list[Record]:
    return journal(load_report(path))


def sha_of(path: str) -> str:
    """Ім'я звіту = SHA-256 зразка (без розширення)."""
    base = os.path.basename(path)
    return base[:-5] if base.endswith(".json") else base


def submit(argv: list[str]) -> None:
    """Подати зразки на виконання в CAPEv2 (обгортка над dropper_gat.submit_cape).

    Адреса й ключ доступу беруться лише зі змінних середовища CAPE_URL і
    CAPE_API_TOKEN або з аргументів; у коді їх немає.
    """
    from dropper_gat.submit_cape import main
    main(argv)
