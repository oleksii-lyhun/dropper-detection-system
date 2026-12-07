"""Орієнтований граф викликів для графової моделі (обгортка над dropper_gat.graphs)."""
from __future__ import annotations

from dropper_gat.graphs import build_vocab, sample_to_graph, make_pyg_dataset  # noqa: F401
from dropper_gat.parse_reports import parse_report


def sample_from_report(path: str, label: str = "unknown") -> dict:
    """Звіт CAPEv2 -> зразок у форматі пакета dropper_gat (процеси з розширеними записами)."""
    return {"sha256": __import__("os").path.basename(path)[:-5],
            "label": label, "processes": parse_report(path)}
