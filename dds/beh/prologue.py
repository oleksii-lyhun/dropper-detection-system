"""Оператор початкового фрагмента: перші K викликів послідовності."""
from __future__ import annotations

import numpy as np

BUDGETS = (16, 32, 64, 128, 256)     # сітка бюджетів K методу раннього виявлення


def prefix(api, k: int) -> np.ndarray:
    """Перші ``k`` елементів послідовності кодів викликів (уся послідовність, якщо коротша)."""
    a = np.asarray(api)
    return a[: int(k)]
