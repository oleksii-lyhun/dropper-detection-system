"""Унормування шляхів і розпізнавання PE-вмісту в аргументах викликів.

``norm_path`` зводить шлях до канонічного вигляду і визначає каталог
(TEMP, APPDATA, SYSTEM, PROGRAMDATA, PROGRAMFILES, WINDIR, USERPROFILE,
OTHER), розширення та вид імені (літеральне, шістнадцяткове, тимчасове,
«випадкове»). ``buffer_is_pe`` перевіряє, чи буфер запису починається з
заголовка MZ і містить сигнатуру PE за зсувом e_lfanew.
"""
from __future__ import annotations

import re

RUNDLL = re.compile(r",#\d+\s*$")
HEXNAME = re.compile(r"^[0-9a-f]{8,}$")
TMPNAME = re.compile(r"^tmp[0-9a-f]{3,}$", re.I)
ENVMAP = [
    (re.compile(r"^.*?\\appdata\\local\\temp\\", re.I), "%TEMP%\\", "TEMP"),
    (re.compile(r"^.*?\\appdata\\roaming\\", re.I), "%APPDATA%\\", "APPDATA"),
    (re.compile(r"^.*?\\(system32|syswow64)\\", re.I), "%SYSTEM%\\", "SYSTEM"),
    (re.compile(r"^.*?\\programdata\\", re.I), "%PROGRAMDATA%\\", "PROGRAMDATA"),
    (re.compile(r"^.*?\\program files( \(x86\))?\\", re.I), "%PROGRAMFILES%\\", "PROGRAMFILES"),
    (re.compile(r"^.*?\\windows\\", re.I), "%WINDIR%\\", "WINDIR"),
    (re.compile(r"^.*?\\users\\[^\\]+\\", re.I), "%USERPROFILE%\\", "USERPROFILE"),
]


def _entropy_ish(stem: str) -> bool:
    """Груба ознака «випадкового» стему: багато цифр або висока різноманітність символів."""
    if len(stem) < 6:
        return False
    digits = sum(c.isdigit() for c in stem)
    if digits >= max(4, len(stem) // 3):
        return True
    uniq = len(set(stem)) / len(stem)
    return len(stem) >= 10 and uniq > 0.72 and digits >= 2


def norm_path(raw):
    """-> (canon_path, dir_token, ext, name_kind)."""
    p = (raw or "").strip().strip('"').replace("\\\\", "\\").replace("/", "\\")
    p = RUNDLL.sub("", p).strip().strip('"')
    p = p.lower()
    if p.startswith("\\??\\"):
        p = p[4:]
    dir_token = "OTHER"
    for rx, repl, tok in ENVMAP:
        if rx.match(p):
            # lambda, а не рядок: заміна закінчується на `\`, і re.sub тлумачив би його як escape
            p = rx.sub(lambda _m, r=repl.lower(): r, p, count=1)
            dir_token = tok
            break
    head, _, base = p.rpartition("\\")
    stem, dot, ext = base.rpartition(".")
    if not dot:
        stem, ext = base, ""
    if HEXNAME.match(stem):
        kind, stem = "HEX", "RANDHEX"
    elif TMPNAME.match(stem):
        kind, stem = "TMP", "TMP"
    elif _entropy_ish(stem):
        kind, stem = "RANDISH", "RANDISH"
    else:
        kind = "LITERAL"
    canon = (f"{head}\\{stem}" if head else stem) + (f".{ext}" if ext else "")
    return canon, dir_token, ext, kind


def _debuf(s: str, limit: int = 4096) -> bytes:
    """Екранований рядок буфера -> bytes (перші `limit` байтів)."""
    out = bytearray()
    i = 0
    s = s[: limit * 4]
    while i < len(s) and len(out) < limit:
        if s[i] == "\\" and i + 1 < len(s):
            n = s[i + 1]
            if n == "x" and i + 3 < len(s):
                try:
                    out.append(int(s[i + 2: i + 4], 16)); i += 4; continue
                except ValueError:
                    pass
            mapped = {"n": 10, "r": 13, "t": 9, "0": 0, "\\": 92}.get(n)
            if mapped is not None:
                out.append(mapped); i += 2; continue
        out.append(ord(s[i]) & 0xFF); i += 1
    return bytes(out)


def buffer_is_pe(buf_str) -> str:
    """-> 'pe_full' | 'mz_only' | 'none'."""
    if not buf_str or not buf_str.startswith("MZ"):
        return "none"
    b = _debuf(buf_str)
    if len(b) < 0x40:
        return "mz_only"
    lfanew = int.from_bytes(b[0x3C:0x40], "little")
    if 0 < lfanew <= len(b) - 4 and b[lfanew: lfanew + 4] == b"PE\x00\x00":
        return "pe_full"
    return "mz_only"
