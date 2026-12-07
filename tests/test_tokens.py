import json
import os

from dds import mon
from dds.beh import tokens as T
from dds.beh.paths import buffer_is_pe, norm_path

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.join(os.path.dirname(HERE), "examples")


def test_norm_path_dir_tokens():
    assert norm_path(r"C:\Users\user\AppData\Local\Temp\upd_7f3a.exe")[1] == "TEMP"
    assert norm_path(r"C:\Windows\System32\cmd.exe")[1] == "SYSTEM"
    assert norm_path(r"C:\Users\user\AppData\Roaming\x.dll")[1] == "APPDATA"
    assert norm_path("shell32.dll")[0] == "shell32.dll"


def test_buffer_is_pe():
    assert buffer_is_pe("") == "none"
    assert buffer_is_pe("MZ\\x90\\x00") == "mz_only"
    hdr = "MZ" + "\\x00" * 58 + "\\x40\\x00\\x00\\x00" + "PE\\x00\\x00"
    assert buffer_is_pe(hdr) == "pe_full"


def test_predicate_order():
    assert T.predicate_for("CreateProcessInternalW", [("CreationFlags", "", "0x4")]) == "PROC_CREATE_SUSPENDED"
    assert T.predicate_for("CreateProcessInternalW", [("CreationFlags", "", "0x0")]) == "PROC_CREATE"
    assert T.predicate_for("NtWriteFile", [("Buffer", "MZ\\x90", ""), ("Length", "", "70000")]) == "FILE_WRITE_PE"
    assert T.predicate_for("NtWriteFile", [("Length", "", "70000")]) == "SIZE_GE_64K"
    assert T.predicate_for("InternetOpenUrlA", [("URL", "https://example.test/x", "")]) == "NET_HTTPS"
    assert T.predicate_for("RegSetValueExW", [("FullName", r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run\x", "")]) == "REG_RUNKEY"
    assert T.predicate_for("GetSystemTimeAsFileTime", []) == "NONE"


def test_example_report_stream_matches_journal():
    path = os.path.join(EX, "report_sample_a.json")
    rep = mon.load_report(path)
    inv, api, cat, pred = T.extract_token_stream(rep)
    J = mon.journal(rep)
    assert len(api) == len(J) == 18
    assert [inv[i] for i in api] == [r.api for r in J]
    names = [T.PREDICATES[p] for p in pred]
    assert names[:6] == ["EXT_DLL", "NONE", "PATH_TEMP", "PATH_TEMP", "SIZE_GE_64K", "SIZE_GE_64K"]
    assert "PROC_CREATE_SUSPENDED" in names and "THREAD_REMOTE" in names


def test_build_and_verify(tmp_path):
    out = tmp_path / "tok.pkl"
    T.build([EX], str(out), jobs=1, quiet=True)
    d = T.load(str(out))
    assert set(d["samples"]) == {"report_sample_a", "report_sample_b"}
    meta = tmp_path / "meta.csv"
    meta.write_text("sha256,trace_len\nreport_sample_a,18\nreport_sample_b,%d\n"
                    % len(d["samples"]["report_sample_b"]["api"]))
    assert T.verify(str(out), str(meta))
    assert json.loads(json.dumps(d["categories"])) == list(T.CATEGORIES)
