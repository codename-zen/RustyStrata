"""Chats that leave for the disk (`serve --cache-disk-path DIR --cache-ram 0`) and return, on Windows: the time to the
first word, the text against the one without leaving, the peak of the server's memory and of the commit, and the files.
About 4 minutes, on a freshly started server with `--ctx 262144`:

  python tools/park_check.py out.json --dir DIR --key-file KEY
"""
import argparse, ctypes, json, os, pathlib, shutil, subprocess, sys, threading, time, urllib.parse
from ctypes import wintypes as w
from kv_grow_check import ask, call, log_prompt

MB = 2**20
SHORT = "Tell a short story about a lighthouse keeper."


class Process(ctypes.Structure):
    _fields_ = [("cb", w.DWORD), ("faults", w.DWORD)] + [(n, ctypes.c_size_t) for n in
        ["peak_ws", "ws", "a", "b", "c", "d", "pagefile", "peak_pagefile", "private"]]


class System(ctypes.Structure):
    _fields_ = [("cb", w.DWORD)] + [(n, ctypes.c_size_t) for n in
        ["commit", "limit", "peak", "total", "available", "cache", "kernel", "paged", "nonpaged", "page"]] + [(n, w.DWORD) for n in "hpt"]


class Peak:
    """The highest memory figures while a request runs, read every 20 ms."""
    def __init__(self, pid):
        self.k = ctypes.WinDLL("kernel32", use_last_error=True)
        self.k.OpenProcess.restype = w.HANDLE
        self.k.K32GetProcessMemoryInfo.argtypes = [w.HANDLE, ctypes.c_void_p, w.DWORD]
        self.h = self.k.OpenProcess(0x1000, False, pid)
        if not self.h: sys.exit("cannot read the server's memory")

    def read(self):
        p, s = Process(), System()
        p.cb, s.cb = ctypes.sizeof(p), ctypes.sizeof(s)
        if not self.k.K32GetProcessMemoryInfo(self.h, ctypes.byref(p), p.cb) or not self.k.K32GetPerformanceInfo(ctypes.byref(s), s.cb):
            sys.exit("the server is gone")
        return p.private // MB, s.commit * s.page // MB

    def during(self, f):
        self.top, stop = self.read(), threading.Event()
        def watch():
            while not stop.wait(0.02): self.top = tuple(map(max, self.top, self.read()))
        t = threading.Thread(target=watch); t.start()
        try: return f()
        finally: stop.set(); t.join()


def document(a, goal, seed):
    """About `goal` tokens of log lines that no other document starts with."""
    count = lambda s: len(json.load(call(a, "/tokenize", {"content": s}))["tokens"])
    text = lambda n: f"Log {seed}\n" + log_prompt(n).rsplit("\n\n", 1)[0]
    lines = goal // 23
    for _ in range(4): lines = round(lines * goal / count(text(lines)))
    return text(lines)


def main(a):
    port = urllib.parse.urlparse(a.url).port
    pid = subprocess.run(["powershell", "-NoProfile", "-Command", f"(Get-NetTCPConnection -State Listen -LocalPort {port} | Select-Object -First 1).OwningProcess"],
                         capture_output=True, text=True, timeout=60).stdout.strip()
    if not pid: sys.exit(f"no server on port {port}")
    peak, rows, start_free = Peak(int(pid)), [], shutil.disk_usage(a.dir).free

    def turn(name, messages, tokens=80):
        before = peak.read()
        r = peak.during(lambda: ask(a, messages, tokens))
        files = [f for f in os.scandir(a.dir) if f.name.startswith("strata-parked-")]
        r |= {"step": name, "private": before[0], "private_peak": peak.top[0], "commit_peak": peak.top[1],
              "files": len(files), "disk_mb": max(0, start_free - shutil.disk_usage(a.dir).free) // MB}
        rows.append(r)
        print(f"{name:34}", *[f"{r[k]:>13}" for k in COLS], flush=True)
        return r

    COLS = ["prompt", "cached", "first_token_s", "private", "private_peak", "commit_peak", "files", "disk_mb"]
    print(f"{'':34}", *[f"{c:>13}" for c in COLS])

    def read_in(name, goal, seed):
        chat = [{"role": "user", "content": document(a, goal, seed) + "\n\nWhich worker finished the job of line 7?"}]
        r = turn(f"{name}: read in", chat)
        chat += [{"role": "assistant", "content": r["text"]},
                 {"role": "user", "content": "Write a Python function that parses one such line, with a docstring."}]
        return chat, turn(f"{name}: next question", chat), turn(f"{name}: the same, without leaving", chat)

    turn("short", SHORT)
    a_chat, a_ref, a_same = read_in("60K", 60_000, "A")
    s1 = turn("short, 60K leaves", SHORT)
    b_chat, b_ref, b_same = read_in("245K", 245_000, "B")
    s2 = turn("short, 245K leaves", SHORT)
    back = [("60K", a_ref, turn("60K returns", a_chat)), ("245K", b_ref, turn("245K returns, 60K leaves", b_chat)),
            ("60K", a_ref, turn("60K returns, 245K leaves", a_chat)), ("245K", b_ref, turn("245K returns again", b_chat))]
    turn("short", SHORT)
    pathlib.Path(a.file).write_text(json.dumps(rows), encoding="utf-8")

    # A returning chat needs its cache in RAM again, as when it was read in, and nothing beside it.
    top = max(r["private_peak"] for r in rows if r["step"].startswith("245K:"))
    checks = [("text, asked twice without leaving", a_ref["text"] == a_same["text"] and b_ref["text"] == b_same["text"])]
    for name, ref, r in back:
        checks += [(f"{name}: same text", r["text"] == ref["text"]), (f"{name}: read back, {r['cached']} of {r['prompt']} tokens", r["cached"] > 0.99 * r["prompt"]),
                   (f"{name}: first word in {r['first_token_s']} s", r["first_token_s"] < 5), (f"{name}: no peak above the first reading", r["private_peak"] <= top + 100)]
    checks += [(f"leaving adds nothing to RAM ({r['private_peak'] - r['private']} MB)", r["private_peak"] <= r["private"] + 100) for r in (s1, s2)]
    print()
    for name, ok in checks: print("ok  " if ok else "FAIL", name)
    print(f"\nNow stop the server: no strata-parked-* file may be left in {a.dir}")
    sys.exit(not all(ok for _, ok in checks))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file"); ap.add_argument("--dir", required=True); ap.add_argument("--key-file")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    main(ap.parse_args())
