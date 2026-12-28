"""Chats that leave for the disk (`serve --cache-disk-path DIR --cache-ram 0`) and return, on Windows: the time to the
first word, the peak of the server's memory and of the commit, and the files. With `--same-as`, also every text against
the same run on a server that parks in RAM (`--cache-ram 8192`). Texts within one run cannot be compared: a repeated
question can get another text, because the experts on the card have changed since.
About 3 minutes each, on a freshly started server with `--ctx 262144` and the same settings otherwise:

  python tools/park_check.py ram.json --dir DIR --key-file KEY       (server with --cache-ram 8192)
  python tools/park_check.py disk.json --dir DIR --key-file KEY --same-as ram.json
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
        turn(f"{name}: next question", chat)
        turn(f"{name}: the same, without leaving", chat)
        return chat

    turn("short", SHORT)
    a_chat = read_in("60K", 60_000, "A")
    turn("short, 60K leaves", SHORT)
    b_chat = read_in("245K", 245_000, "B")
    turn("short, 245K leaves", SHORT)
    turn("60K returns", a_chat)
    turn("245K returns, 60K leaves", b_chat)
    turn("60K returns, 245K leaves", a_chat)
    turn("245K returns again", b_chat)
    turn("short", SHORT)
    pathlib.Path(a.file).write_text(json.dumps(rows), encoding="utf-8")
    ok = report(rows, json.loads(pathlib.Path(a.same_as).read_text(encoding="utf-8")) if a.same_as else None)
    print(f"\nNow stop the server: no strata-parked-* file may be left in {a.dir}")
    sys.exit(not ok)


def report(rows, other):
    """Prints the checks on a run, against the texts of `other` if there is one, and whether all are good."""
    checks = []
    for r in (r for r in rows if " returns" in r["step"]):
        checks += [(f"{r['step']}: read back, {r['cached']} of {r['prompt']} tokens", r["cached"] > 0.99 * r["prompt"]),
                   (f"{r['step']}: first word in {r['first_token_s']} s", r["first_token_s"] < 5)]
    if any(r["files"] for r in rows):  # parked in RAM, both would fail as they should
        # A returning chat needs its cache in RAM again, as when it was read in, and nothing beside it.
        top = max(r["private_peak"] for r in rows if r["step"].startswith("245K:"))
        checks += [(f"{r['step']}: no peak above the first reading", r["private_peak"] <= top + 100) for r in rows if " returns" in r["step"]]
        checks += [(f"{r['step']}: adds nothing to RAM ({r['private_peak'] - r['private']} MB)", r["private_peak"] <= r["private"] + 100)
                   for r in rows if r["step"].startswith("short, ")]
    if other is not None:
        checks += [("the same steps as the other run", [r["step"] for r in rows] == [o["step"] for o in other])]
        checks += [(f"{r['step']}: same text as the other run", r["text"] == o["text"]) for r, o in zip(rows, other)]
    print()
    for name, ok in checks: print("ok  " if ok else "FAIL", name)
    return all(ok for _, ok in checks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file"); ap.add_argument("--dir", required=True); ap.add_argument("--key-file"); ap.add_argument("--same-as")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    main(ap.parse_args())
