"""RAM, speed, pauses and text of a running `serve` on Windows at four points: idle, a short chat, a long chat whose reply
crosses a K/V growth step, and a new short chat. Start a fresh server for each run, for example alternately with
STRATA_KV_FULL=1 and without it, then compare the files:

  python tools/kv_grow_check.py run full1.json --key-file KEY
  python tools/kv_grow_check.py compare full1.json grow1.json grow2.json full2.json
"""
import argparse, json, pathlib, random, subprocess, sys, time, urllib.parse, urllib.request

STEP = 16384
PS = r"""$i=(Get-NetTCPConnection -State Listen -LocalPort %d | Select-Object -First 1).OwningProcess
$p=Get-Process -Id $i; $s=(Get-Counter "\GPU Process Memory(pid_${i}_*)\Shared Usage" -ErrorAction SilentlyContinue).CounterSamples | Measure-Object CookedValue -Sum
$o=Get-CimInstance Win32_OperatingSystem
"$($p.PrivateMemorySize64) $($p.WorkingSet64) $([int64]$s.Sum) $($o.FreePhysicalMemory*1KB) $(($o.TotalVirtualMemorySize-$o.FreeVirtualMemory)*1KB)" """
MEM = ["private", "working_set", "gpu_shared", "free_ram", "system_commit"]


def call(a, path, body):
    head = {"Content-Type": "application/json"}
    if a.key_file: head["Authorization"] = "Bearer " + pathlib.Path(a.key_file).read_text().strip()
    return urllib.request.urlopen(urllib.request.Request(a.url + path, json.dumps(body).encode(), head), timeout=600)


def memory(a):
    time.sleep(2)  # the server drops the pages of moved experts after a reply
    out = subprocess.run(["powershell", "-NoProfile", "-Command", PS % urllib.parse.urlparse(a.url).port], capture_output=True, text=True)
    if out.returncode or len(out.stdout.split()) != 5: sys.exit("no memory figures: " + (out.stderr or out.stdout))
    return {k: round(float(v.replace(",", ".")) / 2**20) for k, v in zip(MEM, out.stdout.split())}


def ask(a, prompt, tokens):
    messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
    body = {"messages": messages, "max_tokens": tokens, "temperature": 0, "reasoning_effort": "off",
            "stream": True, "stream_options": {"include_usage": True}}
    start, times, text, usage = time.perf_counter(), [], "", {}
    for line in call(a, "/v1/chat/completions", body):
        if not line.startswith(b"data: {"): continue
        d = json.loads(line[6:])
        if "error" in d: sys.exit(f"server error: {d['error']}")
        usage = d.get("usage") or usage
        for c in d.get("choices", []):
            piece = c["delta"].get("content") or c["delta"].get("reasoning_content")
            if piece: times.append(time.perf_counter()); text += piece
    n = usage["completion_tokens"]
    return {"prompt": usage["prompt_tokens"], "out": n, "first_token_s": round(times[0] - start, 2),
            "tok_s": round((n - 1) / (times[-1] - times[0]), 1),
            "longest_pause_ms": round(1000 * max(b - x for x, b in zip(times, times[1:]))),
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0), "text": text}


def log_prompt(lines):
    r = random.Random(3)
    return "\n".join(f"line {i}: worker {r.randrange(900)} finished job {r.randrange(10**6)}" for i in range(lines)) \
        + "\n\nWrite a Python parser for this log format, with tests."


def run(a):
    count = lambda s: len(json.load(call(a, "/tokenize", {"content": s}))["tokens"])
    # The prompt ends about 150 tokens before a step, so the reply crosses it.
    goal, lines = a.steps * STEP - 150, 2800
    for _ in range(6): lines = round(lines * goal / count(log_prompt(lines)))
    story = "Tell a short story about a lighthouse keeper."
    points = {"idle": {}}
    points["idle"].update(memory(a))
    for name, prompt in [("short chat", story), ("long chat", log_prompt(lines)), ("new short chat", "Write a Python LRU cache class with tests.")]:
        points[name] = ask(a, prompt, 400)
        points[name].update(memory(a))
        print(name, {k: v for k, v in points[name].items() if k != "text"}, flush=True)
    p = points["long chat"]
    if not p["prompt"] < a.steps * STEP < p["prompt"] + p["out"]: print("note: the long reply did not cross the step")
    pathlib.Path(a.file).write_text(json.dumps(points), encoding="utf-8")


def compare(a):
    runs = {f: json.loads(pathlib.Path(f).read_text(encoding="utf-8")) for f in a.files}
    first = next(iter(runs.values()))
    for point in first:
        print(f"\n{point}")
        for k in first[point]:
            if k == "text": print(f"  {'same text':18}", *[f"{str(r[point][k] == first[point][k]):>10}" for r in runs.values()])
            else: print(f"  {k:18}", *[f"{r[point][k]:>10}" for r in runs.values()])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    r = sub.add_parser("run"); r.set_defaults(go=run); r.add_argument("file")
    r.add_argument("--url", default="http://127.0.0.1:8080"); r.add_argument("--key-file"); r.add_argument("--steps", type=int, default=4)
    c = sub.add_parser("compare"); c.set_defaults(go=compare); c.add_argument("files", nargs="+")
    args = ap.parse_args(); args.go(args)
