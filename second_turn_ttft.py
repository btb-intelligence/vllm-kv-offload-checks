#!/usr/bin/env python3
"""Time to first token of the second turn when its prefix comes back from CPU memory.

Written for https://github.com/vllm-project/vllm/pull/79438. One command per build, then compare them:

    python second_turn_ttft.py run --label main_1                  # vLLM at the commit the pull request is based on
    python second_turn_ttft.py run --label pr_1                    # the same environment, pull request checked out
    python second_turn_ttft.py run --label main_2                  # once more each: two runs of one build show the noise
    python second_turn_ttft.py run --label pr_2
    python second_turn_ttft.py compare main_1.json pr_1.json main_2.json pr_2.json

`run` starts `vllm serve` from the current environment with the CPU tier on (or uses the server at --url, which needs
VLLM_SERVER_DEV_MODE=1 and `offload_prompt_only: false`), and then, for every value of --concurrency:

  1. runs the first turn of N conversations: a random prompt and an answer of a fixed length, both up to 1,000 tokens;
  2. calls /reset_prefix_cache until it succeeds, so nothing is left in the GPU cache and all stores have finished;
  3. sends the second turns (the first prompt, its answer and 32 new tokens) and times the first token of each;
  4. with --cold, empties both caches and sends the same second turns again: the time without any cache, and whether the
     answers are the same.

Prompts go as token ids, so the second turn repeats the first one exactly. The lengths depend only on the seed: every
build gets the same conversations, and `compare` pairs them one by one. Where the prompt tokens came from (GPU cache,
CPU memory, computed) and the bytes moved are read from the server's own /metrics.

"Computed more than the last block" counts the conversations whose second turn could not load everything up to the last
block boundary of the first one. A busy server makes more of them: a finished request frees its pages, and the next step
can hand them to another request before the connector stores them. So the first turns run 8 at a time by default; raise
--fill-concurrency, or lower the slots with `-- --max-num-seqs`, to see that case.

Python standard library only.
"""

import argparse
import http.client
import importlib.util
import json
import os
import random
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

SOURCES = {"gpu": "local_cache_hit", "cpu": "external_kv_transfer", "computed": "local_compute"}


class Server:
    def __init__(self, url, model=None):
        u = urllib.parse.urlparse(url)
        self.host, self.port, self.model = u.hostname, u.port or 80, model

    def call(self, method, path, body=None, timeout=600):
        c = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            c.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            data = r.read()
            if r.status != 200:
                raise RuntimeError(f"{method} {path}: {r.status} {data[:300]!r}")
            return data
        finally:
            c.close()

    def generate(self, prompt, tokens):
        """One whole answer of exactly `tokens` tokens."""
        r = json.loads(self.call("POST", "/v1/completions", {"model": self.model, "prompt": prompt, "max_tokens": tokens, "temperature": 0,
                                                             "ignore_eos": True, "return_token_ids": True}))
        ids = r["choices"][0]["token_ids"]
        assert len(ids) == tokens, (len(ids), tokens)
        return ids

    def first_token(self, prompt, tokens):
        """Milliseconds from sending the request to its first token, how many prompt tokens were cached, and the answer."""
        body = json.dumps({"model": self.model, "prompt": prompt, "max_tokens": tokens, "temperature": 0, "ignore_eos": True, "stream": True,
                           "stream_options": {"include_usage": True}, "return_token_ids": True})
        c = http.client.HTTPConnection(self.host, self.port, timeout=600)
        try:
            c.connect()
            t, ttft, cached, answer = time.perf_counter(), None, None, []
            c.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
            r = c.getresponse()
            if r.status != 200:
                raise RuntimeError(f"second turn: {r.status} {r.read()[:300]!r}")
            for line in r:
                if not line.startswith(b"data: {"):
                    continue
                if ttft is None:
                    ttft = (time.perf_counter() - t) * 1000
                chunk = json.loads(line[6:])
                for choice in chunk["choices"]:
                    answer += choice.get("token_ids") or []
                cached = ((chunk.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens", cached)
            return ttft, cached, answer
        finally:
            c.close()

    def reset(self, everything=False, patience=120):
        """Empty the GPU prefix cache (and the CPU tier too, if asked). It fails while transfers still hold blocks, so retry."""
        path, t = "/reset_prefix_cache" + ("?reset_external=true" if everything else ""), time.perf_counter()
        while not json.loads(self.call("POST", path) or b"{}").get("success"):
            if time.perf_counter() - t > patience:
                raise RuntimeError(f"{path} did not succeed in {patience} s")
            time.sleep(0.02)

    def counters(self):
        text, out = self.call("GET", "/metrics").decode(), {}
        for name, value in re.findall(r"^(vllm:(?:prompt_tokens_by_source_total\{.*?\}|kv_offload_(?:store|load)_bytes_total\{.*?\})) (\S+)$", text, re.M):
            key = next((k for k, s in SOURCES.items() if f'source="{s}"' in name), "stored" if "store_bytes" in name else "loaded")
            out[key] = out.get(key, 0.0) + float(value)
        return out

    def block_size(self):
        return int(re.search(r'^vllm:cache_config_info\{(?:.*,)?block_size="(\d+)"', self.call("GET", "/metrics").decode(), re.M).group(1))


def conversations(a, seed, n):
    r = random.Random(seed)
    low, high = a.token_range
    for _ in range(n):
        yield [r.randrange(low, high) for _ in range(r.randint(1, a.max_prompt))], r.randint(1, a.max_answer), [r.randrange(low, high) for _ in range(a.new_tokens)]


def two_turns(srv, a, seed, n, concurrency):
    talks = list(conversations(a, seed, n))
    before = srv.counters()
    with ThreadPoolExecutor(a.fill_concurrency) as pool:
        answers = list(pool.map(lambda t: srv.generate(t[0], t[1]), talks))
    srv.reset()
    middle = srv.counters()

    def second_turns():
        with ThreadPoolExecutor(concurrency) as pool:
            return list(pool.map(lambda x: srv.first_token(x[0][0] + x[1] + x[0][2], a.reply), zip(talks, answers, strict=True)))

    second = second_turns()
    after = settled(srv, sum(len(t[0]) + t[1] + len(t[2]) for t in talks), middle)
    per = {k: (after.get(k, 0) - middle.get(k, 0)) / n for k in ("gpu", "cpu", "computed", "loaded")}
    per["stored"] = (middle.get("stored", 0) - before.get("stored", 0)) / n
    # The last token of an answer is not in the cache: nothing was computed after it.
    block, cached = srv.block_size(), [c for _, c, _ in second]
    short = None if None in cached else sum(c < (len(t[0]) + t[1] - 1) // block * block for c, t in zip(cached, talks, strict=True))
    out = {"concurrency": concurrency, "ttft_ms": [t for t, _, _ in second], "cached_tokens": cached, "computed_more": short, "per_conversation": per,
           "prompt_tokens": per["gpu"] + per["cpu"] + per["computed"]}
    if a.cold:
        srv.reset(everything=True)
        cold = second_turns()
        out["cold_ttft_ms"] = [t for t, _, _ in cold]
        out["same_answers"] = sum(x[2] == y[2] for x, y in zip(second, cold, strict=True))
    return out


def settled(srv, tokens, since):
    """Counters are published a moment after the last answer: wait until every prompt token is accounted for."""
    for _ in range(200):
        now = srv.counters()
        if sum(now.get(k, 0) - since.get(k, 0) for k in SOURCES) >= tokens:
            return now
        time.sleep(0.05)
    raise RuntimeError("the server's token counters do not add up to the prompts sent: is something else using it?")


def commit():
    """The checkout vLLM is imported from, so that one build is not measured twice by mistake."""
    spec = importlib.util.find_spec("vllm")
    if not spec or not spec.submodule_search_locations:
        return None
    r = subprocess.run(["git", "-C", list(spec.submodule_search_locations)[0], "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def connector(cpu_gib):
    # By default only prompts are offloaded. The pull request is about answers, so they have to be offloaded as well.
    return {"kv_connector": "OffloadingConnector", "kv_role": "kv_both",
            "kv_connector_extra_config": {"cpu_bytes_to_use": int(cpu_gib * 2**30), "offload_prompt_only": False}}


def start(a):
    cmd = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", a.model, "--port", str(a.port), "--max-model-len", str(a.max_model_len),
           "--enable-prompt-tokens-details", "--prefix-cache-retention-interval", str(a.retention_interval), "--kv-transfer-config", json.dumps(connector(a.cpu_gib)), *a.serve]
    print("starting:", " ".join(cmd[1:]), f"(log: {a.label}.server.log)", flush=True)
    with open(f"{a.label}.server.log", "w") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "VLLM_SERVER_DEV_MODE": "1"}, start_new_session=True)
    return p


def stop(p):
    if p and p.poll() is None:
        os.killpg(p.pid, signal.SIGINT)
        try:
            p.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)


def wait_ready(srv, p, seconds):
    t = time.time()
    while time.time() - t < seconds:
        if p and p.poll() is not None:
            raise SystemExit("the server stopped by itself, see its log")
        try:
            srv.call("GET", "/health", timeout=5)
            srv.model = json.loads(srv.call("GET", "/v1/models"))["data"][0]["id"]
            return
        except (OSError, RuntimeError, http.client.HTTPException):
            time.sleep(1)
    raise SystemExit(f"no answer from the server in {seconds} s")


def run(a):
    p = None if a.url else start(a)
    try:
        srv = Server(a.url or f"http://127.0.0.1:{a.port}")
        wait_ready(srv, p, a.start_timeout)
        gpu = subprocess.run("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip().split("\n")[0]
        out = {"label": a.label, "commit": commit() if p else None, "gpu": gpu, "model": srv.model, "retention_interval": a.retention_interval,
               "settings": {k: getattr(a, k) for k in ("conversations", "max_prompt", "max_answer", "new_tokens", "reply", "seed", "retention_interval", "fill_concurrency")}, "runs": []}
        two_turns(srv, a, -1, a.warmup, max(a.concurrency))
        for i, c in enumerate(a.concurrency):
            srv.reset(everything=True)
            r = two_turns(srv, a, a.seed + i, a.conversations, c)
            out["runs"].append(r)
            show(a.label, r)
            if r["per_conversation"]["gpu"]:
                print("  WARNING: some second turns still hit the GPU cache; is another client using this server?")
            if not r["per_conversation"]["cpu"]:
                print("  WARNING: nothing came from CPU memory; is the OffloadingConnector on?")
        with open(f"{a.label}.json", "w") as f:
            json.dump(out, f)
        print(f"saved {a.label}.json")
    finally:
        stop(p)


def show(label, r):
    t, x = sorted(r["ttft_ms"]), r["per_conversation"]
    print(f"{label}, concurrency {r['concurrency']}: TTFT of the second turn {statistics.median(t):.2f} ms median, {t[int(len(t) * 0.9)]:.2f} ms P90, {len(t)} conversations")
    print(f"  prompt tokens per conversation: {r['prompt_tokens']:.0f} = {x['gpu']:.0f} from the GPU cache + {x['cpu']:.0f} from CPU memory + {x['computed']:.0f} computed")
    if r["computed_more"] is not None:
        print(f"  computed more than the last block: {r['computed_more']} of {len(t)} conversations")
    print(f"  stored after the first turn: {x['stored'] / 1e6:.2f} MB, loaded for the second: {x['loaded'] / 1e6:.2f} MB")
    if "cold_ttft_ms" in r:
        print(f"  the same with both caches empty: {statistics.median(r['cold_ttft_ms']):.2f} ms median, same answer in {r['same_answers']} of {len(t)} conversations")
    sys.stdout.flush()


def compare(a):
    if len(a.files) % 2:
        raise SystemExit("give the files in pairs: main_1.json pr_1.json [main_2.json pr_2.json ...]")
    d = [json.load(open(f)) for f in a.files]
    if any(x["settings"] != d[0]["settings"] for x in d):
        raise SystemExit("these runs have different settings, their conversations cannot be paired")
    for x in d:
        print(f"{x['label']}: vLLM {x['commit'] or '(commit unknown)'}, {x['gpu'] or 'no GPU'}, {x['model']}, retention interval {x['retention_interval']}")
    for i, c in enumerate(r["concurrency"] for r in d[0]["runs"]):
        print()
        for x in d:
            show(x["label"], x["runs"][i])
        pairs = list(zip(d[::2], d[1::2], strict=True))
        diff = [statistics.fmean(new["runs"][i]["ttft_ms"][k] - old["runs"][i]["ttft_ms"][k] for old, new in pairs) for k in range(len(d[0]["runs"][i]["ttft_ms"]))]
        r, n = random.Random(0), len(diff)
        boot = sorted(statistics.median(r.choices(diff, k=n)) for _ in range(2000))
        print(f"concurrency {c}, second minus first of each pair, conversation by conversation: {statistics.median(diff):+.2f} ms median, 95% interval {boot[49]:+.2f} to {boot[1949]:+.2f} ms")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="what", required=True)
    r = s.add_parser("run", help="measure the vLLM of this environment")
    r.add_argument("--label", required=True, help="name of this run; the result goes to LABEL.json")
    r.add_argument("--model", default="openai/gpt-oss-20b")
    r.add_argument("--retention-interval", type=int, default=256)
    r.add_argument("--conversations", type=int, default=300)
    r.add_argument("--concurrency", type=int, nargs="+", default=[1, 16], help="second turns in flight at once; each value gets its own conversations")
    r.add_argument("--max-prompt", type=int, default=1000)
    r.add_argument("--max-answer", type=int, default=1000)
    r.add_argument("--new-tokens", type=int, default=32, help="length of the second question")
    r.add_argument("--reply", type=int, default=8, help="length of the second answer")
    r.add_argument("--fill-concurrency", type=int, default=8, help="first turns in flight at once")
    r.add_argument("--cold", action="store_true", help="send the second turns once more with both caches empty")
    r.add_argument("--warmup", type=int, default=32, help="conversations run before anything is measured")
    r.add_argument("--cpu-gib", type=float, default=32)
    r.add_argument("--max-model-len", type=int, default=4096)
    r.add_argument("--token-range", type=int, nargs=2, default=[1000, 100000], help="token ids to draw prompts from")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--port", type=int, default=8000)
    r.add_argument("--url", help="use this running server instead of starting one")
    r.add_argument("--start-timeout", type=int, default=1800)
    r.add_argument("serve", nargs="*", help="more arguments for `vllm serve`, after --")
    c = s.add_parser("compare", help="compare finished runs, in pairs: the first of each pair is the base")
    c.add_argument("files", nargs="+")
    a = p.parse_args()
    {"run": run, "compare": compare}[a.what](a)


if __name__ == "__main__":
    main()
