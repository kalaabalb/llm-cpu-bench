#!/usr/bin/env python3
"""Benchmark quantized GGUF models on CPU with llama-cpp-python.

For each model file it measures: load time, prompt-processing speed, generation
speed (tokens/second), peak memory (resident set size), and saves the generated
text so quality can be compared by eye.

Usage:
  python bench.py --models model-q4.gguf model-q8.gguf --threads 4 --runs 3
  python bench.py --dry-run          # checks the script without any model
"""
import argparse, json, os, platform, statistics, sys, time

PROMPTS = [
    "Explain in three sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number, with a short docstring.",
    "Translate to Amharic: Good morning, how are you today?",
]


def rss_mb():
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1e6
    except ImportError:
        try:
            import resource
            r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return r / 1e3 if sys.platform != "darwin" else r / 1e6
        except Exception:
            return float("nan")


def bench_model(path, threads, ctx, max_tokens, runs):
    from llama_cpp import Llama
    t0 = time.perf_counter()
    llm = Llama(model_path=path, n_threads=threads, n_ctx=ctx, n_gpu_layers=0, verbose=False)
    load_s = time.perf_counter() - t0
    rows = []
    for prompt in PROMPTS:
        for r in range(runs):
            t1 = time.perf_counter()
            first = None
            n = 0
            text = ""
            for chunk in llm.create_completion(prompt, max_tokens=max_tokens, temperature=0.0, stream=True):
                if first is None:
                    first = time.perf_counter()
                n += 1
                text += chunk["choices"][0]["text"]
            t2 = time.perf_counter()
            ttft = (first or t2) - t1
            gen_s = max(1e-9, t2 - (first or t1))
            rows.append({"prompt": prompt, "run": r, "ttft_s": ttft, "tokens": n, "tok_per_s": (n - 1) / gen_s if n > 1 else 0.0, "text": text if r == 0 else ""})
    return {"model": os.path.basename(path), "size_mb": os.path.getsize(path) / 1e6, "load_s": load_s, "peak_rss_mb": rss_mb(), "runs": rows}


def summarize(results):
    lines = ["| Model | File size (MB) | Load (s) | First token (s) | Tokens/s | Peak memory (MB) |", "|---|---|---|---|---|---|"]
    for m in results:
        tps = [r["tok_per_s"] for r in m["runs"] if r["tok_per_s"] > 0]
        tt = [r["ttft_s"] for r in m["runs"]]
        lines.append("| %s | %.0f | %.1f | %.2f | %.1f | %.0f |" % (m["model"], m["size_mb"], m["load_s"], statistics.median(tt), statistics.median(tps) if tps else 0, m["peak_rss_mb"]))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", help="paths to .gguf files (for example a Q4 and a Q8 of the same model)")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", default="results")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worker", action="store_true", help="internal: benchmark one model in this process")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.dry_run:
        fake = [{"model": "fake-q4.gguf", "size_mb": 400.0, "load_s": 1.0, "peak_rss_mb": rss_mb(), "runs": [{"prompt": "p", "run": 0, "ttft_s": 0.5, "tokens": 10, "tok_per_s": 20.0, "text": "x"}]}]
        print(summarize(fake)); print("dry run ok"); return
    if not a.models:
        ap.error("give --models, or use --dry-run")
    info = {"platform": platform.platform(), "python": sys.version.split()[0], "cpu_count": os.cpu_count(), "threads": a.threads, "processor": platform.processor()}
    results = []
    for p in a.models:
        print("benchmarking", p, flush=True)
        if a.worker or len(a.models) == 1:
            results.append(bench_model(p, a.threads, a.ctx, a.max_tokens, a.runs))
        else:  # one fresh process per model, so memory numbers do not include earlier models
            import subprocess, tempfile
            with tempfile.TemporaryDirectory() as td:
                cmd = [sys.executable, os.path.abspath(__file__), "--models", p, "--threads", str(a.threads), "--ctx", str(a.ctx), "--max-tokens", str(a.max_tokens), "--runs", str(a.runs), "--out", td, "--worker"]
                if subprocess.call(cmd) != 0:
                    raise SystemExit("worker failed for " + p)
                with open(os.path.join(td, "results.json"), encoding="utf-8") as f:
                    results.extend(json.load(f)["results"])
    with open(os.path.join(a.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"machine": info, "results": results}, f, ensure_ascii=False, indent=2)
    table = summarize(results)
    with open(os.path.join(a.out, "results.md"), "w", encoding="utf-8") as f:
        f.write("Machine: %s, %d threads\n\n%s\n" % (info["platform"], a.threads, table))
    print(table)


if __name__ == "__main__":
    main()
