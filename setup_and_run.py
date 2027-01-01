#!/usr/bin/env python3
"""One command: install, download two quantizations of a small model, run the benchmark.

Safe to interrupt and re-run: pip keeps going, and Hugging Face downloads resume.
  python setup_and_run.py
  python setup_and_run.py --repo bartowski/SmolLM2-135M-Instruct-GGUF
"""
import argparse, subprocess, sys, time

WHEEL_INDEX = "https://abetlen.github.io/llama-cpp-python/whl/cpu"


def retry(fn, tries=50, wait=20):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # network errors on slow links
            print("retry %d/%d after error: %s" % (i + 1, tries, e), flush=True)
            time.sleep(wait)
    raise SystemExit("gave up after %d tries" % tries)


def pip_install():
    try:
        import llama_cpp, psutil, huggingface_hub  # noqa
        return
    except ImportError:
        pass
    cmd = [sys.executable, "-m", "pip", "install", "--default-timeout=120", "--retries", "20", "--only-binary=:all:", "llama-cpp-python", "psutil", "huggingface_hub", "--extra-index-url", WHEEL_INDEX]
    if subprocess.call(cmd) != 0:
        raise RuntimeError("pip install failed (no prebuilt package for this Python? tell the author instead of compiling)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="bartowski/SmolLM2-135M-Instruct-GGUF")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    retry(pip_install)
    from huggingface_hub import hf_hub_download, list_repo_files
    files = retry(lambda: list_repo_files(a.repo))
    picks = []
    for tag in ("Q4_K_M", "Q8_0"):
        m = [f for f in files if tag.lower() in f.lower() and f.endswith(".gguf")]
        if not m:
            raise SystemExit("no %s file in %s; files: %s" % (tag, a.repo, files))
        picks.append(m[0])
    paths = [retry(lambda f=f: hf_hub_download(a.repo, f, local_dir="models")) for f in picks]
    print("models:", paths, flush=True)
    sys.exit(subprocess.call([sys.executable, "bench.py", "--models"] + paths + ["--threads", str(a.threads), "--runs", "3"]))


if __name__ == "__main__":
    main()
