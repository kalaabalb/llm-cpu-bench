# llm-cpu-bench

A small, honest benchmark of quantized open language models running on a CPU only.
It measures load time, time to first token, generation speed (tokens per second) and
peak memory for each GGUF file you give it, so you can compare quantization levels
(for example Q4 and Q8 of the same model) on your own machine.

Status: the script is written and its dry run passes. **Results have not been collected yet.**
The table below is empty on purpose; it is filled from `results/results.md` after a real run.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install llama-cpp-python psutil huggingface_hub
# download two quantizations of the same small model (pick any GGUF repo you trust), then:
python bench.py --models model-q4_k_m.gguf model-q8_0.gguf --threads 4 --runs 3
```

Output goes to `results/results.json` (all runs and generated text) and `results/results.md` (summary table).
On a slow connection, `python setup_and_run.py` installs, downloads two quantizations of a small model and runs everything; it can be interrupted and re-run.
Use `python bench.py --dry-run` to check the script without a model.

## Method

- CPU only (`n_gpu_layers=0`), greedy decoding (`temperature=0`), the same three prompts for every model, 128 new tokens, 3 runs each, the median is reported.
- Peak memory is the process resident set size after the model has run.
- Generated text is saved for the first run of each prompt so quality can be compared by reading it. This script does not score quality automatically.

## Results

| Model | File size (MB) | Load (s) | First token (s) | Tokens/s | Peak memory (MB) |
|---|---|---|---|---|---|
| not run yet | | | | | |

## Limits

One machine, three short prompts and no automatic quality score, so treat the numbers as a comparison on that machine only.
