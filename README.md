# llm-cpu-bench

A small, honest benchmark of quantized open language models running on a CPU only.
It measures load time, time to first token, generation speed (tokens per second) and
peak memory for each GGUF file you give it, so you can compare quantization levels
(for example Q4 and Q8 of the same model) on your own machine.

Status: first results collected (below). Memory numbers from the first run were measured in one shared process, so the second model's figure may include leftovers from the first; the script now runs each model in its own process, and the table will be refreshed after a re-run.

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
| SmolLM2-135M-Instruct Q4_K_M | 105 | 0.2 | 0.01 | 128.3 | 250 |
| SmolLM2-135M-Instruct Q8_0 | 145 | 0.1 | 0.01 | 105.8 | 283 |

Machine: Intel Core i5-1135G7 (4 cores, 8 threads), 15 GiB RAM, Linux (Fedora), run with 4 threads, CPU only.

## Limits

The model is tiny (135 million parameters), so these numbers show the Q4 versus Q8 trade-off (Q4 is smaller and about 21% faster here) but say little about larger models. One machine, three short prompts and no automatic quality score, so treat the numbers as a comparison on that machine only.
