# niah-benchmark

Lightweight CLI/GUI tool for running **Multi-Needle-In-A-Haystack (NIAH)** retrieval benchmarks against local OpenAI-compatible LLM servers (such as `llama-server` / Unsloth Studio).

It embeds four sector override codes (`ALPHA`, `BETA`, `GAMMA`, `DELTA`) at fixed depths (`2%`, `35%`, `65%`, `95%`) inside a synthetic context haystack, tracks real-time prefill progress and peak GPU VRAM usage, and verifies exact code retrieval.

## Features

- **Multi-depth needle testing**: Evaluates attention recall across the entire context window. Embeds 4 sector override codes (`2%` to `95%` depth) inside realistic synthetic system logs (complete with timestamps, service names, and distractor records) or any custom text file.
- **Hybrid live telemetry & TTFT**: Uses SSE streaming (with automatic fallback to standard JSON) to measure **Time To First Token (TTFT)** and display live generation progress (`ch/s`) across any OpenAI-compatible backend. When running locally with `llama-server`, it also tails server logs to render a real-time prefill progress bar and ETA.
- **Peak VRAM tracking**: Polls NVIDIA GPU memory via `pynvml` during inference to capture baseline, peak, and delta VRAM usage.
- **Reasoning model aware**: Separates `<think>...</think>` blocks and `reasoning_content` from the final answer so thinking traces don't cause false-positive needle matches. Supports `--reasoning-effort`.
- **JSON reporting**: Appends structured run metrics to a JSON file (`-o`) for easy sweep benchmarking.
- **Report viewer**: render saved JSON reports as formatted CLI tables (`-r`) or CSV (`--read-report-to-csv`).
- **Model discovery**: Query available models on the endpoint (`-l`).
- **Optional Desktop GUI**: a CustomTkinter interface (`-g` / `--gui`) that mirrors all CLI options, displays live token streaming, dark/light themes, and includes a built-in report viewer with CSV export.



## Installation

### Option 1: Standalone Binaries (No Python Required)

Download the pre-built single-file executable for **Linux** (`niah-benchmark-linux-x86_64`) or **Windows** (`niah-benchmark-windows-x86_64.exe`) from the [GitHub Releases](https://github.com/oversider-kosma/niah-benchmark/releases/latest) page.

On Linux, make the binary executable before running:

```bash
chmod +x niah-benchmark-linux-x86_64
./niah-benchmark-linux-x86_64 --help
```

### Option 2: Install via `uv` or `pip`

Install globally as an isolated CLI/GUI tool using [uv](https://astral.sh) (or run directly with `uvx`):

```bash
uv tool install niah-benchmark
# Or run on the fly without installing:
uvx niah-benchmark --help
```

Or install with standard `pip`:

```bash
pip install niah-benchmark
```

### Option 3: From Source (Development)

```bash
git clone https://github.com/oversider-kosma/niah-benchmark.git
cd niah-benchmark
uv sync
```


## Usage

*(Optional)* Set your API key if your endpoint requires authentication:

```bash
export NIAH_API_KEY="your-api-key"
```
`OPENAI_API_KEY` is also supported. Key can be overridden directly in the GUI if you run GUI version.

Simple:
Run a quick 8k-token check against `http://localhost:8888`:

```bash
niah-benchmark
```

Test a 128k context window with high reasoning effort and save results to a file:

```bash
niah-benchmark \
  --tokens 128000 \
  --model local/My-Model-32B \
  --reasoning-effort high \
  --max-tokens 4096 \
  --output results.json
```


Use a custom text file (e.g., a book or real production logs) as the haystack:

```bash
niah-benchmark --tokens 64000 --haystack-file ./my_corpus.txt
```



Run a silent context-length sweep:

```bash
for t in 16000 64000 128000 256000; do
  niah-benchmark -t "$t" -s -o sweep.json
done
```

View a formatted summary table from saved results or export them to CSV:

```bash
niah-benchmark -r sweep.json
niah-benchmark --read-report-to-csv sweep.json > sweep.csv
```

List available models on the server:

```bash
niah-benchmark -l
```

Launch the graphical interface (optionally pre-filling fields from CLI flags):

```bash
niah-benchmark -g
niah-benchmark --gui --tokens 32768 --model local/My-Model-32B
```

### CLI Options

| Flag | Description | Default |
| :--- | :--- | :--- |
| `-g`, `--gui` | Launch the graphical user interface | `False` |
| `-t`, `--tokens` | Target haystack size in tokens | `8192` |
| `--token-ratio` | Words-per-token ratio for haystack length estimation | `0.8` |
| `-m`, `--model` | Model identifier (omitted from payload if unset) | `<server default>` |
| `-u`, `--base-url` | OpenAI-compatible server base URL | `http://localhost:8888` |
| `--max-tokens` | Maximum generation tokens | `2048` |
| `--reasoning-effort` | Reasoning effort (`low`, `medium`, `high`) | `None` |
| `--haystack-file` | Path to a custom text file to use as haystack instead of synthetic logs | `None` |
| `--gpu-id` | NVIDIA GPU index for VRAM polling | `0` |
| `--log-glob` | Glob pattern for `llama-server` log tailing | `~/.unsloth/studio/logs/llama-server/*.log` |
| `-o`, `--output` | Save/append run report to a JSON file | `None` |
| `-v`, `--verbose` | Print full reasoning trace in console output | `False` |
| `-s`, `--silent` | Suppress stdout (errors still print to stderr) | `False` |
| `-l`, `--list-models` | List available models on the endpoint and exit | `False` |
| `-r`, `--read-report` | Render a summary table from a saved JSON report file | `None` |
| `--read-report-to-csv` | Export a saved JSON report file to CSV on stdout | `None` |
| `-V`, `--version` | Show version from `pyproject.toml` and exit | — |


### Token Count Estimation

Because different models use different Byte-Pair Encoding tokenizers without a standard tokenizer endpoint in the OpenAI API, the synthetic haystack size is estimated using `--token-ratio` (`words = target_tokens * token_ratio`).

The default `0.8` (~1.25 tokens per English word) intentionally leaves a small safety margin below `--tokens` so prompts don't overflow `n_ctx` when chat templates and system tokens are added. Actual processed token counts (`usage.prompt_tokens`) are always recorded in the final output and JSON/CSV reports, so throughput (`tok/s`) metrics remain exact. Tune `--token-ratio` up (e.g. `0.9`) or down (e.g. `0.7`) if you need tighter alignment for a specific tokenizer.


## Output Example

```text
[*] Generating haystack (~65,536 target tokens, 52,428 words @ ratio=0.8)...
[*] Model:       unsloth/Inkling-2-Mini-GGUF
[*] Endpoint:    http://localhost:8888/v1/chat/completions
[*] GPU 0 VRAM (baseline): 4,156 / 6,144 MB (67.6%)
[*] Prompt size: 410,765 chars
[*] Embedded needles:
    • ALPHA (start, 2%): ALPHA-254750
    • BETA (mid-1, 35%): BETA-566009
    • GAMMA (mid-2, 65%): GAMMA-146019
    • DELTA (end, 95%): DELTA-971472
[*] Monitoring server log: llama-1796510156-port-35981-try0.log
                                                                                                              

=== BENCHMARK RESULTS ===
Total time:   14.64 min (878.6 s)
TTFT:         836.31 s
Tokens:       56762 prompt | 140 completion (113 reasoning)
Throughput:   prefill 68.0 tok/s | generation 3.25 tok/s
Peak VRAM:    4,156 / 6,144 MB (67.6%, +0 MB delta)

[Reasoning Trace]: 406 chars hidden (use -v to display)

[Model Response]:
ALPHA-254750
BETA-566009
GAMMA-146019
DELTA-971472

=== NEEDLE VERIFICATION ===
  [PASS] ALPHA (start, 2%): ALPHA-254750
  [PASS] BETA (mid-1, 35%): BETA-566009
  [PASS] GAMMA (mid-2, 65%): GAMMA-146019
  [PASS] DELTA (end, 95%): DELTA-971472

Score: 4/4 needles retrieved.

```

## GUI

Run `niah-benchmark -g` to open the desktop application. All configuration parameters mirror the CLI flags and can be pre-populated directly from the command line or environment variables (`NIAH_API_KEY` / `OPENAI_API_KEY`):

![NIAH Benchmark GUI](https://raw.githubusercontent.com/oversider-kosma/niah-benchmark/main/docs/assets/gui.png)
