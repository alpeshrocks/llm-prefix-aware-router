# llm-prefix-aware-router

A C++20 radix-prefix router paired with a Python `asyncio` OpenAI-compatible SSE reverse proxy and prefill-decode disaggregation simulator.

## What I found

Real host CPU router timings (`is_simulated=false`) are kept separate from simulated 4-worker localhost HTTP SSE runs and analytical KV-transfer models (`is_simulated=true`).

![Routing policy comparison](docs/gateway_goodput.svg)

![Router lookup latency](docs/router_latency.svg)

![Analytical PD KV-transfer latency](docs/pd_disagg.svg)

<!-- RESULTS:START -->
### 1. Real host CPU router lookup latency (`is_simulated=false`)

Measured on a shared Apple M3 host. C++20 and pure-Python engines produced identical routing decisions.

| Engine | Cached Prefixes | Nodes | P50 (us) | P95 (us) | P99 (us) | Mean Hit Ratio | Load Avg 1m |
|---|---:|---:|---:|---:|---:|---:|---:|
| C++20 native (`build/test_router`) | 10000 | 10017 | 0.208 | 0.875 | 1.666 | 74.9% | 61.64 |
| C++20 (`ctypes`) | 1000 | 1017 | 15.750 | 37.041 | 63.584 | 75.1% | 61.64 |
| Pure Python | 1000 | 1017 | 10.541 | 21.167 | 48.542 | 75.1% | 61.64 |
| C++20 (`ctypes`) | 10000 | 10017 | 19.042 | 23.333 | 51.833 | 74.8% | 61.64 |
| Pure Python | 10000 | 10017 | 13.083 | 18.625 | 33.458 | 74.8% | 61.64 |

### 2. Simulated 4-worker localhost HTTP SSE policy comparison (`is_simulated=true`)

All 5 policies replayed the same seeded open-loop Poisson traces against mock workers with an SLA of TTFT <= 200 ms and TPOT <= 12 ms. Timings are simulated.

| Workload | Policy | Hit Rate | TTFT P50 (ms) | TTFT P95 (ms) | TTFT P99 (ms) | TPOT P50 (ms) | Goodput (req/s) | Gini | Max/Mean Skew | Router P50 (us) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `multi_turn_agent` | `round_robin` | 53.6% | 83.9 | 152.2 | 161.6 | 3.41 | 13.08 | 0.000 | 1.00x | 5.9 |
| `multi_turn_agent` | `least_inflight` | 65.3% | 48.2 | 140.8 | 168.2 | 3.41 | 13.19 | 0.375 | 2.00x | 8.2 |
| `multi_turn_agent` | `kv_pressure` | 54.6% | 88.9 | 142.7 | 155.9 | 3.51 | 13.08 | 0.031 | 1.05x | 9.9 |
| `multi_turn_agent` | `prefix_radix` | 84.0% | 37.1 | 138.8 | 238.7 | 3.52 | 12.89 | 0.044 | 1.10x | 102.2 |
| `multi_turn_agent` | `pd_disaggregated` | 84.0% | 28.6 | 72.9 | 100.7 | 2.96 | 13.24 | 0.131 | 1.35x | 62.4 |
| `single_turn_chat` | `round_robin` | 5.9% | 93.3 | 112.2 | 114.5 | 3.38 | 15.29 | 0.000 | 1.00x | 5.9 |
| `single_turn_chat` | `least_inflight` | 5.9% | 92.4 | 111.2 | 111.7 | 3.39 | 15.29 | 0.256 | 1.60x | 6.5 |
| `single_turn_chat` | `kv_pressure` | 5.9% | 95.6 | 112.6 | 113.8 | 3.47 | 15.26 | 0.000 | 1.00x | 8.5 |
| `single_turn_chat` | `prefix_radix` | 5.9% | 95.6 | 113.0 | 116.3 | 3.44 | 15.27 | 0.000 | 1.00x | 56.0 |
| `single_turn_chat` | `pd_disaggregated` | 6.1% | 73.8 | 85.6 | 92.3 | 2.99 | 15.33 | 0.066 | 1.18x | 56.6 |

### 3. Analytical prefill-decode KV-transfer model (`is_simulated=true`)

Llama-3-8B FP16 GQA (`131,072 bytes/token`, 128 KiB/token), assuming a 70% prefix cache hit ratio and 18,000 tok/s prefill. These values come from analytical link math.

| Interconnect | Prompt Tokens | KV Size (MiB) | Transfer (ms) | Prefill Compute (ms) | Est. TTFT (ms) | Transfer Share |
|---|---:|---:|---:|---:|---:|---:|
| `nvlink` | 512 | 64.0 | 0.24 | 8.53 | 8.77 | 2.7% |
| `infiniband` | 512 | 64.0 | 1.75 | 8.53 | 10.28 | 17.0% |
| `ethernet` | 512 | 64.0 | 7.11 | 8.53 | 15.64 | 45.5% |
| `nvlink` | 2048 | 256.0 | 0.80 | 34.13 | 34.93 | 2.3% |
| `infiniband` | 2048 | 256.0 | 6.54 | 34.13 | 40.67 | 16.1% |
| `ethernet` | 2048 | 256.0 | 27.24 | 34.13 | 61.38 | 44.4% |
| `nvlink` | 4096 | 512.0 | 1.54 | 68.27 | 69.81 | 2.2% |
| `infiniband` | 4096 | 512.0 | 12.93 | 68.27 | 81.20 | 15.9% |
| `ethernet` | 4096 | 512.0 | 54.09 | 68.27 | 122.35 | 44.2% |
| `nvlink` | 8192 | 1024.0 | 3.03 | 136.53 | 139.57 | 2.2% |
| `infiniband` | 8192 | 1024.0 | 25.72 | 136.53 | 162.25 | 15.8% |
| `ethernet` | 8192 | 1024.0 | 107.77 | 136.53 | 244.31 | 44.1% |
<!-- RESULTS:END -->

## Quick start

```bash
# Build the C++20 shared library and install Python dependencies
make build-cpp
make setup

# Run the offline 2-worker end-to-end demo
make demo

# Run lint, format, typecheck, C++20, and pytest checks
make check

# Run benchmarks and regenerate SVG plots, results/RESULTS.md, and the tables above
make results
```

To proxy requests to `vLLM`, `llama-server`, or `Ollama` backends:

```bash
uv run llm-router serve \
  --policy prefix_radix \
  --workers http://127.0.0.1:8001 http://127.0.0.1:8002 \
  --host 127.0.0.1 --port 8080
```

For prefill-decode disaggregation:

```bash
uv run llm-router serve \
  --policy pd_disaggregated \
  --interconnect nvlink \
  --prefill-workers http://127.0.0.1:8001 http://127.0.0.1:8002 \
  --decode-workers http://127.0.0.1:8003 http://127.0.0.1:8004 \
  --host 127.0.0.1 --port 8080
```

## How it works

```mermaid
flowchart LR
    C["Client (OpenAI SSE)"] --> G["Python asyncio proxy (/v1/chat/completions)"]
    G --> R["C++20 radix-prefix router (ctypes + Python fallback)"]
    R -->|"Unified policies"| W1["Worker pool (vLLM / llama-server / Mock)"]
    R -->|"pd_disaggregated"| P["Prefill workers"]
    P -->|"Modeled KV transfer (NVLink / IB / Eth)"| D["Decode workers"]
    G --> S["/stats & /health"]
```

`cpp/prefix_router.{hpp,cpp}` is a zero-dependency C++20 compressed radix tree. It compares prefixes with ARM64 NEON (and a scalar fallback on x86_64), tracks per-replica residency via a 64-bit bitmask, evicts leaves LRU-first, expires stale nodes by TTL, scores candidates with load penalties, and sheds hot spots.

`src/llm_router/router_native.py` wraps `build/libprefixrouter.{dylib,so}` with `ctypes` and keeps an equivalent pure-Python router (`PyRadixPrefixRouter`) in the same file. `src/llm_router/policies.py` provides five policies: `round_robin`, `least_inflight`, `kv_pressure`, `prefix_radix`, and `pd_disaggregated`. `src/llm_router/proxy.py` is a FastAPI and `httpx` reverse proxy that streams SSE chunks and forwards non-streaming JSON responses. `src/llm_router/mock_worker.py` runs localhost mock workers with prefix KV caching, LRU eviction, and FIFO queueing.

`scripts/run_colab.py` and `notebooks/colab_prefix_router.ipynb` launch two `vLLM` (or `llama-server`) workers on Colab Pro to compare `round_robin` against `prefix_radix`.

## How it was tested

`./build/test_router --bench` runs C++20 unit tests for edge splitting, partial matches (including NEON plus scalar tail lengths), leaf-first LRU eviction, TTL expiration, composite scoring, hot-spot shedding, and unhealthy replica skipping.

`tests/test_router_equiv.py` runs deterministic and 250-step randomized workloads to check that the C++20 and pure-Python routers agree on decisions, matched token counts, shedding flags, replica token counts, and scores.

The rest of `tests/` covers Gini and skew math, all five policies, mock worker KV cache hits and misses, streaming SSE proxy forwarding, two-hop PD forwarding, `inference-contract/v1` Pydantic validation, and partial or full report rendering.

CI (`.github/workflows/ci.yml`) compiles the C++20 library and test binary with `clang++ -std=c++20 -O3 -Wall -Wextra -Werror`, runs `ruff check .`, `ruff format --check .`, `mypy --strict src/`, and `pytest`, and parses `scripts/run_colab.py` and `notebooks/colab_prefix_router.ipynb`.

## Limits and failures seen

Calling C++20 through `ctypes` added enough overhead to beat the tree lookup itself. Inside C++20 (`results/cpp_microbench_raw.jsonl`), lookup takes under a microsecond across 10,000 cached prefixes. Through `ctypes` (`results/router_microbench.jsonl`), packing a Python sequence into a new `ctypes.c_uint64` array on every call made it slower than pure-Python `PyRadixPrefixRouter`. A zero-copy buffer binding or C++ HTTP ingress would drop that copy cost.

On this run (`load_avg_1m=61.64` on a shared MacBook), `pd_disaggregated` posted the lowest TTFT and TPOT on both workloads (`multi_turn_agent` P95 TTFT 72.9 ms, P50 TPOT 2.96 ms; `single_turn_chat` P95 TTFT 85.6 ms, P50 TPOT 2.99 ms). `prefix_radix` matched the 84.0% hit rate on `multi_turn_agent` but hit a P99 TTFT tail spike of 238.7 ms, pulling its SLA goodput slightly below `round_robin` (12.89 vs. 13.08 req/s). Those localhost HTTP numbers swing under shared-host contention, and the fixed 2-prefill, 2-decode split does not reflect real GPU scheduling.

Policy benchmarks use `mock_worker.py` (modeled prefill, cache-read, decode contention, and queueing delays) with no real GPU weights or KV tensors. Those rows carry `is_simulated=true` and do not represent GPU throughput. Likewise, `pd_disaggregated` uses an analytical bandwidth plus RTT formula (`131,072 bytes/token`) in place of real NVLink or RDMA transfers.

`scripts/run_colab.py` and `notebooks/colab_prefix_router.ipynb` passed local syntax and JSON checks (`py_compile` and JSON load), but have not run against real `vLLM` GPU workers.

C++20 and Python router lookup timings came from a shared Apple M3 laptop. Each row in `results/*.jsonl` records `load_avg_1m`.

The synthetic multi-turn agent trace, single-turn chat trace, and test fixtures were written by the coding assistant and have not been human-reviewed.

When clients omit `X-Chunk-Ids`, `tokenize_to_chunks()` splits on whitespace instead of running the backend model's BPE tokenizer, so block boundaries can drift slightly from real `vLLM` prefix blocks.

## Credits

MIT license (2026, Alpesh Shinde). The `inference-contract/v1` schema mirrors `llm-inference-benchmark`.
