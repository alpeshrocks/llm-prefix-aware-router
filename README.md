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
| C++20 native (`build/test_router`) | 10000 | 10017 | 0.500 | 1.250 | 1.792 | 74.9% | 10.20 |
| C++20 (`ctypes`) | 1000 | 1017 | 21.334 | 113.417 | 546.083 | 75.1% | 26.01 |
| Pure Python | 1000 | 1017 | 13.500 | 39.959 | 88.167 | 75.1% | 26.01 |
| C++20 (`ctypes`) | 10000 | 10017 | 26.333 | 36.083 | 139.459 | 74.8% | 26.01 |
| Pure Python | 10000 | 10017 | 16.750 | 26.791 | 70.500 | 74.8% | 26.01 |

### 2. Simulated 4-worker localhost HTTP SSE policy comparison (`is_simulated=true`)

All 5 policies replayed the same seeded open-loop Poisson traces against mock workers with an SLA of TTFT <= 200 ms and TPOT <= 12 ms. Timings are simulated.

| Workload | Policy | Hit Rate | TTFT P50 (ms) | TTFT P95 (ms) | TTFT P99 (ms) | TPOT P50 (ms) | Goodput (req/s) | Gini | Max/Mean Skew | Router P50 (us) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `multi_turn_agent` | `round_robin` | 53.9% | 91.3 | 172.6 | 193.9 | 3.49 | 12.88 | 0.000 | 1.00x | 8.4 |
| `multi_turn_agent` | `least_inflight` | 62.2% | 68.2 | 149.8 | 164.3 | 3.55 | 13.05 | 0.344 | 1.90x | 8.1 |
| `multi_turn_agent` | `kv_pressure` | 56.7% | 80.9 | 152.3 | 172.8 | 3.58 | 13.08 | 0.037 | 1.10x | 7.9 |
| `multi_turn_agent` | `prefix_radix` | 84.0% | 36.7 | 87.7 | 135.5 | 3.56 | 13.21 | 0.044 | 1.10x | 94.7 |
| `multi_turn_agent` | `pd_disaggregated` | 84.0% | 35.5 | 94.1 | 99.8 | 3.04 | 13.24 | 0.131 | 1.35x | 79.7 |
| `single_turn_chat` | `round_robin` | 5.9% | 96.3 | 116.3 | 118.5 | 3.48 | 15.28 | 0.000 | 1.00x | 6.4 |
| `single_turn_chat` | `least_inflight` | 5.9% | 93.3 | 111.7 | 112.4 | 3.40 | 15.29 | 0.231 | 1.50x | 6.7 |
| `single_turn_chat` | `kv_pressure` | 5.9% | 96.5 | 116.4 | 198.9 | 3.52 | 15.03 | 0.000 | 1.00x | 7.9 |
| `single_turn_chat` | `prefix_radix` | 5.9% | 96.3 | 112.2 | 114.5 | 3.51 | 15.27 | 0.000 | 1.00x | 45.5 |
| `single_turn_chat` | `pd_disaggregated` | 6.1% | 75.0 | 91.0 | 94.8 | 2.99 | 15.37 | 0.066 | 1.18x | 57.7 |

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

### 4. Live Colab GPU 2-worker vLLM benchmark (`Tesla T4`, `is_simulated=false`)

Source: `results/colab/*.jsonl`. Measured over HTTP SSE against live vLLM workers.

| Policy | TTFT P50 (ms) | TTFT P95 (ms) | TPOT P50 (ms) | Goodput (req/s) | Router P50 (us) |
|---|---:|---:|---:|---:|---:|
| `round_robin` | 279.8 | 1584.9 | 73.85 | 2.88 | 17.0 |
| `prefix_radix` | 232.8 | 391.5 | 70.29 | 2.86 | 91.6 |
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

On the latest simulated 4-worker run (`load_avg_1m=26.01` on a shared MacBook), `prefix_radix` matched the 84.0% hit rate on `multi_turn_agent` and cut TTFT P50 from 91.3 to 36.7 ms (P95 172.6 to 87.7 ms), while `pd_disaggregated` posted the lowest P99 TTFT (99.8 ms) and TPOT (3.04 ms) on both workloads. Localhost HTTP numbers swing under shared-host contention, and the fixed 2-prefill, 2-decode split does not reflect real GPU scheduling.

Policy benchmarks use `mock_worker.py` (modeled prefill, cache-read, decode contention, and queueing delays) with no real GPU weights or KV tensors. Those rows carry `is_simulated=true` and do not represent GPU throughput. Likewise, `pd_disaggregated` uses an analytical bandwidth plus RTT formula (`131,072 bytes/token`) in place of real NVLink or RDMA transfers.

The live Colab GPU run in `results/colab/colab_live.jsonl` launched two sequential `vLLM` workers serving `Qwen/Qwen2.5-0.5B-Instruct` on one 15 GiB Tesla T4 (`--max-model-len 1024 --max-num-seqs 8 --enforce-eager`). Running two `1.5B` workers simultaneously on one 15 GiB T4 failed during KV cache planning because both workers spiked warmup memory at once.

C++20 and Python router lookup timings came from a shared Apple M3 laptop. Each row in `results/*.jsonl` records `load_avg_1m`.

The synthetic multi-turn agent trace, single-turn chat trace, and test fixtures were written by the coding assistant and have not been human-reviewed.

When clients omit `X-Chunk-Ids`, `tokenize_to_chunks()` splits on whitespace instead of running the backend model's BPE tokenizer, so block boundaries can drift slightly from real `vLLM` prefix blocks.

## Credits

MIT license (2026, Alpesh Shinde). The `inference-contract/v1` schema mirrors `llm-inference-benchmark`.
