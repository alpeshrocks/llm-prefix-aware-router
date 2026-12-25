# Design notes

## Goals

`llm-prefix-aware-router` pairs a zero-dependency C++20 radix-prefix routing engine with a Python `asyncio` OpenAI-compatible SSE reverse proxy. It targets two serving bottlenecks. First, naive load balancers scatter multi-turn agent requests sharing a system prompt and repository context across workers, which wastes prefill compute and fragments prefix KV caches. Second, long prompts stall in-flight decode tokens on shared replicas. Splitting prefill and decode pools isolates those compute spikes and exposes the KV-transfer cost explicitly.

## Architecture

### 1. C++20 radix-prefix engine (`cpp/prefix_router.{hpp,cpp}`)

The router stores prefixes in a flat arena-allocated compressed radix tree (`std::vector<Node>` with freelist recycling) indexed by 64-bit token or chunk IDs. On ARM64, prefix comparison uses NEON (`vceqq_u64`), guarded by `#if defined(__aarch64__)` with a portable scalar loop for x86_64 and Linux CI.

Each node tracks residency across 1 to 64 replicas via a 64-bit `cached_mask` bitmask. Eviction is leaf-first LRU per replica: when `replica_tokens[r] > max_tokens_per_replica`, the router drops the oldest node that has no cached child on replica `r`, keeping cached prefixes closed upward. Entries older than `ttl_ns` are ignored during matching and purged by `pr_evict_expired`.

Replicas are ranked with a composite score:
`score[r] = alpha * (matched_tokens[r] / query_len) - beta * kv_pressure[r] - gamma * queue_depth[r]`.

If any healthy replica stays below both `max_kv_pressure` and `max_queue_depth`, replicas at or above either threshold are shed. When every healthy replica is overloaded, the router picks the least-loaded one. Ties break deterministically by higher score, higher matched tokens, lower KV pressure, lower queue depth, and lower replica ID.

A C ABI (`extern "C"`) is built into `build/libprefixrouter.{dylib,so}` and called through `ctypes` in `src/llm_router/router_native.py`. `PyRadixPrefixRouter` in the same file mirrors every invariant in pure Python for differential testing and environments without the shared library.

### 2. Routing policies (`src/llm_router/policies.py`)

Five policies implement the `RoutingPolicy` interface. `round_robin` cycles through healthy workers. `least_inflight` selects the healthy worker with the fewest active or queued requests. `kv_pressure` selects the healthy worker with the lowest KV cache utilization. `prefix_radix` uses the C++20 radix engine (or the Python fallback) for prefix affinity, composite scoring, and hot-spot shedding.

`pd_disaggregated` splits requests across two pools. Prefill hops go to a prefill pool via prefix radix affinity. Decode hops go to a decode pool by lowest KV pressure and inflight count. The policy computes KV-transfer size (`prompt_tokens * kv_bytes_per_token`) and an analytical link delay (`base_rtt_ms + bytes / effective_bw_gbps`) for NVLink (360 GB/s), InfiniBand (42 GB/s), and Ethernet (10 GB/s).

### 3. OpenAI-compatible SSE proxy (`src/llm_router/proxy.py`)

The proxy uses FastAPI and `httpx.AsyncClient` to forward `/v1/chat/completions` (`stream: true` SSE and `stream: false` JSON) to `vLLM`, `llama-server`, `Ollama`, or `mock_worker`. `/health` reports backend status, and `/stats` reports per-worker request counts, Gini coefficient, max/mean skew, router latency percentiles, shedded count, estimated prefix hit ratio, and PD KV-transfer totals. Worker `/metrics` polling is throttled to at most once every 20 ms to avoid burst storms.

Under `pd_disaggregated`, the proxy runs two hops: a non-streaming prefill call to the chosen prefill worker (passing the modeled transfer delay in `X-KV-Transfer-Ms`), then the streaming or non-streaming decode call.

### 4. Mock worker (`src/llm_router/mock_worker.py`)

The localhost mock worker simulates chained-hash chunk prefix KV caching with bounded capacity and LRU eviction. Uncached suffix tokens are billed at `prefill_tok_s`, and cached prefix tokens at `cache_read_tok_s`. FIFO concurrency queueing uses `asyncio.Semaphore` with mild contention scaling on prefill and decode steps. `/metrics` returns exact `prefill_tokens_cached`, `prefill_tokens_computed`, `kv_pressure`, and `queue_depth` values.

### 5. Result schema (`src/llm_router/contract.py`)

`contract.py` matches the frozen `inference-contract/v1` Pydantic v2 schema from `llm-inference-benchmark`, with `RepoName` updated to include `"llm-prefix-aware-router"`. Each JSONL file keeps real CPU measurements (`is_simulated=false`) separate from mock-worker HTTP benchmarks and analytical PD models (`is_simulated=true`).
