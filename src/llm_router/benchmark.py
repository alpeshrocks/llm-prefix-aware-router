"""Reproducible localhost benchmarks for router latency, policies, and PD disaggregation."""

from __future__ import annotations

import asyncio
import json
import math
import os
import platform
import random
import socket
import time
from collections.abc import Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
import uvicorn

from llm_router.contract import (
    HardwareInfo,
    InferenceRecord,
    LatencyMetrics,
    MemoryMetrics,
    ModelInfo,
    QualityMetrics,
    RunConfig,
    utc_now_iso,
    write_jsonl,
)
from llm_router.mock_worker import MockWorkerConfig, create_mock_worker_app
from llm_router.policies import (
    DEFAULT_KV_BYTES_PER_TOKEN,
    INTERCONNECT_PRESETS,
    InterconnectName,
    PolicyName,
    compute_kv_transfer,
    gini_coefficient,
    max_to_mean_skew,
)
from llm_router.proxy import BackendTarget, GatewayConfig, create_gateway_app
from llm_router.router_native import RouterConfig, create_prefix_router
from llm_router.workload import TraceRequest, WorkloadKind, generate_trace

ALL_POLICIES: tuple[PolicyName, ...] = (
    "round_robin",
    "least_inflight",
    "kv_pressure",
    "prefix_radix",
    "pd_disaggregated",
)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.floor(pct * (len(s) - 1))))
    return float(s[idx])


def _load_avg_1m() -> float:
    try:
        return float(os.getloadavg()[0])
    except OSError:
        return 0.0


def _chip_label() -> str:
    machine = platform.machine() or "unknown"
    system = platform.system() or "unknown"
    return f"{system}-{machine}"


def _bind_ephemeral_socket() -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    sock.setblocking(False)
    return sock


@asynccontextmanager
async def running_asgi_server(app: Any) -> Any:
    """Run a FastAPI/ASGI app on an ephemeral localhost port inside this event loop."""
    sock = _bind_ephemeral_socket()
    port = sock.getsockname()[1]
    config = uvicorn.Config(
        app=app,
        host="127.0.0.1",
        port=port,
        log_level="error",
        access_log=False,
        lifespan="on",
    )
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        while not server.started:
            if task.done():
                exc = task.exception()
                raise RuntimeError(f"Server failed to start: {exc}") from exc
            await asyncio.sleep(0.01)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        try:
            await asyncio.wait_for(task, timeout=5.0)
        except TimeoutError:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        sock.close()


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def run_router_microbench(
    *,
    cache_sizes: tuple[int, ...] = (1_000, 10_000),
    lookups: int = 3_000,
    num_replicas: int = 4,
    seed: int = 42,
    out_path: Path | None = None,
) -> list[InferenceRecord]:
    """Measure real C++20 vs pure-Python radix router decision latency on host CPU."""
    rng = random.Random(seed)
    records: list[InferenceRecord] = []
    hw_load = _load_avg_1m()
    chip = _chip_label()

    shared_len = 32
    total_len = 96
    templates = [[_splitmix64((t + 1) * 10_000 + i) for i in range(shared_len)] for t in range(16)]

    for n_prefixes in cache_sizes:
        corpus: list[list[int]] = []
        for p in range(n_prefixes):
            tmpl = templates[p % len(templates)]
            tail = [_splitmix64(p * 256 + i + 1_000_000) for i in range(shared_len, total_len)]
            corpus.append(tmpl + tail)

        queries: list[list[int]] = []
        for i in range(lookups):
            bucket = i % 10
            if bucket < 7:
                queries.append(corpus[rng.randrange(n_prefixes)])
            elif bucket < 9:
                tmpl = templates[rng.randrange(len(templates))]
                tail = [_splitmix64(0xBEEF0000 + i * 128 + k) for k in range(shared_len, total_len)]
                queries.append(tmpl + tail)
            else:
                queries.append([_splitmix64(0xCAFE0000 + i * 128 + k) for k in range(total_len)])

        kv = [0.25, 0.45, 0.30, 0.60][:num_replicas]
        q = [0.0, 2.0, 1.0, 3.0][:num_replicas]
        healthy = [True] * num_replicas

        backends: list[Literal["cpp20", "python"]] = ["python"]
        try:
            probe = create_prefix_router(num_replicas, backend="cpp20")
            del probe
            backends.insert(0, "cpp20")
        except (FileNotFoundError, OSError):
            pass

        decisions_by_backend: dict[str, list[tuple[int, int, bool]]] = {}
        for backend in backends:
            cfg = RouterConfig(
                alpha=2.0,
                beta=1.0,
                gamma=0.2,
                max_tokens_per_replica=2_000_000,
                ttl_ns=0,
                max_kv_pressure=0.90,
                max_queue_depth=8.0,
            )
            router = create_prefix_router(num_replicas, config=cfg, backend=backend)
            for p, seq in enumerate(corpus):
                router.insert(p % num_replicas, seq, p + 1)

            # Warmup
            for i in range(min(100, lookups)):
                router.route(queries[i], kv, q, healthy, n_prefixes + 10)

            lat_us: list[float] = []
            hits = 0
            decisions: list[tuple[int, int, bool]] = []
            for q_seq in queries:
                t0 = time.perf_counter_ns()
                dec = router.route(q_seq, kv, q, healthy, n_prefixes + 10)
                t1 = time.perf_counter_ns()
                lat_us.append((t1 - t0) / 1000.0)
                hits += dec.matched_tokens
                decisions.append((dec.replica_id, dec.matched_tokens, dec.shedded))

            decisions_by_backend[backend] = decisions
            st = router.get_stats()
            p50 = _percentile(lat_us, 0.50)
            p95 = _percentile(lat_us, 0.95)
            p99 = _percentile(lat_us, 0.99)
            mean_hit = hits / max(1, lookups * total_len)

            rec = InferenceRecord(
                run_id=f"microbench-{backend}-{n_prefixes}",
                timestamp_utc=utc_now_iso(),
                hardware=HardwareInfo(
                    device="cpu",
                    chip_or_gpu=chip,
                    memory_gb=16.0,
                    theoretical_bw_gbps=100.0,
                    load_avg_1m=hw_load,
                    is_simulated=False,
                ),
                model=ModelInfo(
                    name="radix-router-microbench",
                    params_m=1.0,
                    weight_bits=32.0,
                    kv_bits=16.0,
                    backend="pytorch" if backend == "python" else "llama.cpp",
                ),
                config=RunConfig(
                    method=f"router_{backend}",
                    context_len=total_len,
                    batch_size=1,
                    seed=seed,
                    extra={
                        "engine": backend,
                        "cached_prefixes": n_prefixes,
                        "lookups": lookups,
                        "total_nodes": st.total_nodes,
                        "lookup_us_p50": p50,
                        "lookup_us_p95": p95,
                        "lookup_us_p99": p99,
                        "mean_hit_ratio": mean_hit,
                        "measurement_kind": "real_cpu_host",
                    },
                ),
                latency=LatencyMetrics(
                    ttft_ms_p50=p50 / 1000.0,
                    ttft_ms_p95=p95 / 1000.0,
                ),
            )
            records.append(rec)

        if "cpp20" in decisions_by_backend and "python" in decisions_by_backend:
            assert decisions_by_backend["cpp20"] == decisions_by_backend["python"], (
                "C++20 and pure-Python radix routers diverged during microbenchmark"
            )

    if out_path is not None:
        write_jsonl(out_path, records)
    return records


@dataclass(slots=True)
class RequestObservation:
    """Client-side latency observation for one streaming SSE request."""

    request_id: str
    ttft_ms: float
    tpot_ms: float
    total_ms: float
    tokens: int
    ok: bool
    hit_ratio_est: float = 0.0
    shedded: bool = False
    kv_transfer_ms: float = 0.0


async def _send_sse_request(
    client: httpx.AsyncClient,
    gateway_url: str,
    req: TraceRequest,
) -> RequestObservation:
    payload = {
        "model": "mock-llama-3-8b",
        "messages": list(req.messages),
        "max_tokens": req.output_tokens,
        "stream": True,
    }
    headers = {
        "X-Request-Id": req.request_id,
        "X-Session-Id": req.session_id,
        "X-Prompt-Tokens": str(req.prompt_tokens),
        "X-Chunk-Ids": ",".join(str(c) for c in req.chunk_ids),
    }
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    last_tok_t: float | None = None
    tokens = 0
    hit_ratio = 0.0
    shedded = False
    kv_ms = 0.0

    try:
        async with client.stream(
            "POST",
            f"{gateway_url}/v1/chat/completions",
            json=payload,
            headers=headers,
        ) as resp:
            if resp.status_code != 200:
                total_ms = (time.perf_counter() - t0) * 1000.0
                return RequestObservation(
                    request_id=req.request_id,
                    ttft_ms=total_ms,
                    tpot_ms=total_ms,
                    total_ms=total_ms,
                    tokens=0,
                    ok=False,
                )
            hit_ratio = float(resp.headers.get("x-gateway-hit-ratio", "0.0"))
            shedded = resp.headers.get("x-gateway-shedded", "0") == "1"
            kv_ms = float(resp.headers.get("x-gateway-kv-transfer-ms", "0.0"))
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                obj = json.loads(data_str)
                choices = obj.get("choices", [])
                if not choices:
                    continue
                delta = choices[0].get("delta", {})
                if delta.get("content"):
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    last_tok_t = now
                    tokens += 1
        t_end = time.perf_counter()
        if first_tok_t is None:
            return RequestObservation(
                request_id=req.request_id,
                ttft_ms=(t_end - t0) * 1000.0,
                tpot_ms=0.0,
                total_ms=(t_end - t0) * 1000.0,
                tokens=0,
                ok=False,
            )
        ttft_ms = (first_tok_t - t0) * 1000.0
        total_ms = (t_end - t0) * 1000.0
        decode_window_ms = ((last_tok_t or t_end) - first_tok_t) * 1000.0
        tpot_ms = decode_window_ms / max(1, tokens - 1) if tokens > 1 else 0.0
        return RequestObservation(
            request_id=req.request_id,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            total_ms=total_ms,
            tokens=tokens,
            ok=True,
            hit_ratio_est=hit_ratio,
            shedded=shedded,
            kv_transfer_ms=kv_ms,
        )
    except httpx.HTTPError:
        total_ms = (time.perf_counter() - t0) * 1000.0
        return RequestObservation(
            request_id=req.request_id,
            ttft_ms=total_ms,
            tpot_ms=total_ms,
            total_ms=total_ms,
            tokens=0,
            ok=False,
        )


async def _run_one_policy(
    policy: PolicyName,
    workload: WorkloadKind,
    trace: list[TraceRequest],
    *,
    num_workers: int = 4,
    interconnect: InterconnectName = "nvlink",
    sla_ttft_ms: float = 200.0,
    sla_tpot_ms: float = 12.0,
    seed: int = 42,
) -> InferenceRecord:
    """Spin up 4 localhost mock workers + gateway and replay an open-loop Poisson trace."""
    hw_load = _load_avg_1m()
    chip = _chip_label()

    worker_configs: list[MockWorkerConfig] = []
    for i in range(num_workers):
        if policy == "pd_disaggregated":
            role: Literal["unified", "prefill", "decode"] = "prefill" if i < 2 else "decode"
            # Disaggregated prefill workers specialize in compute; decode workers hold more slots.
            cfg = MockWorkerConfig(
                worker_id=i,
                role=role,
                kv_capacity_tokens=65_536,
                prefill_tok_s=18_000.0 if role == "prefill" else 12_000.0,
                cache_read_tok_s=220_000.0,
                base_ttft_ms=4.0,
                tpot_ms=2.6 if role == "decode" else 3.0,
                max_concurrent=2 if role == "prefill" else 4,
                contention_alpha=0.18 if role == "decode" else 0.25,
            )
        else:
            cfg = MockWorkerConfig(
                worker_id=i,
                role="unified",
                kv_capacity_tokens=65_536,
                prefill_tok_s=12_000.0,
                cache_read_tok_s=200_000.0,
                base_ttft_ms=5.0,
                tpot_ms=3.0,
                max_concurrent=2,
                contention_alpha=0.25,
            )
        worker_configs.append(cfg)

    worker_apps = [create_mock_worker_app(c) for c in worker_configs]

    async def _run_stack(
        urls: list[str],
    ) -> tuple[list[RequestObservation], dict[str, Any], list[dict[str, Any]], float]:
        targets = tuple(
            BackendTarget(url=u, role=c.role, kv_capacity_tokens=c.kv_capacity_tokens)
            for u, c in zip(urls, worker_configs, strict=True)
        )
        gw_cfg = GatewayConfig(
            workers=targets,
            policy=policy,
            interconnect=interconnect,
            router_config=RouterConfig(
                alpha=2.5,
                beta=0.8,
                gamma=0.2,
                max_tokens_per_replica=4_096,
                ttl_ns=0,
                max_kv_pressure=0.92,
                max_queue_depth=6.0,
            ),
            router_backend="auto",
            poll_worker_metrics=True,
        )
        gw_app = create_gateway_app(gw_cfg)
        async with running_asgi_server(gw_app) as gw_url:
            limits = httpx.Limits(max_connections=128, max_keepalive_connections=64)
            async with httpx.AsyncClient(timeout=30.0, limits=limits) as client:
                t_start = time.perf_counter()

                async def _dispatch(item: TraceRequest) -> RequestObservation:
                    delay = item.arrival_s - (time.perf_counter() - t_start)
                    if delay > 0:
                        await asyncio.sleep(delay)
                    return await _send_sse_request(client, gw_url, item)

                observations = await asyncio.gather(*(_dispatch(item) for item in trace))
                wall_s = max(1e-6, time.perf_counter() - t_start)
                gw_stats = (await client.get(f"{gw_url}/stats")).json()
                worker_metrics = [(await client.get(f"{u}/metrics")).json() for u in urls]
        return list(observations), gw_stats, worker_metrics, wall_s

    async def _nest(
        idx: int, urls: list[str]
    ) -> tuple[list[RequestObservation], dict[str, Any], list[dict[str, Any]], float]:
        if idx >= len(worker_apps):
            return await _run_stack(urls)
        async with running_asgi_server(worker_apps[idx]) as url:
            return await _nest(idx + 1, [*urls, url])

    observations, gw_stats, worker_metrics, wall_s = await _nest(0, [])

    ok_obs = [o for o in observations if o.ok]
    ttfts = [o.ttft_ms for o in ok_obs]
    tpots = [o.tpot_ms for o in ok_obs]
    sla_ok = [o for o in ok_obs if o.ttft_ms <= sla_ttft_ms and o.tpot_ms <= sla_tpot_ms]

    total_prefill_cached = sum(int(m["prefill_tokens_cached"]) for m in worker_metrics)
    total_prefill_computed = sum(int(m["prefill_tokens_computed"]) for m in worker_metrics)
    total_prefill = total_prefill_cached + total_prefill_computed
    true_hit_rate = total_prefill_cached / total_prefill if total_prefill > 0 else 0.0

    # For PD, balance across prefill pool and decode pool separately as well as overall.
    req_counts = [float(m["requests_total"]) for m in worker_metrics]
    gini = gini_coefficient(req_counts)
    skew = max_to_mean_skew(req_counts)
    avg_prompt = sum(r.prompt_tokens for r in trace) / max(1, len(trace))
    decode_tok_s = sum(o.tokens for o in ok_obs) / wall_s
    prefill_tok_s = total_prefill / wall_s
    goodput_rps = len(sla_ok) / wall_s
    kv_transfer_avg_ms = sum(o.kv_transfer_ms for o in ok_obs) / len(ok_obs) if ok_obs else 0.0

    return InferenceRecord(
        run_id=f"policy-{workload}-{policy}",
        timestamp_utc=utc_now_iso(),
        hardware=HardwareInfo(
            device="simulated",
            chip_or_gpu=f"localhost-mock-4w ({chip})",
            memory_gb=16.0,
            theoretical_bw_gbps=100.0,
            load_avg_1m=hw_load,
            is_simulated=True,
        ),
        model=ModelInfo(
            name="mock-llama-3-8b",
            params_m=8000.0,
            weight_bits=16.0,
            kv_bits=16.0,
            backend="fake",
        ),
        config=RunConfig(
            method=policy,
            context_len=round(avg_prompt),
            batch_size=1,
            seed=seed,
            extra={
                "workload": workload,
                "num_requests": len(trace),
                "ok_requests": len(ok_obs),
                "sla_ok_requests": len(sla_ok),
                "sla_ttft_ms": sla_ttft_ms,
                "sla_tpot_ms": sla_tpot_ms,
                "prefix_cache_hit_rate": true_hit_rate,
                "load_gini": gini,
                "load_max_mean_skew": skew,
                "ttft_ms_p99": _percentile(ttfts, 0.99),
                "router_backend": gw_stats["router_backend"],
                "router_latency_us_p50": gw_stats["router_latency_us"]["p50"],
                "router_latency_us_p95": gw_stats["router_latency_us"]["p95"],
                "router_latency_us_p99": gw_stats["router_latency_us"]["p99"],
                "total_shedded": gw_stats["total_shedded"],
                "interconnect": interconnect if policy == "pd_disaggregated" else None,
                "avg_kv_transfer_ms": kv_transfer_avg_ms,
                "wall_s": wall_s,
                "worker_requests": [int(m["requests_total"]) for m in worker_metrics],
                "measurement_kind": "simulated_localhost_http_sse",
            },
        ),
        quality=QualityMetrics(
            suite=workload,
            metric="prefix_cache_hit_rate",
            value=true_hit_rate,
            n=len(ok_obs),
        ),
        latency=LatencyMetrics(
            ttft_ms_p50=_percentile(ttfts, 0.50),
            ttft_ms_p95=_percentile(ttfts, 0.95),
            tpot_ms_p50=_percentile(tpots, 0.50),
            tpot_ms_p95=_percentile(tpots, 0.95),
            prefill_tok_s=prefill_tok_s,
            decode_tok_s=decode_tok_s,
            goodput_rps=goodput_rps,
        ),
    )


async def run_policy_comparison(
    *,
    num_requests: int = 80,
    arrival_rps: float = 14.0,
    output_tokens: int = 12,
    seed: int = 42,
    out_path: Path | None = None,
) -> list[InferenceRecord]:
    """Compare all 5 routing policies on multi-turn agent and single-turn chat traces."""
    workloads: tuple[WorkloadKind, ...] = ("multi_turn_agent", "single_turn_chat")
    records: list[InferenceRecord] = []

    for wl in workloads:
        trace = generate_trace(
            wl,
            num_requests=num_requests,
            arrival_rps=arrival_rps,
            seed=seed,
            output_tokens=output_tokens,
        )
        for policy in ALL_POLICIES:
            rec = await _run_one_policy(
                policy,
                wl,
                trace,
                num_workers=4,
                interconnect="nvlink",
                seed=seed,
            )
            records.append(rec)

    if out_path is not None:
        write_jsonl(out_path, records)
    return records


def run_pd_disagg_sweep(
    *,
    prompt_lengths: tuple[int, ...] = (512, 2048, 4096, 8192),
    interconnects: tuple[InterconnectName, ...] = ("nvlink", "infiniband", "ethernet"),
    kv_bytes_per_token: int = DEFAULT_KV_BYTES_PER_TOKEN,
    prefill_tok_s: float = 18_000.0,
    cache_hit_ratio: float = 0.70,
    seed: int = 42,
    out_path: Path | None = None,
) -> list[InferenceRecord]:
    """Analytical KV-transfer sweep comparing PD disaggregation interconnects vs prompt length."""
    hw_load = _load_avg_1m()
    chip = _chip_label()
    records: list[InferenceRecord] = []

    for ctx_len in prompt_lengths:
        uncached_tokens = ctx_len * (1.0 - cache_hit_ratio)
        prefill_ms = (uncached_tokens / prefill_tok_s) * 1000.0
        for ic in interconnects:
            kv_bytes, transfer_ms = compute_kv_transfer(
                ctx_len,
                kv_bytes_per_token=kv_bytes_per_token,
                interconnect=ic,
            )
            spec = INTERCONNECT_PRESETS[ic]
            est_ttft_ms = prefill_ms + transfer_ms
            transfer_share = transfer_ms / max(est_ttft_ms, 1e-6)
            records.append(
                InferenceRecord(
                    run_id=f"pd-sweep-{ic}-{ctx_len}",
                    timestamp_utc=utc_now_iso(),
                    hardware=HardwareInfo(
                        device="simulated",
                        chip_or_gpu=f"analytical-{ic} ({chip})",
                        memory_gb=80.0,
                        theoretical_bw_gbps=spec.effective_bw_gbps,
                        load_avg_1m=hw_load,
                        is_simulated=True,
                    ),
                    model=ModelInfo(
                        name="llama-3-8b-fp16-gqa-analytical",
                        params_m=8000.0,
                        weight_bits=16.0,
                        kv_bits=16.0,
                        backend="fake",
                    ),
                    config=RunConfig(
                        method=f"pd_{ic}",
                        context_len=ctx_len,
                        batch_size=1,
                        seed=seed,
                        extra={
                            "interconnect": ic,
                            "effective_bw_gbps": spec.effective_bw_gbps,
                            "base_rtt_ms": spec.base_rtt_ms,
                            "kv_transfer_bytes": kv_bytes,
                            "kv_transfer_mb": kv_bytes / (1024 * 1024),
                            "kv_transfer_ms": transfer_ms,
                            "prefill_compute_ms": prefill_ms,
                            "transfer_share_of_ttft": transfer_share,
                            "assumed_prefix_hit_ratio": cache_hit_ratio,
                            "measurement_kind": "analytical_model",
                        },
                    ),
                    latency=LatencyMetrics(
                        ttft_ms_p50=est_ttft_ms,
                        prefill_tok_s=prefill_tok_s,
                    ),
                    memory=MemoryMetrics(
                        kv_bytes_per_token=float(kv_bytes_per_token),
                        achieved_bw_gbps=spec.effective_bw_gbps,
                    ),
                )
            )

    if out_path is not None:
        write_jsonl(out_path, records)
    return records


def run_all_benchmarks(results_dir: Path | None = None) -> dict[str, Path]:
    """Run all three benchmark suites and write validated ``inference-contract/v1`` JSONL."""
    out_dir = results_dir if results_dir is not None else Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    micro_path = out_dir / "router_microbench.jsonl"
    policy_path = out_dir / "policy_comparison.jsonl"
    pd_path = out_dir / "pd_disagg.jsonl"

    run_router_microbench(out_path=micro_path)
    asyncio.run(run_policy_comparison(out_path=policy_path))
    run_pd_disagg_sweep(out_path=pd_path)

    return {
        "router_microbench": micro_path,
        "policy_comparison": policy_path,
        "pd_disagg": pd_path,
    }
