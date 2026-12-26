"""Turnkey Colab Pro benchmark launching 2 real LLM workers behind llm-prefix-aware-router.

Supports ``vllm``, ``llama-server``, or ``mock`` workers on distinct localhost ports
and benchmarks ``round_robin`` vs ``prefix_radix`` live over OpenAI-compatible HTTP SSE.

Usage (Colab Pro GPU):
    python scripts/run_colab.py --backend vllm --model Qwen/Qwen2.5-1.5B-Instruct \
        --ports 8001 8002 --requests 60 --arrival-rps 4.0
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from llm_router.benchmark import running_asgi_server  # noqa: E402
from llm_router.contract import (  # noqa: E402
    HardwareInfo,
    InferenceRecord,
    LatencyMetrics,
    ModelInfo,
    RunConfig,
    utc_now_iso,
    write_jsonl,
)
from llm_router.policies import PolicyName, gini_coefficient  # noqa: E402
from llm_router.proxy import BackendTarget, GatewayConfig, create_gateway_app  # noqa: E402
from llm_router.workload import TraceRequest, generate_multi_turn_agent_trace  # noqa: E402


def _wait_for_health(urls: list[str], timeout_s: float = 420.0) -> None:
    deadline = time.time() + timeout_s
    with httpx.Client(timeout=5.0) as client:
        for url in urls:
            while time.time() < deadline:
                try:
                    resp = client.get(f"{url}/health")
                    if resp.status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(2.0)
            else:
                raise TimeoutError(f"Worker {url} did not become healthy within {timeout_s}s")


def _detect_gpu_info(backend_label: str) -> tuple[str, float, float]:
    if backend_label == "vllm":
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                name_raw, mem_raw = [part.strip() for part in out.splitlines()[0].split(",", 1)]
                mem_gb = round(float(mem_raw) / 1024.0, 2)
                bw_map = {"T4": 320.0, "L4": 300.0, "A100": 2039.0}
                bw = next((v for k, v in bw_map.items() if k in name_raw), 320.0)
                return name_raw, mem_gb, bw
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return f"colab-{backend_label}", 16.0, 320.0


def _launch_worker(args: argparse.Namespace, idx: int, port: int) -> subprocess.Popen[bytes]:
    if args.backend == "vllm":
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpus[idx % len(args.gpus)])
        cmd = [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            args.model,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--max-model-len",
            str(args.max_model_len),
            "--max-num-seqs",
            str(args.max_num_seqs),
            "--gpu-memory-utilization",
            str(args.gpu_memory_utilization),
            "--enable-prefix-caching",
        ]
        if args.enforce_eager:
            cmd.append("--enforce-eager")
        return subprocess.Popen(cmd, env=env)
    if args.backend == "llama-server":
        cmd = [
            "llama-server",
            "--model",
            args.model,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--ctx-size",
            str(args.max_model_len),
        ]
        return subprocess.Popen(cmd)
    raise ValueError(f"Unsupported backend for subprocess launch: {args.backend}")


async def _send_openai_sse(
    client: httpx.AsyncClient,
    gateway_url: str,
    model_name: str,
    req: TraceRequest,
) -> dict[str, Any]:
    payload = {
        "model": model_name,
        "messages": list(req.messages),
        "max_tokens": req.output_tokens,
        "stream": True,
        "temperature": 0.0,
    }
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    last_tok_t: float | None = None
    tokens = 0
    ok = False
    async with client.stream(
        "POST",
        f"{gateway_url}/v1/chat/completions",
        json=payload,
        headers={"X-Session-Id": req.session_id, "X-Request-Id": req.request_id},
    ) as resp:
        ok = resp.status_code == 200
        if ok:
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                obj = json.loads(data_str)
                choices = obj.get("choices", [])
                if choices and choices[0].get("delta", {}).get("content"):
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    last_tok_t = now
                    tokens += 1
    t_end = time.perf_counter()
    ttft_ms = ((first_tok_t or t_end) - t0) * 1000.0
    tpot_ms = (
        (((last_tok_t or t_end) - (first_tok_t or t_end)) * 1000.0) / max(1, tokens - 1)
        if tokens > 1
        else 0.0
    )
    return {"ok": ok and tokens > 0, "ttft_ms": ttft_ms, "tpot_ms": tpot_ms, "tokens": tokens}


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(p * (len(s) - 1)))
    return s[idx]


async def _benchmark_policy(
    urls: list[str],
    policy: PolicyName,
    model_name: str,
    trace: list[TraceRequest],
    backend_label: str,
    seed: int,
) -> InferenceRecord:
    targets = tuple(BackendTarget(url=u, role="unified") for u in urls)
    app = create_gateway_app(
        GatewayConfig(
            workers=targets,
            policy=policy,
            poll_worker_metrics=False,
        )
    )
    async with running_asgi_server(app) as gw_url, httpx.AsyncClient(timeout=120.0) as client:
        t_start = time.perf_counter()

        async def _dispatch(item: TraceRequest) -> dict[str, Any]:
            delay = item.arrival_s - (time.perf_counter() - t_start)
            if delay > 0:
                await asyncio.sleep(delay)
            return await _send_openai_sse(client, gw_url, model_name, item)

        obs = await asyncio.gather(*(_dispatch(item) for item in trace))
        wall_s = max(1e-6, time.perf_counter() - t_start)
        gw_stats = (await client.get(f"{gw_url}/stats")).json()

    ok_obs = [o for o in obs if o["ok"]]
    ttfts = [float(o["ttft_ms"]) for o in ok_obs]
    tpots = [float(o["tpot_ms"]) for o in ok_obs]
    counts = [float(c) for c in gw_stats["worker_requests"]]
    load_1m = float(os.getloadavg()[0]) if hasattr(os, "getloadavg") else 0.0

    gpu_name, gpu_mem_gb, gpu_bw_gbps = _detect_gpu_info(backend_label)
    params_m = 500.0 if "0.5B" in model_name else 1500.0
    return InferenceRecord(
        run_id=f"colab-{backend_label}-{policy}",
        timestamp_utc=utc_now_iso(),
        hardware=HardwareInfo(
            device="cuda" if backend_label == "vllm" else "cpu",
            chip_or_gpu=gpu_name,
            memory_gb=gpu_mem_gb,
            theoretical_bw_gbps=gpu_bw_gbps,
            load_avg_1m=load_1m,
            is_simulated=False,
        ),
        model=ModelInfo(
            name=model_name,
            params_m=params_m,
            weight_bits=16.0,
            kv_bits=16.0,
            backend="vllm" if backend_label == "vllm" else "llama.cpp",
        ),
        config=RunConfig(
            method=policy,
            context_len=round(sum(r.prompt_tokens for r in trace) / max(1, len(trace))),
            batch_size=1,
            seed=seed,
            extra={
                "workers": len(urls),
                "ok_requests": len(ok_obs),
                "total_requests": len(trace),
                "load_gini": gini_coefficient(counts),
                "router_backend": gw_stats["router_backend"],
                "router_latency_us_p50": gw_stats["router_latency_us"]["p50"],
                "wall_s": wall_s,
                "measurement_kind": "live_colab_http_sse",
            },
        ),
        latency=LatencyMetrics(
            ttft_ms_p50=_pct(ttfts, 0.50),
            ttft_ms_p95=_pct(ttfts, 0.95),
            tpot_ms_p50=_pct(tpots, 0.50),
            tpot_ms_p95=_pct(tpots, 0.95),
            goodput_rps=len(ok_obs) / wall_s,
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Live 2-worker gateway benchmark for Colab Pro.")
    parser.add_argument("--backend", choices=["vllm", "llama-server"], default="vllm")
    parser.add_argument("--model", required=True)
    parser.add_argument("--ports", type=int, nargs=2, default=[8001, 8002])
    parser.add_argument("--gpus", type=int, nargs="+", default=[0])
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.42)
    parser.add_argument("--requests", type=int, default=40)
    parser.add_argument("--arrival-rps", type=float, default=3.0)
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--health-timeout", type=float, default=420.0)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results/colab_live.jsonl"))
    args = parser.parse_args()

    urls = [f"http://127.0.0.1:{p}" for p in args.ports]
    procs: list[subprocess.Popen[bytes]] = []
    try:
        # Launch sequentially so worker 1 releases warmup profiling memory before worker 2 starts.
        for idx, port in enumerate(args.ports):
            proc = _launch_worker(args, idx, port)
            procs.append(proc)
            _wait_for_health([urls[idx]], timeout_s=args.health_timeout)
        trace = generate_multi_turn_agent_trace(
            num_requests=args.requests,
            arrival_rps=args.arrival_rps,
            output_tokens=args.output_tokens,
            seed=args.seed,
            system_chunks=12,
            repo_context_chunks=8,
            turn_delta_chunks=2,
        )
        records = [
            asyncio.run(_benchmark_policy(urls, policy, args.model, trace, args.backend, args.seed))
            for policy in ("round_robin", "prefix_radix")
        ]
        write_jsonl(args.out, records)
        for rec in records:
            print(rec.model_dump_json())
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
