"""Command-line interface for ``llm-router``."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Literal

import httpx
import uvicorn

from llm_router.benchmark import (
    run_all_benchmarks,
    run_router_microbench,
    running_asgi_server,
)
from llm_router.mock_worker import MockWorkerConfig, create_mock_worker_app
from llm_router.policies import InterconnectName, PolicyName
from llm_router.proxy import BackendTarget, GatewayConfig, create_gateway_app
from llm_router.report import generate_report
from llm_router.router_native import create_prefix_router
from llm_router.workload import generate_multi_turn_agent_trace


async def _run_demo() -> None:
    """Offline end-to-end demo spinning up 2 mock workers + gateway over localhost SSE."""
    w0 = create_mock_worker_app(MockWorkerConfig(worker_id=0, prefill_tok_s=20_000.0, tpot_ms=1.5))
    w1 = create_mock_worker_app(MockWorkerConfig(worker_id=1, prefill_tok_s=20_000.0, tpot_ms=1.5))

    async with running_asgi_server(w0) as u0, running_asgi_server(w1) as u1:
        gw_app = create_gateway_app(
            GatewayConfig(
                workers=(BackendTarget(url=u0), BackendTarget(url=u1)),
                policy="prefix_radix",
                router_backend="auto",
            )
        )
        async with running_asgi_server(gw_app) as gw_url:
            trace = generate_multi_turn_agent_trace(
                num_requests=12,
                arrival_rps=50.0,
                num_sessions=3,
                num_agent_templates=2,
                output_tokens=4,
                seed=7,
            )
            async with httpx.AsyncClient(timeout=15.0) as client:
                for req in trace:
                    resp = await client.post(
                        f"{gw_url}/v1/chat/completions",
                        json={
                            "model": "mock-llama-3-8b",
                            "messages": list(req.messages),
                            "max_tokens": req.output_tokens,
                            "stream": False,
                        },
                        headers={
                            "X-Chunk-Ids": ",".join(str(c) for c in req.chunk_ids),
                            "X-Prompt-Tokens": str(req.prompt_tokens),
                            "X-Session-Id": req.session_id,
                        },
                    )
                    assert resp.status_code == 200
                stats = (await client.get(f"{gw_url}/stats")).json()
                m0 = (await client.get(f"{u0}/metrics")).json()
                m1 = (await client.get(f"{u1}/metrics")).json()

    probe_py = create_prefix_router(2, backend="python")
    try:
        probe_cpp = create_prefix_router(2, backend="cpp20")
        active_backend = probe_cpp.backend
    except (FileNotFoundError, OSError):
        active_backend = probe_py.backend

    total_cached = int(m0["prefill_tokens_cached"]) + int(m1["prefill_tokens_cached"])
    total_computed = int(m0["prefill_tokens_computed"]) + int(m1["prefill_tokens_computed"])
    true_hit = total_cached / max(1, total_cached + total_computed)

    summary = {
        "router_backend": active_backend,
        "requests_served": stats["total_requests"],
        "worker_requests": stats["worker_requests"],
        "true_prefix_cache_hit_rate": round(true_hit, 4),
        "router_latency_us": {k: round(v, 3) for k, v in stats["router_latency_us"].items()},
        "load_gini": round(stats["load_gini"], 4),
        "is_simulated": True,
    }
    print(json.dumps(summary, indent=2))


def _cmd_serve(args: argparse.Namespace) -> None:
    targets: list[BackendTarget] = []
    if args.policy == "pd_disaggregated":
        for u in args.prefill_workers:
            targets.append(BackendTarget(url=u, role="prefill"))
        for u in args.decode_workers:
            targets.append(BackendTarget(url=u, role="decode"))
    else:
        for u in args.workers:
            targets.append(BackendTarget(url=u, role="unified"))
    if not targets:
        raise SystemExit(
            "No backend workers specified. Use --workers or --prefill-workers/--decode-workers."
        )

    policy: PolicyName = args.policy
    interconnect: InterconnectName = args.interconnect
    backend: Literal["auto", "cpp20", "python"] = args.router_backend
    app = create_gateway_app(
        GatewayConfig(
            workers=tuple(targets),
            policy=policy,
            interconnect=interconnect,
            router_backend=backend,
            poll_worker_metrics=not args.no_metrics_poll,
        )
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llm-router",
        description="Distributed LLM inference router and PD disaggregation gateway.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Run the OpenAI-compatible SSE reverse proxy.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)
    p_serve.add_argument(
        "--policy",
        choices=[
            "round_robin",
            "least_inflight",
            "kv_pressure",
            "prefix_radix",
            "pd_disaggregated",
        ],
        default="prefix_radix",
    )
    p_serve.add_argument("--workers", nargs="*", default=[])
    p_serve.add_argument("--prefill-workers", nargs="*", default=[])
    p_serve.add_argument("--decode-workers", nargs="*", default=[])
    p_serve.add_argument(
        "--interconnect",
        choices=["nvlink", "infiniband", "ethernet"],
        default="nvlink",
    )
    p_serve.add_argument(
        "--router-backend",
        choices=["auto", "cpp20", "python"],
        default="auto",
    )
    p_serve.add_argument("--no-metrics-poll", action="store_true")

    sub.add_parser("demo", help="Run a fast offline 2-worker end-to-end demo.")

    p_micro = sub.add_parser("microbench", help="Benchmark C++20 vs pure-Python radix router.")
    p_micro.add_argument("--out", type=Path, default=Path("results/router_microbench.jsonl"))

    p_results = sub.add_parser("results", help="Run all benchmark suites and regenerate reports.")
    p_results.add_argument("--results-dir", type=Path, default=Path("results"))
    p_results.add_argument("--docs-dir", type=Path, default=Path("docs"))
    p_results.add_argument("--readme", type=Path, default=Path("README.md"))

    p_report = sub.add_parser("report", help="Regenerate SVG plots, RESULTS.md, and README tables.")
    p_report.add_argument("--results-dir", type=Path, default=Path("results"))
    p_report.add_argument("--docs-dir", type=Path, default=Path("docs"))
    p_report.add_argument("--readme", type=Path, default=Path("README.md"))

    args = parser.parse_args(argv)
    if args.command == "serve":
        _cmd_serve(args)
    elif args.command == "demo":
        asyncio.run(_run_demo())
    elif args.command == "microbench":
        run_router_microbench(out_path=args.out)
        print(f"Wrote {args.out}")
    elif args.command == "results":
        paths = run_all_benchmarks(results_dir=args.results_dir)
        report_path = generate_report(
            results_dir=args.results_dir,
            docs_dir=args.docs_dir,
            readme_path=args.readme,
        )
        print(
            json.dumps(
                {k: str(v) for k, v in paths.items()} | {"report": str(report_path)}, indent=2
            )
        )
    elif args.command == "report":
        report_path = generate_report(
            results_dir=args.results_dir,
            docs_dir=args.docs_dir,
            readme_path=args.readme,
        )
        print(f"Wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
