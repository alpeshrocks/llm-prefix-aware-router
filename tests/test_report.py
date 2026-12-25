"""Tests for partial and full report rendering (SVG + Markdown + README block)."""

from __future__ import annotations

from pathlib import Path

from llm_router.benchmark import run_pd_disagg_sweep, run_router_microbench
from llm_router.contract import (
    HardwareInfo,
    InferenceRecord,
    LatencyMetrics,
    ModelInfo,
    RunConfig,
    utc_now_iso,
    write_jsonl,
)
from llm_router.report import generate_report


def test_partial_report_rendering(tmp_path: Path) -> None:
    res_dir = tmp_path / "results"
    docs_dir = tmp_path / "docs"
    readme = tmp_path / "README.md"
    readme.write_text("# Demo\n\n<!-- RESULTS:START -->\nold\n<!-- RESULTS:END -->\n")

    # Empty directory should not crash.
    report_empty = generate_report(res_dir, docs_dir, readme)
    assert "No result JSONL files found" in report_empty.read_text()

    # Partial: only microbench + pd_disagg.
    run_router_microbench(
        cache_sizes=(100,), lookups=50, out_path=res_dir / "router_microbench.jsonl"
    )
    run_pd_disagg_sweep(prompt_lengths=(512, 2048), out_path=res_dir / "pd_disagg.jsonl")
    report_partial = generate_report(res_dir, docs_dir, readme)
    text = report_partial.read_text()
    assert "Real host CPU router lookup latency" in text
    assert "Analytical prefill-decode KV-transfer model" in text
    assert (docs_dir / "router_latency.svg").exists()
    assert (docs_dir / "pd_disagg.svg").exists()
    assert "Real host CPU router lookup latency" in readme.read_text()


def test_full_report_rendering_with_policy_svg(tmp_path: Path) -> None:
    res_dir = tmp_path / "results"
    docs_dir = tmp_path / "docs"
    readme = tmp_path / "README.md"
    readme.write_text("# Demo\n\n<!-- RESULTS:START -->\nold\n<!-- RESULTS:END -->\n")

    records = [
        InferenceRecord(
            run_id=f"p-{wl}-{pol}",
            timestamp_utc=utc_now_iso(),
            hardware=HardwareInfo(
                device="simulated",
                chip_or_gpu="mock",
                memory_gb=16.0,
                theoretical_bw_gbps=100.0,
                load_avg_1m=1.0,
                is_simulated=True,
            ),
            model=ModelInfo(
                name="mock",
                params_m=8000.0,
                weight_bits=16.0,
                kv_bits=16.0,
                backend="fake",
            ),
            config=RunConfig(
                method=pol,
                context_len=1024,
                extra={
                    "workload": wl,
                    "prefix_cache_hit_rate": 0.7 if pol == "prefix_radix" else 0.2,
                    "load_gini": 0.05,
                    "load_max_mean_skew": 1.1,
                    "ttft_ms_p99": 120.0,
                    "router_latency_us_p50": 1.5,
                },
            ),
            latency=LatencyMetrics(
                ttft_ms_p50=40.0,
                ttft_ms_p95=80.0,
                tpot_ms_p50=3.0,
                goodput_rps=12.0 if pol == "prefix_radix" else 7.0,
            ),
        )
        for wl in ("multi_turn_agent", "single_turn_chat")
        for pol in (
            "round_robin",
            "least_inflight",
            "kv_pressure",
            "prefix_radix",
            "pd_disaggregated",
        )
    ]
    write_jsonl(res_dir / "policy_comparison.jsonl", records)
    report_path = generate_report(res_dir, docs_dir, readme)
    svg_text = (docs_dir / "gateway_goodput.svg").read_text()
    assert svg_text.startswith("<svg")
    assert "Prefix Radix" in svg_text
    assert (
        "policy_comparison" not in report_path.read_text()
        or "prefix_radix" in report_path.read_text()
    )
    assert "prefix_radix" in report_path.read_text()
