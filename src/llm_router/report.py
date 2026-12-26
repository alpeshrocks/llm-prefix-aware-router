"""Generate SVG charts, ``results/RESULTS.md``, and README result tables from JSONL."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from llm_router.contract import InferenceRecord, read_jsonl

_POLICY_ORDER = (
    "round_robin",
    "least_inflight",
    "kv_pressure",
    "prefix_radix",
    "pd_disaggregated",
)
_POLICY_LABELS = {
    "round_robin": "Round Robin",
    "least_inflight": "Least Inflight",
    "kv_pressure": "KV Pressure",
    "prefix_radix": "Prefix Radix",
    "pd_disaggregated": "PD Disagg",
}
_POLICY_COLORS = {
    "round_robin": "#64748b",
    "least_inflight": "#0ea5e9",
    "kv_pressure": "#8b5cf6",
    "prefix_radix": "#16a34a",
    "pd_disaggregated": "#ea580c",
}


def _svg_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )


def render_gateway_goodput_svg(records: list[InferenceRecord], out_path: Path) -> None:
    """Render side-by-side SVG panels comparing P95 TTFT and Prefix Hit Rate."""
    width, height = 880, 360
    panels = [
        ("multi_turn_agent", "Multi-turn agent (shared prefixes)", 50),
        ("single_turn_chat", "Single-turn chat (mostly unique)", 460),
    ]
    panel_w = 370
    chart_top = 82
    chart_h = 195

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="ui-sans-serif,system-ui,sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="440" y="28" text-anchor="middle" font-size="16" font-weight="600" '
        'fill="#0f172a">Routing policy comparison: SLA goodput (req/s) and P95 TTFT (ms)</text>',
        '<text x="440" y="47" text-anchor="middle" font-size="11" fill="#475569">'
        "Simulated 4-worker localhost HTTP SSE benchmark (is_simulated=true; Apple M3 host)</text>",
    ]

    for wl, title, px in panels:
        by_policy = {r.config.method: r for r in records if r.config.extra.get("workload") == wl}
        vals: list[float] = []
        for p in _POLICY_ORDER:
            rec_opt = by_policy.get(p)
            if rec_opt is not None and rec_opt.latency is not None:
                vals.append(float(rec_opt.latency.goodput_rps or 0.0))
        max_v = max(vals, default=1.0) * 1.25
        if max_v <= 0.0:
            max_v = 1.0

        parts.append(
            f'<text x="{px + panel_w / 2:.1f}" y="68" text-anchor="middle" '
            f'font-size="12" font-weight="600" fill="#1e293b">{_svg_escape(title)}</text>'
        )

        # Horizontal grid lines
        for tick in range(5):
            frac = tick / 4.0
            y = chart_top + chart_h * (1.0 - frac)
            label = f"{max_v * frac:.1f}"
            parts.append(
                f'<line x1="{px}" y1="{y:.1f}" x2="{px + panel_w}" y2="{y:.1f}" '
                'stroke="#e2e8f0" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{px - 6}" y="{y + 4:.1f}" text-anchor="end" '
                f'font-size="10" fill="#64748b">{label}</text>'
            )

        slot_w = panel_w / len(_POLICY_ORDER)
        bar_w = slot_w * 0.62
        for i, policy in enumerate(_POLICY_ORDER):
            rec = by_policy.get(policy)
            if rec is None or rec.latency is None:
                continue
            gp = float(rec.latency.goodput_rps or 0.0)
            ttft95 = float(rec.latency.ttft_ms_p95 or 0.0)
            hit_pct = float(rec.config.extra.get("prefix_cache_hit_rate", 0.0)) * 100.0
            bar_h = (gp / max_v) * chart_h
            bx = px + i * slot_w + (slot_w - bar_w) / 2.0
            by = chart_top + chart_h - bar_h
            color = _POLICY_COLORS[policy]
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" '
                f'rx="3" fill="{color}"/>'
            )
            parts.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" '
                f'font-size="10" font-weight="600" fill="#0f172a">{gp:.1f}</text>'
            )
            parts.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{chart_top + chart_h + 15}" '
                f'text-anchor="middle" font-size="9.5" fill="#334155">'
                f"{_svg_escape(_POLICY_LABELS[policy])}</text>"
            )
            parts.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{chart_top + chart_h + 28}" '
                f'text-anchor="middle" font-size="8.5" fill="#64748b">'
                f"{ttft95:.0f}ms | {hit_pct:.0f}% hit</text>"
            )

        parts.append(
            f'<line x1="{px}" y1="{chart_top + chart_h}" x2="{px + panel_w}" '
            f'y2="{chart_top + chart_h}" stroke="#475569" stroke-width="1"/>'
        )

    parts.append(
        '<text x="440" y="342" text-anchor="middle" font-size="10" fill="#64748b">'
        "Bars: SLA goodput (req/s, TTFT &lt;= 200 ms and TPOT &lt;= 12 ms). "
        "Sub-labels: P95 TTFT | true prefix cache hit rate.</text>"
    )
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def render_router_latency_svg(
    records: list[InferenceRecord],
    cpp_raw: dict[str, Any] | None,
    out_path: Path,
) -> None:
    """Render SVG comparing native C++20 vs Python radix lookup latency."""
    width, height = 700, 300
    left, top, plot_w, plot_h = 85, 70, 560, 165

    rows: list[tuple[str, float, float, float, str]] = []
    if cpp_raw is not None:
        rows.append(
            (
                "C++20 native (10k)",
                float(cpp_raw["p50_us"]),
                float(cpp_raw["p95_us"]),
                float(cpp_raw["p99_us"]),
                "#16a34a",
            )
        )
    for rec in records:
        ex = rec.config.extra
        n_pref = int(ex.get("cached_prefixes", 0))
        eng = str(ex.get("engine", rec.config.method))
        label = f"{'C++20 ctypes' if eng == 'cpp20' else 'Python'} ({n_pref // 1000}k)"
        color = "#0284c7" if eng == "cpp20" else "#64748b"
        rows.append(
            (
                label,
                float(ex.get("lookup_us_p50", 0.0)),
                float(ex.get("lookup_us_p95", 0.0)),
                float(ex.get("lookup_us_p99", 0.0)),
                color,
            )
        )

    max_v = max((r[3] for r in rows), default=1.0) * 1.15
    if max_v <= 0.0:
        max_v = 1.0

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="ui-sans-serif,system-ui,sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="350" y="28" text-anchor="middle" font-size="15" font-weight="600" '
        'fill="#0f172a">Radix-prefix router lookup latency (microseconds, lower is better)</text>',
        '<text x="350" y="46" text-anchor="middle" font-size="11" fill="#475569">'
        "Real CPU measurement on Apple M3 host (is_simulated=false); "
        "P50 bar with P95/P99 whisker</text>",
    ]

    for tick in range(5):
        frac = tick / 4.0
        y = top + plot_h * (1.0 - frac)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-size="10" fill="#64748b">{max_v * frac:.1f} us</text>'
        )

    if rows:
        slot = plot_w / len(rows)
        bar_w = min(64.0, slot * 0.55)
        for i, (label, p50, p95, p99, color) in enumerate(rows):
            cx = left + i * slot + slot / 2.0
            by = top + plot_h * (1.0 - p50 / max_v)
            bh = max(2.0, (p50 / max_v) * plot_h)
            y99 = top + plot_h * (1.0 - p99 / max_v)
            y95 = top + plot_h * (1.0 - p95 / max_v)
            parts.append(
                f'<rect x="{cx - bar_w / 2:.1f}" y="{by:.1f}" width="{bar_w:.1f}" '
                f'height="{bh:.1f}" rx="3" fill="{color}" fill-opacity="0.85"/>'
            )
            parts.append(
                f'<line x1="{cx:.1f}" y1="{y99:.1f}" x2="{cx:.1f}" y2="{by:.1f}" '
                'stroke="#0f172a" stroke-width="1.5"/>'
            )
            parts.append(
                f'<line x1="{cx - 7:.1f}" y1="{y99:.1f}" x2="{cx + 7:.1f}" y2="{y99:.1f}" '
                'stroke="#0f172a" stroke-width="1.5"/>'
            )
            parts.append(f'<circle cx="{cx:.1f}" cy="{y95:.1f}" r="3" fill="#0f172a"/>')
            parts.append(
                f'<text x="{cx:.1f}" y="{y99 - 6:.1f}" text-anchor="middle" '
                f'font-size="9.5" fill="#0f172a">p50={p50:.2f} / p99={p99:.2f}</text>'
            )
            parts.append(
                f'<text x="{cx:.1f}" y="{top + plot_h + 17}" text-anchor="middle" '
                f'font-size="10" fill="#334155">{_svg_escape(label)}</text>'
            )

    parts.append(
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" '
        f'y2="{top + plot_h}" stroke="#475569" stroke-width="1"/>'
    )
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def render_pd_disagg_svg(records: list[InferenceRecord], out_path: Path) -> None:
    """Render SVG showing analytical KV-transfer latency vs prompt length."""
    width, height = 700, 300
    left, top, plot_w, plot_h = 85, 70, 540, 165
    colors = {"nvlink": "#16a34a", "infiniband": "#0284c7", "ethernet": "#ea580c"}
    labels = {
        "nvlink": "NVLink (360 GB/s)",
        "infiniband": "InfiniBand (42 GB/s)",
        "ethernet": "Ethernet (10 GB/s)",
    }

    ctx_lens = sorted({r.config.context_len for r in records})
    max_ms = (
        max(
            (float(r.config.extra.get("kv_transfer_ms", 0.0)) for r in records),
            default=1.0,
        )
        * 1.15
    )
    if max_ms <= 0.0:
        max_ms = 1.0

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="ui-sans-serif,system-ui,sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="350" y="28" text-anchor="middle" font-size="15" font-weight="600" '
        'fill="#0f172a">Analytical KV-cache transfer latency '
        "(Llama-3-8B FP16 GQA, 128 KiB/tok)</text>",
        '<text x="350" y="46" text-anchor="middle" font-size="11" fill="#475569">'
        "Analytical link model (is_simulated=true; no RDMA or NVLink hardware)</text>",
    ]

    for tick in range(5):
        frac = tick / 4.0
        y = top + plot_h * (1.0 - frac)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-size="10" fill="#64748b">{max_ms * frac:.1f} ms</text>'
        )

    for idx, ctx in enumerate(ctx_lens):
        x = (
            left + (idx / max(1, len(ctx_lens) - 1)) * plot_w
            if len(ctx_lens) > 1
            else left + plot_w / 2
        )
        parts.append(
            f'<text x="{x:.1f}" y="{top + plot_h + 17}" text-anchor="middle" '
            f'font-size="10" fill="#334155">{ctx} tok</text>'
        )

    for ic in ("nvlink", "infiniband", "ethernet"):
        pts = sorted(
            (
                (r.config.context_len, float(r.config.extra.get("kv_transfer_ms", 0.0)))
                for r in records
                if r.config.extra.get("interconnect") == ic
            ),
            key=lambda p: p[0],
        )
        if not pts:
            continue
        coords = []
        for ctx, ms in pts:
            idx = ctx_lens.index(ctx)
            x = (
                left + (idx / max(1, len(ctx_lens) - 1)) * plot_w
                if len(ctx_lens) > 1
                else left + plot_w / 2
            )
            y = top + plot_h * (1.0 - ms / max_ms)
            coords.append((x, y, ms))
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in coords)
        parts.append(
            f'<polyline fill="none" stroke="{colors[ic]}" stroke-width="2.5" points="{poly}"/>'
        )
        for x, y, _ms in coords:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{colors[ic]}"/>')
        last_x, last_y, last_ms = coords[-1]
        parts.append(
            f'<text x="{last_x - 6:.1f}" y="{last_y - 7:.1f}" text-anchor="end" '
            f'font-size="9.5" fill="{colors[ic]}">{last_ms:.1f} ms</text>'
        )

    # Legend
    lx = left + 12
    ly = top + 14
    for ic in ("nvlink", "infiniband", "ethernet"):
        parts.append(f'<rect x="{lx}" y="{ly - 8}" width="12" height="4" fill="{colors[ic]}"/>')
        parts.append(
            f'<text x="{lx + 16}" y="{ly - 2}" font-size="10" fill="#334155">'
            f"{_svg_escape(labels[ic])}</text>"
        )
        lx += 155

    parts.append(
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" '
        f'y2="{top + plot_h}" stroke="#475569" stroke-width="1"/>'
    )
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _load_colab_records(results_dir: Path) -> list[InferenceRecord]:
    colab_dir = results_dir / "colab"
    if not colab_dir.is_dir():
        return []
    rows: list[InferenceRecord] = []
    for path in sorted(colab_dir.glob("*.jsonl")):
        rows.extend(read_jsonl(path))
    return rows


def _format_markdown_tables(
    micro_records: list[InferenceRecord],
    cpp_raw: dict[str, Any] | None,
    policy_records: list[InferenceRecord],
    pd_records: list[InferenceRecord],
    colab_records: list[InferenceRecord] | None = None,
) -> str:
    sections: list[str] = []

    if cpp_raw is not None or micro_records:
        lines = [
            "### 1. Real host CPU router lookup latency (`is_simulated=false`)",
            "",
            "Measured on a shared Apple M3 host. C++20 and pure-Python engines produced "
            "identical routing decisions.",
            "",
            "| Engine | Cached Prefixes | Nodes | P50 (us) | P95 (us) | P99 (us) "
            "| Mean Hit Ratio | Load Avg 1m |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        if cpp_raw is not None:
            lines.append(
                f"| C++20 native (`build/test_router`) | {int(cpp_raw['cached_prefixes'])} | "
                f"{int(cpp_raw['total_nodes'])} | {float(cpp_raw['p50_us']):.3f} | "
                f"{float(cpp_raw['p95_us']):.3f} | {float(cpp_raw['p99_us']):.3f} | "
                f"{float(cpp_raw['mean_hit_ratio']) * 100:.1f}% | "
                f"{float(cpp_raw['load_avg_1m']):.2f} |"
            )
        for rec in micro_records:
            ex = rec.config.extra
            eng = str(ex.get("engine", rec.config.method))
            label = "C++20 (`ctypes`)" if eng == "cpp20" else "Pure Python"
            lines.append(
                f"| {label} | {int(ex['cached_prefixes'])} | {int(ex['total_nodes'])} | "
                f"{float(ex['lookup_us_p50']):.3f} | {float(ex['lookup_us_p95']):.3f} | "
                f"{float(ex['lookup_us_p99']):.3f} | {float(ex['mean_hit_ratio']) * 100:.1f}% | "
                f"{rec.hardware.load_avg_1m:.2f} |"
            )
        sections.append("\n".join(lines))

    if policy_records:
        lines = [
            "### 2. Simulated 4-worker localhost HTTP SSE policy comparison (`is_simulated=true`)",
            "",
            "All 5 policies replayed the same seeded open-loop Poisson traces against mock "
            "workers with an SLA of TTFT <= 200 ms and TPOT <= 12 ms. Timings are simulated.",
            "",
            "| Workload | Policy | Hit Rate | TTFT P50 (ms) | TTFT P95 (ms) | TTFT P99 (ms) "
            "| TPOT P50 (ms) | Goodput (req/s) | Gini | Max/Mean Skew | Router P50 (us) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for wl in ("multi_turn_agent", "single_turn_chat"):
            by_policy = {
                r.config.method: r for r in policy_records if r.config.extra.get("workload") == wl
            }
            for policy in _POLICY_ORDER:
                rec_opt = by_policy.get(policy)
                if rec_opt is None or rec_opt.latency is None:
                    continue
                ex = rec_opt.config.extra
                lines.append(
                    f"| `{wl}` | `{policy}` | {float(ex['prefix_cache_hit_rate']) * 100:.1f}% | "
                    f"{float(rec_opt.latency.ttft_ms_p50 or 0.0):.1f} | "
                    f"{float(rec_opt.latency.ttft_ms_p95 or 0.0):.1f} | "
                    f"{float(ex['ttft_ms_p99']):.1f} | "
                    f"{float(rec_opt.latency.tpot_ms_p50 or 0.0):.2f} | "
                    f"{float(rec_opt.latency.goodput_rps or 0.0):.2f} | "
                    f"{float(ex['load_gini']):.3f} | "
                    f"{float(ex['load_max_mean_skew']):.2f}x | "
                    f"{float(ex['router_latency_us_p50']):.1f} |"
                )
        sections.append("\n".join(lines))

    if pd_records:
        lines = [
            "### 3. Analytical prefill-decode KV-transfer model (`is_simulated=true`)",
            "",
            "Llama-3-8B FP16 GQA (`131,072 bytes/token`, 128 KiB/token), assuming a 70% prefix "
            "cache hit ratio and 18,000 tok/s prefill. These values come from analytical link "
            "math.",
            "",
            "| Interconnect | Prompt Tokens | KV Size (MiB) | Transfer (ms) "
            "| Prefill Compute (ms) | Est. TTFT (ms) | Transfer Share |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for rec in pd_records:
            ex = rec.config.extra
            lines.append(
                f"| `{ex['interconnect']}` | {rec.config.context_len} | "
                f"{float(ex['kv_transfer_mb']):.1f} | {float(ex['kv_transfer_ms']):.2f} | "
                f"{float(ex['prefill_compute_ms']):.2f} | "
                f"{float(rec.latency.ttft_ms_p50 or 0.0) if rec.latency else 0.0:.2f} | "
                f"{float(ex['transfer_share_of_ttft']) * 100:.1f}% |"
            )
        sections.append("\n".join(lines))

    if colab_records:
        gpu_label = colab_records[0].hardware.chip_or_gpu
        lines = [
            f"### 4. Live Colab GPU 2-worker vLLM benchmark (`{gpu_label}`, `is_simulated=false`)",
            "",
            "Source: `results/colab/*.jsonl`. Measured over HTTP SSE against live vLLM workers.",
            "",
            "| Policy | TTFT P50 (ms) | TTFT P95 (ms) | TPOT P50 (ms) | Goodput (req/s) "
            "| Router P50 (us) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for rec in colab_records:
            lat = rec.latency
            ex = rec.config.extra
            if lat is None:
                continue
            lines.append(
                f"| `{rec.config.method}` | {float(lat.ttft_ms_p50 or 0.0):.1f} | "
                f"{float(lat.ttft_ms_p95 or 0.0):.1f} | {float(lat.tpot_ms_p50 or 0.0):.2f} | "
                f"{float(lat.goodput_rps or 0.0):.2f} | "
                f"{float(ex.get('router_latency_us_p50', 0.0)):.1f} |"
            )
        sections.append("\n".join(lines))

    if not sections:
        return "No result JSONL files found under `results/`. Run `make results` to generate them."

    return "\n\n".join(sections)


def update_readme_results(readme_path: Path, tables_md: str) -> None:
    """Replace the ``<!-- RESULTS:START --> ... <!-- RESULTS:END -->`` block in README."""
    if not readme_path.exists():
        return
    content = readme_path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"(<!-- RESULTS:START -->).*?(<!-- RESULTS:END -->)",
        re.DOTALL,
    )
    if not pattern.search(content):
        return
    replacement = f"<!-- RESULTS:START -->\n{tables_md}\n<!-- RESULTS:END -->"
    updated = pattern.sub(replacement, content, count=1)
    readme_path.write_text(updated, encoding="utf-8")


def generate_report(
    results_dir: Path | None = None,
    docs_dir: Path | None = None,
    readme_path: Path | None = None,
) -> Path:
    """Read available JSONL files under ``results/`` and render SVG plots + Markdown."""
    res_dir = results_dir if results_dir is not None else Path("results")
    d_dir = docs_dir if docs_dir is not None else Path("docs")
    rm_path = readme_path if readme_path is not None else Path("README.md")

    micro_path = res_dir / "router_microbench.jsonl"
    cpp_raw_path = res_dir / "cpp_microbench_raw.jsonl"
    policy_path = res_dir / "policy_comparison.jsonl"
    pd_path = res_dir / "pd_disagg.jsonl"

    micro_records = read_jsonl(micro_path) if micro_path.exists() else []
    policy_records = read_jsonl(policy_path) if policy_path.exists() else []
    pd_records = read_jsonl(pd_path) if pd_path.exists() else []

    cpp_raw: dict[str, Any] | None = None
    if cpp_raw_path.exists():
        lines = [
            ln.strip() for ln in cpp_raw_path.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        if lines:
            cpp_raw = json.loads(lines[0])

    if policy_records:
        render_gateway_goodput_svg(policy_records, d_dir / "gateway_goodput.svg")
    if micro_records or cpp_raw is not None:
        render_router_latency_svg(micro_records, cpp_raw, d_dir / "router_latency.svg")
    if pd_records:
        render_pd_disagg_svg(pd_records, d_dir / "pd_disagg.svg")

    colab_records = _load_colab_records(res_dir)
    tables_md = _format_markdown_tables(
        micro_records, cpp_raw, policy_records, pd_records, colab_records
    )
    results_md_path = res_dir / "RESULTS.md"
    res_dir.mkdir(parents=True, exist_ok=True)
    header = (
        "# Benchmark results\n\n"
        "Generated by `llm-router report` from JSONL files in `results/`.\n\n"
    )
    results_md_path.write_text(header + tables_md + "\n", encoding="utf-8")

    update_readme_results(rm_path, tables_md)
    return results_md_path
