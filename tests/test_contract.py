"""Validation tests for the ``inference-contract/v1`` Pydantic schema."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from llm_router.contract import (
    HardwareInfo,
    InferenceRecord,
    LatencyMetrics,
    ModelInfo,
    RunConfig,
    read_jsonl,
    utc_now_iso,
    write_jsonl,
)


def _sample_record() -> InferenceRecord:
    return InferenceRecord(
        run_id="test-001",
        timestamp_utc=utc_now_iso(),
        hardware=HardwareInfo(
            device="cpu",
            chip_or_gpu="Darwin-arm64",
            memory_gb=16.0,
            theoretical_bw_gbps=100.0,
            load_avg_1m=1.25,
            is_simulated=False,
        ),
        model=ModelInfo(
            name="test-model",
            params_m=8000.0,
            weight_bits=16.0,
            kv_bits=16.0,
            backend="fake",
        ),
        config=RunConfig(method="prefix_radix", context_len=512),
        latency=LatencyMetrics(ttft_ms_p50=12.0, ttft_ms_p95=24.0, goodput_rps=10.5),
    )


def test_contract_roundtrip_and_strict_fields(tmp_path: Path) -> None:
    rec = _sample_record()
    assert rec.schema_version == "inference-contract/v1"
    out = tmp_path / "records.jsonl"
    write_jsonl(out, [rec])
    loaded = read_jsonl(out)
    assert loaded == [rec]

    with pytest.raises(ValidationError):
        InferenceRecord(
            run_id="bad-tz",
            timestamp_utc="2026-12-25T10:00:00",  # missing timezone offset
            hardware=rec.hardware,
            model=rec.model,
            config=rec.config,
        )

    with pytest.raises(ValidationError):
        HardwareInfo(
            device="cpu",
            chip_or_gpu="x",
            memory_gb=16.0,
            theoretical_bw_gbps=100.0,
            load_avg_1m=1.0,
            is_simulated=False,
            unexpected_field=True,  # type: ignore[call-arg]
        )
