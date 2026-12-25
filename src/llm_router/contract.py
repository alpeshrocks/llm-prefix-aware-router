"""Frozen ``inference-contract/v1`` result schema shared across benchmark repos.

Mirrors ``llm-inference-benchmark/src/llm_bench/contract.py`` exactly, extending
``RepoName`` with ``"llm-prefix-aware-router"`` so gateway runs validate cleanly while
identifying their source repository.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SchemaVersion = Literal["inference-contract/v1"]
RepoName = Literal[
    "llm-quantization-lab",
    "llm-inference-benchmark",
    "llm-kv-cache-compression",
    "llm-prefix-aware-router",
]
DeviceKind = Literal["mps", "cpu", "cuda", "simulated"]
BackendKind = Literal["pytorch", "ollama", "llama.cpp", "mlx-lm", "vllm", "fake"]


class HardwareInfo(BaseModel):
    """Host or simulated accelerator specification recorded with each run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    device: DeviceKind
    chip_or_gpu: str
    memory_gb: float = Field(gt=0)
    theoretical_bw_gbps: float = Field(gt=0)
    load_avg_1m: float = Field(ge=0)
    is_simulated: bool


class ModelInfo(BaseModel):
    """Model size, precision, and serving runtime metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    params_m: float = Field(gt=0)
    weight_bits: float = Field(gt=0)
    kv_bits: float = Field(gt=0)
    backend: BackendKind


class RunConfig(BaseModel):
    """Reproducibility parameters for a single benchmark row."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: str
    calibration_source: str | None = None
    context_len: int = Field(gt=0)
    batch_size: int = Field(default=1, ge=1)
    seed: int = 42
    extra: dict[str, Any] = Field(default_factory=dict)


class QualityMetrics(BaseModel):
    """Optional task or perplexity evaluation metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    suite: str
    metric: str
    value: float
    ci_low: float | None = None
    ci_high: float | None = None
    n: int = Field(ge=0)
    perplexity: float | None = None
    json_valid_rate: float | None = None
    tool_arg_exact_rate: float | None = None
    needle_recall: float | None = None


class LatencyMetrics(BaseModel):
    """Latency percentiles, throughput, and SLA goodput metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ttft_ms_p50: float | None = Field(default=None, ge=0)
    ttft_ms_p95: float | None = Field(default=None, ge=0)
    tpot_ms_p50: float | None = Field(default=None, ge=0)
    tpot_ms_p95: float | None = Field(default=None, ge=0)
    prefill_tok_s: float | None = Field(default=None, ge=0)
    decode_tok_s: float | None = Field(default=None, ge=0)
    goodput_rps: float | None = Field(default=None, ge=0)


class MemoryMetrics(BaseModel):
    """Memory footprint and achieved memory-bandwidth metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    peak_ram_mb: float | None = Field(default=None, ge=0)
    weights_mb: float | None = Field(default=None, ge=0)
    kv_bytes_per_token: float | None = Field(default=None, ge=0)
    achieved_bw_gbps: float | None = Field(default=None, ge=0)
    bw_utilization_pct: float | None = Field(default=None, ge=0)


class InferenceRecord(BaseModel):
    """Top-level record conforming to ``inference-contract/v1``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: SchemaVersion = "inference-contract/v1"
    run_id: str
    repo: RepoName = "llm-prefix-aware-router"
    timestamp_utc: str
    hardware: HardwareInfo
    model: ModelInfo
    config: RunConfig
    quality: QualityMetrics | None = None
    latency: LatencyMetrics | None = None
    memory: MemoryMetrics | None = None

    @field_validator("timestamp_utc")
    @classmethod
    def _validate_iso8601(cls, value: str) -> str:
        normalized = value.replace("Z", "+00:00")
        parsed = datetime.fromisoformat(normalized)
        if parsed.tzinfo is None:
            raise ValueError("timestamp_utc must include timezone offset or 'Z'")
        return value


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def write_jsonl(path: Path, records: list[InferenceRecord]) -> None:
    """Write validated contract records as deterministic newline-delimited JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [record.model_dump_json() for record in records]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def append_jsonl(path: Path, record: InferenceRecord) -> None:
    """Append a single validated record to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(record.model_dump_json() + "\n")


def read_jsonl(path: Path) -> list[InferenceRecord]:
    """Load and validate all contract records from a JSONL file."""
    records: list[InferenceRecord] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        records.append(InferenceRecord.model_validate_json(line))
    return records
