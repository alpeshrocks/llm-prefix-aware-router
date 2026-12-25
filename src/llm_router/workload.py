"""Deterministic multi-turn agent and single-turn chat trace generators."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Literal

WorkloadKind = Literal["multi_turn_agent", "single_turn_chat"]


@dataclass(frozen=True, slots=True)
class TraceRequest:
    """Single scheduled request in an open-loop workload trace."""

    request_id: str
    session_id: str
    turn_index: int
    arrival_s: float
    prompt_tokens: int
    output_tokens: int
    chunk_ids: tuple[int, ...]
    messages: tuple[dict[str, str], ...]
    workload: WorkloadKind


def _chunk_hash(seed_text: str) -> int:
    digest = hashlib.blake2b(seed_text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def _make_chunks(prefix_tag: str, count: int) -> list[int]:
    return [_chunk_hash(f"{prefix_tag}:{i}") for i in range(count)]


def _make_prompt_text(label: str, num_tokens: int) -> str:
    # Synthetic deterministic text matching chunk_size=16 words/chunk cleanly.
    words_needed = max(1, num_tokens)
    tokens = [f"{label}_{i}" for i in range(min(words_needed, 64))]
    return " ".join(tokens)


def generate_multi_turn_agent_trace(
    *,
    num_requests: int = 120,
    arrival_rps: float = 10.0,
    seed: int = 42,
    num_agent_templates: int = 4,
    num_sessions: int = 16,
    system_chunks: int = 48,
    repo_context_chunks: int = 32,
    turn_delta_chunks: int = 8,
    tokens_per_chunk: int = 16,
    output_tokens: int = 24,
) -> list[TraceRequest]:
    """Generate a multi-turn coding/tool agent trace with heavy shared prefixes.

    Requests belong to persistent sessions that share a small set of large system
    prompts and repository context blocks, growing across turns with tool-pause
    re-entries so prefix affinity can skip repeated prefill compute.
    """
    rng = random.Random(seed)
    system_blocks = [_make_chunks(f"sys_{t}", system_chunks) for t in range(num_agent_templates)]
    session_repo = [_make_chunks(f"repo_{s}", repo_context_chunks) for s in range(num_sessions)]
    session_turns = [0] * num_sessions
    session_history: list[list[int]] = [[] for _ in range(num_sessions)]
    session_template = [s % num_agent_templates for s in range(num_sessions)]

    t = 0.0
    trace: list[TraceRequest] = []
    for i in range(num_requests):
        if i > 0:
            t += rng.expovariate(arrival_rps)
        # Skew toward active sessions to emulate concurrent agents re-entering after tool calls.
        session_id = rng.randrange(num_sessions)
        turn = session_turns[session_id]
        session_turns[session_id] += 1

        # Reset long sessions after 8 turns so cache capacity & eviction are exercised.
        if turn > 0 and turn % 8 == 0:
            session_history[session_id] = []

        delta = _make_chunks(f"turn_{session_id}_{turn}_{i}", turn_delta_chunks)
        session_history[session_id].extend(delta)

        chunks = tuple(
            system_blocks[session_template[session_id]]
            + session_repo[session_id]
            + session_history[session_id]
        )
        prompt_tokens = len(chunks) * tokens_per_chunk
        msg_text = _make_prompt_text(f"agent_s{session_id}_t{turn}", prompt_tokens)
        trace.append(
            TraceRequest(
                request_id=f"mt-{i:04d}",
                session_id=f"sess-{session_id:02d}",
                turn_index=turn,
                arrival_s=t,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                chunk_ids=chunks,
                messages=(
                    {
                        "role": "system",
                        "content": f"template_{session_template[session_id]}",
                    },
                    {"role": "user", "content": msg_text},
                ),
                workload="multi_turn_agent",
            )
        )
    return trace


def generate_single_turn_chat_trace(
    *,
    num_requests: int = 120,
    arrival_rps: float = 10.0,
    seed: int = 42,
    shared_system_chunks: int = 4,
    unique_user_chunks: int = 60,
    tokens_per_chunk: int = 16,
    output_tokens: int = 24,
) -> list[TraceRequest]:
    """Generate a single-turn chat trace with minimal shared prefix across requests."""
    rng = random.Random(seed)
    shared = _make_chunks("chat_shared_sys", shared_system_chunks)
    t = 0.0
    trace: list[TraceRequest] = []
    for i in range(num_requests):
        if i > 0:
            t += rng.expovariate(arrival_rps)
        unique = _make_chunks(f"chat_req_{i}", unique_user_chunks)
        chunks = tuple(shared + unique)
        prompt_tokens = len(chunks) * tokens_per_chunk
        msg_text = _make_prompt_text(f"chat_r{i}", prompt_tokens)
        trace.append(
            TraceRequest(
                request_id=f"st-{i:04d}",
                session_id=f"single-{i:04d}",
                turn_index=0,
                arrival_s=t,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                chunk_ids=chunks,
                messages=(
                    {"role": "system", "content": "chat_assistant"},
                    {"role": "user", "content": msg_text},
                ),
                workload="single_turn_chat",
            )
        )
    return trace


def generate_trace(
    workload: WorkloadKind,
    *,
    num_requests: int = 120,
    arrival_rps: float = 10.0,
    seed: int = 42,
    output_tokens: int = 24,
) -> list[TraceRequest]:
    """Dispatch helper returning either multi-turn agent or single-turn chat traces."""
    if workload == "multi_turn_agent":
        return generate_multi_turn_agent_trace(
            num_requests=num_requests,
            arrival_rps=arrival_rps,
            seed=seed,
            output_tokens=output_tokens,
        )
    return generate_single_turn_chat_trace(
        num_requests=num_requests,
        arrival_rps=arrival_rps,
        seed=seed,
        output_tokens=output_tokens,
    )
