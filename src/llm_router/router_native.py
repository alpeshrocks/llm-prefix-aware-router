"""C++20 Radix-Prefix Affinity engine wrapper (``ctypes``) with pure-Python fallback."""

from __future__ import annotations

import ctypes
import hashlib
import math
import platform
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

PR_OK = 0
PR_ERR_INVALID_ARG = -1
PR_ERR_NO_HEALTHY = -2
_EPS = 1e-12


@dataclass(frozen=True, slots=True)
class RouterConfig:
    """Scoring, capacity, TTL, and hot-spot shedding configuration."""

    alpha: float = 2.0
    beta: float = 1.0
    gamma: float = 0.25
    max_tokens_per_replica: int = 100_000
    ttl_ns: int = 0
    max_kv_pressure: float = 0.90
    max_queue_depth: float = 8.0


@dataclass(frozen=True, slots=True)
class RouteDecision:
    """Result returned by a prefix router lookup."""

    replica_id: int
    score: float
    hit_ratio: float
    matched_tokens: int
    shedded: bool


@dataclass(frozen=True, slots=True)
class RouterStats:
    """Diagnostic counters from the radix tree router."""

    total_nodes: int
    total_inserts: int
    total_lookups: int
    total_evictions: int
    total_expirations: int


class PrefixRouter(Protocol):
    """Common interface implemented by both the C++20 and pure-Python engines."""

    @property
    def backend(self) -> Literal["cpp20", "python"]: ...

    @property
    def num_replicas(self) -> int: ...

    def reset(self) -> None: ...

    def insert(
        self,
        replica_id: int,
        tokens: Sequence[int],
        now_ns: int,
    ) -> None: ...

    def match_counts(
        self,
        tokens: Sequence[int],
        now_ns: int,
    ) -> list[int]: ...

    def route(
        self,
        tokens: Sequence[int],
        kv_pressure: Sequence[float],
        queue_depth: Sequence[float],
        healthy: Sequence[bool] | None,
        now_ns: int,
    ) -> RouteDecision: ...

    def get_replica_tokens(self, replica_id: int) -> int: ...

    def get_stats(self) -> RouterStats: ...

    def evict_expired(self, now_ns: int) -> None: ...


class _CPrConfig(ctypes.Structure):
    _fields_ = [
        ("alpha", ctypes.c_double),
        ("beta", ctypes.c_double),
        ("gamma", ctypes.c_double),
        ("max_tokens_per_replica", ctypes.c_uint64),
        ("ttl_ns", ctypes.c_uint64),
        ("max_kv_pressure", ctypes.c_double),
        ("max_queue_depth", ctypes.c_double),
    ]


class _CPrRouteResult(ctypes.Structure):
    _fields_ = [
        ("replica_id", ctypes.c_int32),
        ("score", ctypes.c_double),
        ("hit_ratio", ctypes.c_double),
        ("matched_tokens", ctypes.c_uint64),
        ("shedded", ctypes.c_int32),
    ]


class _CPrStats(ctypes.Structure):
    _fields_ = [
        ("total_nodes", ctypes.c_uint64),
        ("total_inserts", ctypes.c_uint64),
        ("total_lookups", ctypes.c_uint64),
        ("total_evictions", ctypes.c_uint64),
        ("total_expirations", ctypes.c_uint64),
    ]


def default_library_path() -> Path:
    """Return the default path to the compiled ``libprefixrouter`` shared library."""
    ext = "dylib" if platform.system() == "Darwin" else "so"
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "build" / f"libprefixrouter.{ext}"


def _load_native_lib(lib_path: Path | None = None) -> ctypes.CDLL:
    path = lib_path if lib_path is not None else default_library_path()
    if not path.exists():
        raise FileNotFoundError(f"Native prefix router library not found at {path}")
    lib = ctypes.CDLL(str(path))

    lib.pr_create.argtypes = [ctypes.c_uint32, ctypes.POINTER(_CPrConfig)]
    lib.pr_create.restype = ctypes.c_void_p

    lib.pr_destroy.argtypes = [ctypes.c_void_p]
    lib.pr_destroy.restype = None

    lib.pr_reset.argtypes = [ctypes.c_void_p]
    lib.pr_reset.restype = None

    lib.pr_insert.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.c_uint64,
    ]
    lib.pr_insert.restype = ctypes.c_int32

    lib.pr_match_counts.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.pr_match_counts.restype = ctypes.c_int32

    lib.pr_route.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint64,
        ctypes.POINTER(_CPrRouteResult),
    ]
    lib.pr_route.restype = ctypes.c_int32

    lib.pr_get_replica_tokens.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.pr_get_replica_tokens.restype = ctypes.c_int32

    lib.pr_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_CPrStats)]
    lib.pr_get_stats.restype = ctypes.c_int32

    lib.pr_evict_expired.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.pr_evict_expired.restype = ctypes.c_int32
    return lib


class NativeRadixPrefixRouter:
    """``ctypes`` wrapper around the C++20 ``libprefixrouter`` shared library."""

    def __init__(
        self,
        num_replicas: int,
        config: RouterConfig | None = None,
        lib_path: Path | None = None,
    ) -> None:
        if num_replicas <= 0 or num_replicas > 64:
            raise ValueError(f"num_replicas must be in 1..64, got {num_replicas}")
        self._num_replicas = num_replicas
        self._config = config if config is not None else RouterConfig()
        self._lib = _load_native_lib(lib_path)
        c_cfg = _CPrConfig(
            alpha=self._config.alpha,
            beta=self._config.beta,
            gamma=self._config.gamma,
            max_tokens_per_replica=self._config.max_tokens_per_replica,
            ttl_ns=self._config.ttl_ns,
            max_kv_pressure=self._config.max_kv_pressure,
            max_queue_depth=self._config.max_queue_depth,
        )
        handle = self._lib.pr_create(num_replicas, ctypes.byref(c_cfg))
        if not handle:
            raise RuntimeError("pr_create returned NULL")
        self._handle: ctypes.c_void_p | None = ctypes.c_void_p(handle)

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        """Release the underlying C++ router instance."""
        handle = getattr(self, "_handle", None)
        if handle is not None:
            self._lib.pr_destroy(handle)
            self._handle = None

    def _require_handle(self) -> ctypes.c_void_p:
        if self._handle is None:
            raise RuntimeError("NativeRadixPrefixRouter has been closed")
        return self._handle

    @property
    def backend(self) -> Literal["cpp20", "python"]:
        return "cpp20"

    @property
    def num_replicas(self) -> int:
        return self._num_replicas

    def reset(self) -> None:
        self._lib.pr_reset(self._require_handle())

    def insert(
        self,
        replica_id: int,
        tokens: Sequence[int],
        now_ns: int,
    ) -> None:
        n = len(tokens)
        arr = (ctypes.c_uint64 * n)(*(t & 0xFFFFFFFFFFFFFFFF for t in tokens)) if n > 0 else None
        rc = self._lib.pr_insert(self._require_handle(), replica_id, arr, n, now_ns)
        if rc != PR_OK:
            raise ValueError(f"pr_insert failed with code {rc}")

    def match_counts(
        self,
        tokens: Sequence[int],
        now_ns: int,
    ) -> list[int]:
        n = len(tokens)
        arr = (ctypes.c_uint64 * n)(*(t & 0xFFFFFFFFFFFFFFFF for t in tokens)) if n > 0 else None
        out = (ctypes.c_uint64 * self._num_replicas)()
        rc = self._lib.pr_match_counts(self._require_handle(), arr, n, now_ns, out)
        if rc != PR_OK:
            raise ValueError(f"pr_match_counts failed with code {rc}")
        return [int(out[i]) for i in range(self._num_replicas)]

    def route(
        self,
        tokens: Sequence[int],
        kv_pressure: Sequence[float],
        queue_depth: Sequence[float],
        healthy: Sequence[bool] | None,
        now_ns: int,
    ) -> RouteDecision:
        if len(kv_pressure) != self._num_replicas or len(queue_depth) != self._num_replicas:
            raise ValueError("kv_pressure and queue_depth length must equal num_replicas")
        n = len(tokens)
        arr = (ctypes.c_uint64 * n)(*(t & 0xFFFFFFFFFFFFFFFF for t in tokens)) if n > 0 else None
        kv_arr = (ctypes.c_double * self._num_replicas)(*kv_pressure)
        q_arr = (ctypes.c_double * self._num_replicas)(*queue_depth)
        h_arr = None
        if healthy is not None:
            if len(healthy) != self._num_replicas:
                raise ValueError("healthy length must equal num_replicas")
            h_arr = (ctypes.c_uint8 * self._num_replicas)(*(1 if h else 0 for h in healthy))
        res = _CPrRouteResult()
        rc = self._lib.pr_route(
            self._require_handle(),
            arr,
            n,
            kv_arr,
            q_arr,
            h_arr,
            now_ns,
            ctypes.byref(res),
        )
        if rc == PR_ERR_NO_HEALTHY:
            raise RuntimeError("No healthy replicas available for routing")
        if rc != PR_OK:
            raise ValueError(f"pr_route failed with code {rc}")
        return RouteDecision(
            replica_id=int(res.replica_id),
            score=float(res.score),
            hit_ratio=float(res.hit_ratio),
            matched_tokens=int(res.matched_tokens),
            shedded=bool(res.shedded),
        )

    def get_replica_tokens(self, replica_id: int) -> int:
        out = ctypes.c_uint64(0)
        rc = self._lib.pr_get_replica_tokens(
            self._require_handle(),
            replica_id,
            ctypes.byref(out),
        )
        if rc != PR_OK:
            raise ValueError(f"pr_get_replica_tokens failed with code {rc}")
        return int(out.value)

    def get_stats(self) -> RouterStats:
        st = _CPrStats()
        rc = self._lib.pr_get_stats(self._require_handle(), ctypes.byref(st))
        if rc != PR_OK:
            raise ValueError(f"pr_get_stats failed with code {rc}")
        return RouterStats(
            total_nodes=int(st.total_nodes),
            total_inserts=int(st.total_inserts),
            total_lookups=int(st.total_lookups),
            total_evictions=int(st.total_evictions),
            total_expirations=int(st.total_expirations),
        )

    def evict_expired(self, now_ns: int) -> None:
        rc = self._lib.pr_evict_expired(self._require_handle(), now_ns)
        if rc != PR_OK:
            raise ValueError(f"pr_evict_expired failed with code {rc}")


def _common_prefix_len(a: Sequence[int], b: Sequence[int], b_offset: int) -> int:
    limit = min(len(a), len(b) - b_offset)
    i = 0
    while i < limit and a[i] == b[b_offset + i]:
        i += 1
    return i


def _is_expired(ttl_ns: int, now_ns: int, last_touch_ns: int) -> bool:
    if ttl_ns == 0 or now_ns <= last_touch_ns:
        return False
    return (now_ns - last_touch_ns) > ttl_ns


def _is_better_score(
    cand_score: float,
    cand_matched: int,
    cand_kv: float,
    cand_q: float,
    cand_id: int,
    best_score: float,
    best_matched: int,
    best_kv: float,
    best_q: float,
    best_id: int,
) -> bool:
    if cand_score > best_score + _EPS:
        return True
    if math.fabs(cand_score - best_score) <= _EPS:
        if cand_matched != best_matched:
            return cand_matched > best_matched
        if math.fabs(cand_kv - best_kv) > _EPS:
            return cand_kv < best_kv
        if math.fabs(cand_q - best_q) > _EPS:
            return cand_q < best_q
        return cand_id < best_id
    return False


def _is_less_loaded(
    cand_kv: float,
    cand_q: float,
    cand_score: float,
    cand_id: int,
    best_kv: float,
    best_q: float,
    best_score: float,
    best_id: int,
) -> bool:
    if math.fabs(cand_kv - best_kv) > _EPS:
        return cand_kv < best_kv
    if math.fabs(cand_q - best_q) > _EPS:
        return cand_q < best_q
    if cand_score > best_score + _EPS:
        return True
    if math.fabs(cand_score - best_score) <= _EPS:
        return cand_id < best_id
    return False


class _PyNode:
    __slots__ = (
        "alive",
        "cached_mask",
        "children",
        "edge",
        "last_touch_ns",
        "parent",
        "touch_seq",
    )

    def __init__(self, parent: int, num_replicas: int) -> None:
        self.parent = parent
        self.edge: list[int] = []
        self.children: dict[int, int] = {}
        self.cached_mask = 0
        self.last_touch_ns: list[int] = [0] * num_replicas
        self.touch_seq: list[int] = [0] * num_replicas
        self.alive = True


class PyRadixPrefixRouter:
    """Pure-Python reference radix router matching the C++20 engine semantics."""

    def __init__(self, num_replicas: int, config: RouterConfig | None = None) -> None:
        if num_replicas <= 0 or num_replicas > 64:
            raise ValueError(f"num_replicas must be in 1..64, got {num_replicas}")
        self._num_replicas = num_replicas
        self._config = config if config is not None else RouterConfig()
        self.reset()

    @property
    def backend(self) -> Literal["cpp20", "python"]:
        return "python"

    @property
    def num_replicas(self) -> int:
        return self._num_replicas

    def reset(self) -> None:
        self._nodes: list[_PyNode] = [_PyNode(-1, self._num_replicas)]
        self._free_list: list[int] = []
        # OrderedDict keyed by node_id; front (last=False) is MRU, back (last=True) is LRU.
        self._lru: list[OrderedDict[int, None]] = [OrderedDict() for _ in range(self._num_replicas)]
        self._replica_tokens: list[int] = [0] * self._num_replicas
        self._live_nodes = 1
        self._seq = 0
        self._total_inserts = 0
        self._total_lookups = 0
        self._total_evictions = 0
        self._total_expirations = 0

    def _alloc_node(self, parent: int) -> int:
        if self._free_list:
            nid = self._free_list.pop()
            node = self._nodes[nid]
            node.parent = parent
            node.edge = []
            node.children = {}
            node.cached_mask = 0
            node.last_touch_ns = [0] * self._num_replicas
            node.touch_seq = [0] * self._num_replicas
            node.alive = True
        else:
            nid = len(self._nodes)
            self._nodes.append(_PyNode(parent, self._num_replicas))
        self._live_nodes += 1
        return nid

    def _has_cached_child(self, node_id: int, replica_id: int) -> bool:
        bit = 1 << replica_id
        return any(
            self._nodes[cid].cached_mask & bit for cid in self._nodes[node_id].children.values()
        )

    def _maybe_prune_upwards(self, node_id: int) -> None:
        cur = node_id
        while cur != 0:
            node = self._nodes[cur]
            if not node.alive or node.cached_mask != 0 or node.children:
                break
            parent_id = node.parent
            key = node.edge[0]
            node.alive = False
            node.edge = []
            node.children = {}
            self._free_list.append(cur)
            self._live_nodes -= 1
            self._nodes[parent_id].children.pop(key, None)
            cur = parent_id

    def _remove_from_replica(
        self,
        node_id: int,
        replica_id: int,
        is_expiration: bool,
    ) -> None:
        bit = 1 << replica_id
        node = self._nodes[node_id]
        if (node.cached_mask & bit) == 0:
            return
        node.cached_mask &= ~bit
        node.last_touch_ns[replica_id] = 0
        node.touch_seq[replica_id] = 0
        self._replica_tokens[replica_id] = max(0, self._replica_tokens[replica_id] - len(node.edge))
        self._lru[replica_id].pop(node_id, None)
        if is_expiration:
            self._total_expirations += 1
        else:
            self._total_evictions += 1
        self._maybe_prune_upwards(node_id)

    def _touch_node(self, node_id: int, replica_id: int, now_ns: int) -> None:
        bit = 1 << replica_id
        node = self._nodes[node_id]
        was_cached = (node.cached_mask & bit) != 0
        node.cached_mask |= bit
        node.last_touch_ns[replica_id] = now_ns
        self._seq += 1
        node.touch_seq[replica_id] = self._seq
        if not was_cached:
            self._replica_tokens[replica_id] += len(node.edge)
        lru = self._lru[replica_id]
        lru[node_id] = None
        lru.move_to_end(node_id, last=False)

    def _evict_lru(self, replica_id: int) -> None:
        cap = self._config.max_tokens_per_replica
        lru = self._lru[replica_id]
        if cap == 0:
            while lru:
                nid = next(reversed(lru))
                self._remove_from_replica(nid, replica_id, False)
            return
        while self._replica_tokens[replica_id] > cap:
            victim = -1
            for nid in reversed(lru):
                if not self._has_cached_child(nid, replica_id):
                    victim = nid
                    break
            if victim < 0:
                break
            self._remove_from_replica(victim, replica_id, False)

    def _insert_before(self, lru: OrderedDict[int, None], target: int, new_key: int) -> None:
        # Rebuild order minimally when splitting an existing edge (rare relative to lookups).
        items = list(lru.keys())
        lru.clear()
        inserted = False
        for k in items:
            if not inserted and k == target:
                lru[new_key] = None
                inserted = True
            lru[k] = None
        if not inserted:
            lru[new_key] = None
            lru.move_to_end(new_key, last=False)

    def _split_edge(self, parent_id: int, child_id: int, split_pos: int) -> int:
        child = self._nodes[child_id]
        first_key = child.edge[0]
        prefix = child.edge[:split_pos]
        suffix = child.edge[split_pos:]
        mid_id = self._alloc_node(parent_id)
        mid = self._nodes[mid_id]
        mid.edge = prefix
        child.edge = suffix
        child.parent = mid_id
        mid.children[suffix[0]] = child_id
        self._nodes[parent_id].children[first_key] = mid_id

        mask = child.cached_mask
        mid.cached_mask = mask
        for r in range(self._num_replicas):
            if mask & (1 << r):
                mid.last_touch_ns[r] = child.last_touch_ns[r]
                mid.touch_seq[r] = child.touch_seq[r]
                self._insert_before(self._lru[r], child_id, mid_id)
        return mid_id

    def insert(
        self,
        replica_id: int,
        tokens: Sequence[int],
        now_ns: int,
    ) -> None:
        if replica_id < 0 or replica_id >= self._num_replicas:
            raise ValueError(f"Invalid replica_id: {replica_id}")
        self._total_inserts += 1
        n = len(tokens)
        if n == 0:
            return
        masked = [t & 0xFFFFFFFFFFFFFFFF for t in tokens]
        path: list[int] = []
        cur = 0
        pos = 0

        while pos < n:
            child_id = self._nodes[cur].children.get(masked[pos])
            if child_id is None:
                leaf = self._alloc_node(cur)
                self._nodes[leaf].edge = masked[pos:]
                self._nodes[cur].children[masked[pos]] = leaf
                path.append(leaf)
                break
            edge = self._nodes[child_id].edge
            common = _common_prefix_len(edge, masked, pos)
            if common == len(edge):
                path.append(child_id)
                cur = child_id
                pos += common
            else:
                mid_id = self._split_edge(cur, child_id, common)
                path.append(mid_id)
                pos += common
                if pos < n:
                    leaf = self._alloc_node(mid_id)
                    self._nodes[leaf].edge = masked[pos:]
                    self._nodes[mid_id].children[masked[pos]] = leaf
                    path.append(leaf)
                break

        for nid in reversed(path):
            self._touch_node(nid, replica_id, now_ns)
        self._evict_lru(replica_id)

    def match_counts(self, tokens: Sequence[int], now_ns: int) -> list[int]:
        out = [0] * self._num_replicas
        n = len(tokens)
        if n == 0:
            return out
        masked = [t & 0xFFFFFFFFFFFFFFFF for t in tokens]
        active_mask = (1 << self._num_replicas) - 1
        cur = 0
        pos = 0
        ttl = self._config.ttl_ns

        while pos < n and active_mask != 0:
            child_id = self._nodes[cur].children.get(masked[pos])
            if child_id is None:
                break
            child = self._nodes[child_id]
            common = _common_prefix_len(child.edge, masked, pos)
            candidates = active_mask & child.cached_mask
            valid_mask = 0
            while candidates:
                lsb = candidates & -candidates
                r = lsb.bit_length() - 1
                candidates ^= lsb
                if not _is_expired(ttl, now_ns, child.last_touch_ns[r]):
                    out[r] += common
                    valid_mask |= 1 << r
            active_mask = valid_mask
            if common < len(child.edge):
                break
            pos += common
            cur = child_id
        return out

    def route(
        self,
        tokens: Sequence[int],
        kv_pressure: Sequence[float],
        queue_depth: Sequence[float],
        healthy: Sequence[bool] | None,
        now_ns: int,
    ) -> RouteDecision:
        if len(kv_pressure) != self._num_replicas or len(queue_depth) != self._num_replicas:
            raise ValueError("kv_pressure and queue_depth length must equal num_replicas")
        if healthy is not None and len(healthy) != self._num_replicas:
            raise ValueError("healthy length must equal num_replicas")

        self._total_lookups += 1
        matched = self.match_counts(tokens, now_ns)
        n = len(tokens)
        denom = 1.0 if n == 0 else float(n)

        has_healthy = False
        has_ok = False
        best_all = 0
        best_all_score = 0.0
        best_ok = 0
        best_ok_score = 0.0
        best_ll = 0
        best_ll_score = 0.0
        scores = [0.0] * self._num_replicas
        overloaded = [False] * self._num_replicas

        for r in range(self._num_replicas):
            if healthy is not None and not healthy[r]:
                continue
            hit_ratio = 0.0 if n == 0 else matched[r] / denom
            sc = (
                self._config.alpha * hit_ratio
                - self._config.beta * kv_pressure[r]
                - self._config.gamma * queue_depth[r]
            )
            scores[r] = sc
            overloaded[r] = (
                kv_pressure[r] >= self._config.max_kv_pressure
                or queue_depth[r] >= self._config.max_queue_depth
            )

            if not has_healthy:
                has_healthy = True
                best_all = r
                best_all_score = sc
                best_ll = r
                best_ll_score = sc
            else:
                if _is_better_score(
                    sc,
                    matched[r],
                    kv_pressure[r],
                    queue_depth[r],
                    r,
                    best_all_score,
                    matched[best_all],
                    kv_pressure[best_all],
                    queue_depth[best_all],
                    best_all,
                ):
                    best_all = r
                    best_all_score = sc
                if _is_less_loaded(
                    kv_pressure[r],
                    queue_depth[r],
                    sc,
                    r,
                    kv_pressure[best_ll],
                    queue_depth[best_ll],
                    best_ll_score,
                    best_ll,
                ):
                    best_ll = r
                    best_ll_score = sc

            if not overloaded[r]:
                if not has_ok:
                    has_ok = True
                    best_ok = r
                    best_ok_score = sc
                elif _is_better_score(
                    sc,
                    matched[r],
                    kv_pressure[r],
                    queue_depth[r],
                    r,
                    best_ok_score,
                    matched[best_ok],
                    kv_pressure[best_ok],
                    queue_depth[best_ok],
                    best_ok,
                ):
                    best_ok = r
                    best_ok_score = sc

        if not has_healthy:
            raise RuntimeError("No healthy replicas available for routing")

        chosen = best_ok if has_ok else best_ll
        shedded = chosen != best_all and overloaded[best_all]
        hit_ratio = 0.0 if n == 0 else matched[chosen] / denom
        return RouteDecision(
            replica_id=chosen,
            score=scores[chosen],
            hit_ratio=hit_ratio,
            matched_tokens=matched[chosen],
            shedded=shedded,
        )

    def get_replica_tokens(self, replica_id: int) -> int:
        if replica_id < 0 or replica_id >= self._num_replicas:
            raise ValueError(f"Invalid replica_id: {replica_id}")
        return self._replica_tokens[replica_id]

    def get_stats(self) -> RouterStats:
        return RouterStats(
            total_nodes=self._live_nodes,
            total_inserts=self._total_inserts,
            total_lookups=self._total_lookups,
            total_evictions=self._total_evictions,
            total_expirations=self._total_expirations,
        )

    def evict_expired(self, now_ns: int) -> None:
        ttl = self._config.ttl_ns
        if ttl == 0:
            return
        for r in range(self._num_replicas):
            expired = [
                nid
                for nid in self._lru[r]
                if _is_expired(ttl, now_ns, self._nodes[nid].last_touch_ns[r])
            ]
            for nid in reversed(expired):
                if self._nodes[nid].alive:
                    self._remove_from_replica(nid, r, True)


def create_prefix_router(
    num_replicas: int,
    config: RouterConfig | None = None,
    backend: Literal["auto", "cpp20", "python"] = "auto",
    lib_path: Path | None = None,
) -> PrefixRouter:
    """Create a prefix router using the C++20 library or pure-Python fallback."""
    if backend == "python":
        return PyRadixPrefixRouter(num_replicas, config)
    if backend == "cpp20":
        return NativeRadixPrefixRouter(num_replicas, config, lib_path=lib_path)
    try:
        return NativeRadixPrefixRouter(num_replicas, config, lib_path=lib_path)
    except (FileNotFoundError, OSError):
        return PyRadixPrefixRouter(num_replicas, config)


def tokenize_to_chunks(text: str, chunk_size: int = 16) -> list[int]:
    """Deterministically map text into 64-bit chunk IDs without external tokenizers."""
    words = text.split()
    if not words:
        return []
    chunks: list[int] = []
    for i in range(0, len(words), chunk_size):
        slice_str = " ".join(words[i : i + chunk_size]).encode("utf-8")
        digest = hashlib.blake2b(slice_str, digest_size=8).digest()
        chunks.append(int.from_bytes(digest, byteorder="little", signed=False))
    return chunks
