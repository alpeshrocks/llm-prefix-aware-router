#include "prefix_router.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <list>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

inline size_t common_prefix_len(const uint64_t* a, size_t a_len, const uint64_t* b, size_t b_len) {
    const size_t n = std::min(a_len, b_len);
    size_t i = 0;

#if defined(__aarch64__)
    while (i + 2 <= n) {
        const uint64x2_t va = vld1q_u64(a + i);
        const uint64x2_t vb = vld1q_u64(b + i);
        const uint64x2_t eq = vceqq_u64(va, vb);
        if (vgetq_lane_u64(eq, 0) == 0) {
            return i;
        }
        if (vgetq_lane_u64(eq, 1) == 0) {
            return i + 1;
        }
        i += 2;
    }
#endif

    while (i < n && a[i] == b[i]) {
        ++i;
    }
    return i;
}

inline bool is_expired(uint64_t ttl_ns, uint64_t now_ns, uint64_t last_touch_ns) {
    if (ttl_ns == 0) {
        return false;
    }
    if (now_ns <= last_touch_ns) {
        return false;
    }
    return (now_ns - last_touch_ns) > ttl_ns;
}

inline bool is_better_score(
    double cand_score,
    uint64_t cand_matched,
    double cand_kv,
    double cand_q,
    uint32_t cand_id,
    double best_score,
    uint64_t best_matched,
    double best_kv,
    double best_q,
    uint32_t best_id
) {
    constexpr double kEps = 1e-12;
    if (cand_score > best_score + kEps) {
        return true;
    }
    if (std::fabs(cand_score - best_score) <= kEps) {
        if (cand_matched != best_matched) {
            return cand_matched > best_matched;
        }
        if (std::fabs(cand_kv - best_kv) > kEps) {
            return cand_kv < best_kv;
        }
        if (std::fabs(cand_q - best_q) > kEps) {
            return cand_q < best_q;
        }
        return cand_id < best_id;
    }
    return false;
}

inline bool is_less_loaded(
    double cand_kv,
    double cand_q,
    double cand_score,
    uint32_t cand_id,
    double best_kv,
    double best_q,
    double best_score,
    uint32_t best_id
) {
    constexpr double kEps = 1e-12;
    if (std::fabs(cand_kv - best_kv) > kEps) {
        return cand_kv < best_kv;
    }
    if (std::fabs(cand_q - best_q) > kEps) {
        return cand_q < best_q;
    }
    if (cand_score > best_score + kEps) {
        return true;
    }
    if (std::fabs(cand_score - best_score) <= kEps) {
        return cand_id < best_id;
    }
    return false;
}

struct Node {
    uint32_t parent = std::numeric_limits<uint32_t>::max();
    std::vector<uint64_t> edge;
    std::unordered_map<uint64_t, uint32_t> children;
    uint64_t cached_mask = 0;
    std::vector<uint64_t> last_touch_ns;
    std::vector<uint64_t> touch_seq;
    bool alive = true;
};

}  // namespace

struct PrRouter {
    uint32_t num_replicas = 0;
    PrConfig cfg{};
    std::vector<Node> nodes;
    std::vector<uint32_t> free_list;
    std::vector<std::list<uint32_t>> lru;
    std::vector<std::unordered_map<uint32_t, std::list<uint32_t>::iterator>> lru_pos;
    std::vector<uint64_t> replica_tokens;
    uint64_t live_nodes = 0;
    uint64_t seq = 0;
    PrStats stats{};

    explicit PrRouter(uint32_t n, const PrConfig& c) : num_replicas(n), cfg(c) {
        reset();
    }

    void reset() {
        nodes.clear();
        free_list.clear();
        lru.assign(num_replicas, {});
        lru_pos.assign(num_replicas, {});
        replica_tokens.assign(num_replicas, 0);
        seq = 0;
        stats = PrStats{};

        Node root;
        root.parent = std::numeric_limits<uint32_t>::max();
        root.last_touch_ns.assign(num_replicas, 0);
        root.touch_seq.assign(num_replicas, 0);
        root.alive = true;
        nodes.push_back(std::move(root));
        live_nodes = 1;
        stats.total_nodes = 1;
    }

    uint32_t alloc_node(uint32_t parent) {
        uint32_t id = 0;
        if (!free_list.empty()) {
            id = free_list.back();
            free_list.pop_back();
            Node& node = nodes[id];
            node.parent = parent;
            node.edge.clear();
            node.children.clear();
            node.cached_mask = 0;
            node.last_touch_ns.assign(num_replicas, 0);
            node.touch_seq.assign(num_replicas, 0);
            node.alive = true;
        } else {
            id = static_cast<uint32_t>(nodes.size());
            Node node;
            node.parent = parent;
            node.last_touch_ns.assign(num_replicas, 0);
            node.touch_seq.assign(num_replicas, 0);
            node.alive = true;
            nodes.push_back(std::move(node));
        }
        ++live_nodes;
        stats.total_nodes = live_nodes;
        return id;
    }

    bool has_cached_child(uint32_t node_id, uint32_t replica_id) const {
        const uint64_t bit = uint64_t{1} << replica_id;
        for (const auto& [_, child_id] : nodes[node_id].children) {
            if (nodes[child_id].cached_mask & bit) {
                return true;
            }
        }
        return false;
    }

    void maybe_prune_upwards(uint32_t node_id) {
        uint32_t cur = node_id;
        while (cur != 0) {
            Node& node = nodes[cur];
            if (!node.alive || node.cached_mask != 0 || !node.children.empty()) {
                break;
            }
            const uint32_t parent_id = node.parent;
            const uint64_t key = node.edge[0];
            node.alive = false;
            node.edge.clear();
            node.children.clear();
            free_list.push_back(cur);
            --live_nodes;
            stats.total_nodes = live_nodes;

            nodes[parent_id].children.erase(key);
            cur = parent_id;
        }
    }

    void remove_from_replica(uint32_t node_id, uint32_t replica_id, bool is_expiration) {
        const uint64_t bit = uint64_t{1} << replica_id;
        Node& node = nodes[node_id];
        if ((node.cached_mask & bit) == 0) {
            return;
        }
        node.cached_mask &= ~bit;
        node.last_touch_ns[replica_id] = 0;
        node.touch_seq[replica_id] = 0;
        const uint64_t edge_len = static_cast<uint64_t>(node.edge.size());
        if (replica_tokens[replica_id] >= edge_len) {
            replica_tokens[replica_id] -= edge_len;
        } else {
            replica_tokens[replica_id] = 0;
        }
        auto it = lru_pos[replica_id].find(node_id);
        if (it != lru_pos[replica_id].end()) {
            lru[replica_id].erase(it->second);
            lru_pos[replica_id].erase(it);
        }
        if (is_expiration) {
            ++stats.total_expirations;
        } else {
            ++stats.total_evictions;
        }
        maybe_prune_upwards(node_id);
    }

    void touch_node(uint32_t node_id, uint32_t replica_id, uint64_t now_ns) {
        const uint64_t bit = uint64_t{1} << replica_id;
        Node& node = nodes[node_id];
        const bool was_cached = (node.cached_mask & bit) != 0;
        node.cached_mask |= bit;
        node.last_touch_ns[replica_id] = now_ns;
        node.touch_seq[replica_id] = ++seq;
        if (!was_cached) {
            replica_tokens[replica_id] += static_cast<uint64_t>(node.edge.size());
        }

        auto& lst = lru[replica_id];
        auto& pos = lru_pos[replica_id];
        auto it = pos.find(node_id);
        if (it != pos.end()) {
            lst.splice(lst.begin(), lst, it->second);
        } else {
            lst.push_front(node_id);
            pos[node_id] = lst.begin();
        }
    }

    void evict_lru(uint32_t replica_id) {
        if (cfg.max_tokens_per_replica == 0) {
            while (!lru[replica_id].empty()) {
                const uint32_t nid = lru[replica_id].back();
                remove_from_replica(nid, replica_id, false);
            }
            return;
        }

        while (replica_tokens[replica_id] > cfg.max_tokens_per_replica) {
            uint32_t victim = std::numeric_limits<uint32_t>::max();
            for (auto rit = lru[replica_id].rbegin(); rit != lru[replica_id].rend(); ++rit) {
                if (!has_cached_child(*rit, replica_id)) {
                    victim = *rit;
                    break;
                }
            }
            if (victim == std::numeric_limits<uint32_t>::max()) {
                break;
            }
            remove_from_replica(victim, replica_id, false);
        }
    }

    void evict_expired_all(uint64_t now_ns) {
        if (cfg.ttl_ns == 0) {
            return;
        }
        std::vector<uint32_t> expired;
        for (uint32_t r = 0; r < num_replicas; ++r) {
            expired.clear();
            for (uint32_t nid : lru[r]) {
                if (is_expired(cfg.ttl_ns, now_ns, nodes[nid].last_touch_ns[r])) {
                    expired.push_back(nid);
                }
            }
            // Remove leaf-first by sorting deepest / reverse LRU order (already MRU->LRU).
            for (auto rit = expired.rbegin(); rit != expired.rend(); ++rit) {
                if (nodes[*rit].alive) {
                    remove_from_replica(*rit, r, true);
                }
            }
        }
    }

    uint32_t split_edge(uint32_t parent_id, uint32_t child_id, size_t split_pos) {
        const uint64_t first_key = nodes[child_id].edge[0];
        const uint32_t mid_id = alloc_node(parent_id);

        // Copy edge prefix and suffix before modifying vector references.
        std::vector<uint64_t> prefix(
            nodes[child_id].edge.begin(),
            nodes[child_id].edge.begin() + static_cast<std::ptrdiff_t>(split_pos)
        );
        std::vector<uint64_t> suffix(
            nodes[child_id].edge.begin() + static_cast<std::ptrdiff_t>(split_pos),
            nodes[child_id].edge.end()
        );
        const uint64_t suffix_key = suffix[0];

        Node& mid = nodes[mid_id];
        Node& child = nodes[child_id];
        mid.edge = std::move(prefix);
        child.edge = std::move(suffix);
        child.parent = mid_id;
        mid.children[suffix_key] = child_id;
        nodes[parent_id].children[first_key] = mid_id;

        // Preserve exact per-replica residency and LRU ordering:
        // mid sits immediately closer to MRU than child so child stays leaf-evictable first.
        const uint64_t mask = child.cached_mask;
        mid.cached_mask = mask;
        for (uint32_t r = 0; r < num_replicas; ++r) {
            if ((mask & (uint64_t{1} << r)) != 0) {
                mid.last_touch_ns[r] = child.last_touch_ns[r];
                mid.touch_seq[r] = child.touch_seq[r];
                auto it = lru_pos[r].find(child_id);
                if (it != lru_pos[r].end()) {
                    auto mid_it = lru[r].insert(it->second, mid_id);
                    lru_pos[r][mid_id] = mid_it;
                } else {
                    lru[r].push_front(mid_id);
                    lru_pos[r][mid_id] = lru[r].begin();
                }
            }
        }
        return mid_id;
    }

    void insert(uint32_t replica_id, const uint64_t* tokens, size_t len, uint64_t now_ns) {
        ++stats.total_inserts;
        if (len == 0) {
            return;
        }
        std::vector<uint32_t> path;
        path.reserve(16);

        uint32_t cur = 0;
        size_t pos = 0;

        while (pos < len) {
            auto it = nodes[cur].children.find(tokens[pos]);
            if (it == nodes[cur].children.end()) {
                const uint32_t leaf = alloc_node(cur);
                nodes[leaf].edge.assign(tokens + pos, tokens + len);
                nodes[cur].children[tokens[pos]] = leaf;
                path.push_back(leaf);
                break;
            }

            const uint32_t child_id = it->second;
            const size_t common = common_prefix_len(
                nodes[child_id].edge.data(),
                nodes[child_id].edge.size(),
                tokens + pos,
                len - pos
            );

            if (common == nodes[child_id].edge.size()) {
                path.push_back(child_id);
                cur = child_id;
                pos += common;
            } else {
                const uint32_t mid_id = split_edge(cur, child_id, common);
                path.push_back(mid_id);
                pos += common;
                if (pos < len) {
                    const uint32_t leaf = alloc_node(mid_id);
                    nodes[leaf].edge.assign(tokens + pos, tokens + len);
                    nodes[mid_id].children[tokens[pos]] = leaf;
                    path.push_back(leaf);
                }
                break;
            }
        }

        // Touch deepest node first so parent nodes end up strictly closer to MRU.
        for (auto rit = path.rbegin(); rit != path.rend(); ++rit) {
            touch_node(*rit, replica_id, now_ns);
        }
        evict_lru(replica_id);
    }

    void match_counts(const uint64_t* tokens, size_t len, uint64_t now_ns, uint64_t* out) {
        for (uint32_t r = 0; r < num_replicas; ++r) {
            out[r] = 0;
        }
        if (len == 0) {
            return;
        }

        uint64_t active_mask =
            (num_replicas == 64) ? ~uint64_t{0} : ((uint64_t{1} << num_replicas) - 1);
        uint32_t cur = 0;
        size_t pos = 0;

        while (pos < len && active_mask != 0) {
            auto it = nodes[cur].children.find(tokens[pos]);
            if (it == nodes[cur].children.end()) {
                break;
            }
            const uint32_t child_id = it->second;
            const Node& child = nodes[child_id];
            const size_t common =
                common_prefix_len(child.edge.data(), child.edge.size(), tokens + pos, len - pos);

            uint64_t candidates = active_mask & child.cached_mask;
            uint64_t valid_mask = 0;
            while (candidates != 0) {
                const uint32_t r = static_cast<uint32_t>(__builtin_ctzll(candidates));
                candidates &= (candidates - 1);
                if (!is_expired(cfg.ttl_ns, now_ns, child.last_touch_ns[r])) {
                    out[r] += static_cast<uint64_t>(common);
                    valid_mask |= (uint64_t{1} << r);
                }
            }
            active_mask = valid_mask;
            if (common < child.edge.size()) {
                break;
            }
            pos += common;
            cur = child_id;
        }
    }
};

extern "C" {

PrRouter* pr_create(uint32_t num_replicas, const PrConfig* cfg) {
    if (num_replicas == 0 || num_replicas > 64 || cfg == nullptr) {
        return nullptr;
    }
    return new PrRouter(num_replicas, *cfg);
}

void pr_destroy(PrRouter* router) {
    delete router;
}

void pr_reset(PrRouter* router) {
    if (router != nullptr) {
        router->reset();
    }
}

int32_t pr_insert(
    PrRouter* router,
    uint32_t replica_id,
    const uint64_t* tokens,
    size_t len,
    uint64_t now_ns
) {
    if (router == nullptr || replica_id >= router->num_replicas) {
        return PR_ERR_INVALID_ARG;
    }
    if (len > 0 && tokens == nullptr) {
        return PR_ERR_INVALID_ARG;
    }
    router->insert(replica_id, tokens, len, now_ns);
    return PR_OK;
}

int32_t pr_match_counts(
    PrRouter* router,
    const uint64_t* tokens,
    size_t len,
    uint64_t now_ns,
    uint64_t* out_matched_tokens
) {
    if (router == nullptr || out_matched_tokens == nullptr) {
        return PR_ERR_INVALID_ARG;
    }
    if (len > 0 && tokens == nullptr) {
        return PR_ERR_INVALID_ARG;
    }
    router->match_counts(tokens, len, now_ns, out_matched_tokens);
    return PR_OK;
}

int32_t pr_route(
    PrRouter* router,
    const uint64_t* tokens,
    size_t len,
    const double* kv_pressure,
    const double* queue_depth,
    const uint8_t* healthy,
    uint64_t now_ns,
    PrRouteResult* out_result
) {
    if (router == nullptr || kv_pressure == nullptr || queue_depth == nullptr ||
        out_result == nullptr) {
        return PR_ERR_INVALID_ARG;
    }
    if (len > 0 && tokens == nullptr) {
        return PR_ERR_INVALID_ARG;
    }

    ++router->stats.total_lookups;

    uint64_t matched[64];
    router->match_counts(tokens, len, now_ns, matched);

    const double denom = (len == 0) ? 1.0 : static_cast<double>(len);
    bool has_healthy = false;
    bool has_non_overloaded = false;

    uint32_t best_all = 0;
    double best_all_score = 0.0;
    uint32_t best_ok = 0;
    double best_ok_score = 0.0;
    uint32_t best_least_loaded = 0;
    double best_ll_score = 0.0;

    double scores[64];
    bool overloaded[64];

    for (uint32_t r = 0; r < router->num_replicas; ++r) {
        if (healthy != nullptr && healthy[r] == 0) {
            continue;
        }
        const double hit_ratio = (len == 0) ? 0.0 : static_cast<double>(matched[r]) / denom;
        const double sc = router->cfg.alpha * hit_ratio - router->cfg.beta * kv_pressure[r] -
                          router->cfg.gamma * queue_depth[r];
        scores[r] = sc;
        overloaded[r] = (kv_pressure[r] >= router->cfg.max_kv_pressure) ||
                        (queue_depth[r] >= router->cfg.max_queue_depth);

        if (!has_healthy) {
            has_healthy = true;
            best_all = r;
            best_all_score = sc;
            best_least_loaded = r;
            best_ll_score = sc;
        } else {
            if (is_better_score(
                    sc,
                    matched[r],
                    kv_pressure[r],
                    queue_depth[r],
                    r,
                    best_all_score,
                    matched[best_all],
                    kv_pressure[best_all],
                    queue_depth[best_all],
                    best_all
                )) {
                best_all = r;
                best_all_score = sc;
            }
            if (is_less_loaded(
                    kv_pressure[r],
                    queue_depth[r],
                    sc,
                    r,
                    kv_pressure[best_least_loaded],
                    queue_depth[best_least_loaded],
                    best_ll_score,
                    best_least_loaded
                )) {
                best_least_loaded = r;
                best_ll_score = sc;
            }
        }

        if (!overloaded[r]) {
            if (!has_non_overloaded) {
                has_non_overloaded = true;
                best_ok = r;
                best_ok_score = sc;
            } else if (is_better_score(
                           sc,
                           matched[r],
                           kv_pressure[r],
                           queue_depth[r],
                           r,
                           best_ok_score,
                           matched[best_ok],
                           kv_pressure[best_ok],
                           queue_depth[best_ok],
                           best_ok
                       )) {
                best_ok = r;
                best_ok_score = sc;
            }
        }
    }

    if (!has_healthy) {
        return PR_ERR_NO_HEALTHY;
    }

    const uint32_t chosen = has_non_overloaded ? best_ok : best_least_loaded;
    const int32_t shedded = (chosen != best_all && overloaded[best_all]) ? 1 : 0;

    out_result->replica_id = static_cast<int32_t>(chosen);
    out_result->score = scores[chosen];
    out_result->hit_ratio = (len == 0) ? 0.0 : static_cast<double>(matched[chosen]) / denom;
    out_result->matched_tokens = matched[chosen];
    out_result->shedded = shedded;
    return PR_OK;
}

int32_t pr_get_replica_tokens(
    const PrRouter* router,
    uint32_t replica_id,
    uint64_t* out_tokens
) {
    if (router == nullptr || replica_id >= router->num_replicas || out_tokens == nullptr) {
        return PR_ERR_INVALID_ARG;
    }
    *out_tokens = router->replica_tokens[replica_id];
    return PR_OK;
}

int32_t pr_get_stats(const PrRouter* router, PrStats* out_stats) {
    if (router == nullptr || out_stats == nullptr) {
        return PR_ERR_INVALID_ARG;
    }
    *out_stats = router->stats;
    return PR_OK;
}

int32_t pr_evict_expired(PrRouter* router, uint64_t now_ns) {
    if (router == nullptr) {
        return PR_ERR_INVALID_ARG;
    }
    router->evict_expired_all(now_ns);
    return PR_OK;
}

}  // extern "C"
