#ifndef MINI_GATEWAY_PREFIX_ROUTER_HPP
#define MINI_GATEWAY_PREFIX_ROUTER_HPP

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PrRouter PrRouter;

typedef struct {
    double alpha;
    double beta;
    double gamma;
    uint64_t max_tokens_per_replica;
    uint64_t ttl_ns;
    double max_kv_pressure;
    double max_queue_depth;
} PrConfig;

typedef struct {
    int32_t replica_id;
    double score;
    double hit_ratio;
    uint64_t matched_tokens;
    int32_t shedded;
} PrRouteResult;

typedef struct {
    uint64_t total_nodes;
    uint64_t total_inserts;
    uint64_t total_lookups;
    uint64_t total_evictions;
    uint64_t total_expirations;
} PrStats;

enum PrStatus {
    PR_OK = 0,
    PR_ERR_INVALID_ARG = -1,
    PR_ERR_NO_HEALTHY = -2,
};

PrRouter* pr_create(uint32_t num_replicas, const PrConfig* cfg);
void pr_destroy(PrRouter* router);
void pr_reset(PrRouter* router);

int32_t pr_insert(
    PrRouter* router,
    uint32_t replica_id,
    const uint64_t* tokens,
    size_t len,
    uint64_t now_ns
);

int32_t pr_match_counts(
    PrRouter* router,
    const uint64_t* tokens,
    size_t len,
    uint64_t now_ns,
    uint64_t* out_matched_tokens
);

int32_t pr_route(
    PrRouter* router,
    const uint64_t* tokens,
    size_t len,
    const double* kv_pressure,
    const double* queue_depth,
    const uint8_t* healthy,
    uint64_t now_ns,
    PrRouteResult* out_result
);

int32_t pr_get_replica_tokens(
    const PrRouter* router,
    uint32_t replica_id,
    uint64_t* out_tokens
);

int32_t pr_get_stats(const PrRouter* router, PrStats* out_stats);

int32_t pr_evict_expired(PrRouter* router, uint64_t now_ns);

#ifdef __cplusplus
}
#endif

#endif  // MINI_GATEWAY_PREFIX_ROUTER_HPP
