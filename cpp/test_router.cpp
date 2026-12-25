#include "prefix_router.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

void test_prefix_matching_and_split() {
    PrConfig cfg{
        .alpha = 2.0,
        .beta = 1.0,
        .gamma = 0.25,
        .max_tokens_per_replica = 1000,
        .ttl_ns = 0,
        .max_kv_pressure = 0.9,
        .max_queue_depth = 8.0,
    };
    PrRouter* r = pr_create(4, &cfg);
    assert(r != nullptr);

    const std::vector<uint64_t> p1 = {10, 20, 30, 40, 50};
    const std::vector<uint64_t> p2 = {10, 20, 30, 99, 100};
    const std::vector<uint64_t> q_partial = {10, 20, 77};
    const std::vector<uint64_t> q_deep = {10, 20, 30, 99, 100, 101};

    assert(pr_insert(r, 0, p1.data(), p1.size(), 100) == PR_OK);
    assert(pr_insert(r, 1, p2.data(), p2.size(), 200) == PR_OK);

    uint64_t matched[4] = {};
    assert(pr_match_counts(r, q_partial.data(), q_partial.size(), 300, matched) == PR_OK);
    assert(matched[0] == 2);
    assert(matched[1] == 2);
    assert(matched[2] == 0);
    assert(matched[3] == 0);

    assert(pr_match_counts(r, q_deep.data(), q_deep.size(), 300, matched) == PR_OK);
    assert(matched[0] == 3);
    assert(matched[1] == 5);
    assert(matched[2] == 0);

    uint64_t tok0 = 0;
    uint64_t tok1 = 0;
    assert(pr_get_replica_tokens(r, 0, &tok0) == PR_OK);
    assert(pr_get_replica_tokens(r, 1, &tok1) == PR_OK);
    assert(tok0 == 5);
    assert(tok1 == 5);

    // Partial match inside an unsplit edge (length 11/12 exercises NEON + scalar tail).
    const std::vector<uint64_t> p3 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    const std::vector<uint64_t> q3 = {1, 2, 3, 4, 5, 6, 7, 99, 9, 10, 11};
    assert(pr_insert(r, 2, p3.data(), p3.size(), 400) == PR_OK);
    assert(pr_match_counts(r, q3.data(), q3.size(), 500, matched) == PR_OK);
    assert(matched[2] == 7);

    pr_destroy(r);
}

void test_lru_eviction() {
    PrConfig cfg{
        .alpha = 2.0,
        .beta = 1.0,
        .gamma = 0.25,
        .max_tokens_per_replica = 8,
        .ttl_ns = 0,
        .max_kv_pressure = 0.9,
        .max_queue_depth = 8.0,
    };
    PrRouter* r = pr_create(2, &cfg);
    assert(r != nullptr);

    const std::vector<uint64_t> a = {1, 2, 3, 4};
    const std::vector<uint64_t> b = {5, 6, 7, 8};
    const std::vector<uint64_t> c = {9, 10, 11, 12};

    assert(pr_insert(r, 0, a.data(), a.size(), 10) == PR_OK);
    assert(pr_insert(r, 0, b.data(), b.size(), 20) == PR_OK);
    // Touch a again so b becomes LRU.
    assert(pr_insert(r, 0, a.data(), a.size(), 30) == PR_OK);
    // Inserting c forces eviction of b.
    assert(pr_insert(r, 0, c.data(), c.size(), 40) == PR_OK);

    uint64_t tokens = 0;
    assert(pr_get_replica_tokens(r, 0, &tokens) == PR_OK);
    assert(tokens <= 8);

    uint64_t matched[2] = {};
    assert(pr_match_counts(r, a.data(), a.size(), 50, matched) == PR_OK);
    assert(matched[0] == 4);
    assert(pr_match_counts(r, b.data(), b.size(), 50, matched) == PR_OK);
    assert(matched[0] == 0);
    assert(pr_match_counts(r, c.data(), c.size(), 50, matched) == PR_OK);
    assert(matched[0] == 4);

    pr_destroy(r);
}

void test_ttl_decay_and_evict() {
    PrConfig cfg{
        .alpha = 2.0,
        .beta = 1.0,
        .gamma = 0.25,
        .max_tokens_per_replica = 100,
        .ttl_ns = 1000,
        .max_kv_pressure = 0.9,
        .max_queue_depth = 8.0,
    };
    PrRouter* r = pr_create(2, &cfg);
    assert(r != nullptr);

    const std::vector<uint64_t> sys = {100, 101, 102, 103};
    const std::vector<uint64_t> branch = {100, 101, 102, 103, 200, 201};

    assert(pr_insert(r, 0, sys.data(), sys.size(), 100) == PR_OK);
    assert(pr_insert(r, 0, branch.data(), branch.size(), 800) == PR_OK);

    uint64_t matched[2] = {};
    assert(pr_match_counts(r, branch.data(), branch.size(), 1200, matched) == PR_OK);
    assert(matched[0] == 6);

    // At t=1900, both are expired (last touch of sys was refreshed to 800 when branch inserted).
    assert(pr_match_counts(r, branch.data(), branch.size(), 1900, matched) == PR_OK);
    assert(matched[0] == 0);

    assert(pr_evict_expired(r, 1900) == PR_OK);
    uint64_t tokens = 0;
    assert(pr_get_replica_tokens(r, 0, &tokens) == PR_OK);
    assert(tokens == 0);

    PrStats st{};
    assert(pr_get_stats(r, &st) == PR_OK);
    assert(st.total_expirations >= 2);

    pr_destroy(r);
}

void test_scoring_and_hotspot_shedding() {
    PrConfig cfg{
        .alpha = 2.0,
        .beta = 1.0,
        .gamma = 0.25,
        .max_tokens_per_replica = 1000,
        .ttl_ns = 0,
        .max_kv_pressure = 0.9,
        .max_queue_depth = 8.0,
    };
    PrRouter* r = pr_create(3, &cfg);
    assert(r != nullptr);

    const std::vector<uint64_t> prefix = {1, 2, 3, 4};
    assert(pr_insert(r, 1, prefix.data(), prefix.size(), 10) == PR_OK);

    double kv[3] = {0.2, 0.2, 0.5};
    double q[3] = {0.0, 0.0, 0.0};
    uint8_t healthy[3] = {1, 1, 1};
    PrRouteResult res{};

    // Normal case: replica 1 wins on prefix affinity.
    assert(pr_route(r, prefix.data(), prefix.size(), kv, q, healthy, 20, &res) == PR_OK);
    assert(res.replica_id == 1);
    assert(res.matched_tokens == 4);
    assert(std::fabs(res.hit_ratio - 1.0) < 1e-12);
    assert(res.shedded == 0);

    // Hot-spot shedding: replica 1 has high KV pressure (>= 0.9) and long queue.
    kv[1] = 0.95;
    q[1] = 2.0;
    assert(pr_route(r, prefix.data(), prefix.size(), kv, q, healthy, 30, &res) == PR_OK);
    assert(res.replica_id == 0);
    assert(res.shedded == 1);

    // Unhealthy replica is skipped.
    healthy[0] = 0;
    kv[1] = 0.2;
    q[1] = 0.0;
    healthy[1] = 0;
    assert(pr_route(r, prefix.data(), prefix.size(), kv, q, healthy, 40, &res) == PR_OK);
    assert(res.replica_id == 2);

    healthy[2] = 0;
    assert(pr_route(r, prefix.data(), prefix.size(), kv, q, healthy, 50, &res) == PR_ERR_NO_HEALTHY);

    pr_destroy(r);
}

void run_benchmark(const std::string& jsonl_path) {
    constexpr uint32_t kReplicas = 4;
    constexpr size_t kPrefixes = 10000;
    constexpr size_t kLookups = 10000;
    constexpr size_t kSharedLen = 32;
    constexpr size_t kTotalLen = 96;

    PrConfig cfg{
        .alpha = 2.0,
        .beta = 1.0,
        .gamma = 0.2,
        .max_tokens_per_replica = 2'000'000,
        .ttl_ns = 0,
        .max_kv_pressure = 0.90,
        .max_queue_depth = 8.0,
    };
    PrRouter* r = pr_create(kReplicas, &cfg);
    assert(r != nullptr);

    std::mt19937_64 rng(42);
    std::vector<std::vector<uint64_t>> corpus(kPrefixes);
    uint64_t now_ns = 1;

    // 16 shared system prompt templates with distinct branch suffixes.
    std::vector<std::vector<uint64_t>> templates(16);
    for (size_t t = 0; t < templates.size(); ++t) {
        templates[t].resize(kSharedLen);
        for (size_t i = 0; i < kSharedLen; ++i) {
            templates[t][i] = splitmix64((t + 1) * 10000 + i);
        }
    }

    for (size_t p = 0; p < kPrefixes; ++p) {
        const auto& tmpl = templates[p % templates.size()];
        auto& seq = corpus[p];
        seq.reserve(kTotalLen);
        seq.insert(seq.end(), tmpl.begin(), tmpl.end());
        for (size_t i = kSharedLen; i < kTotalLen; ++i) {
            seq.push_back(splitmix64(p * 256 + i + 1000000));
        }
        pr_insert(r, static_cast<uint32_t>(p % kReplicas), seq.data(), seq.size(), now_ns++);
    }

    // Mix: 70% exact prefix hits, 20% shared-template branches, 10% cold misses.
    std::vector<std::vector<uint64_t>> queries(kLookups);
    for (size_t i = 0; i < kLookups; ++i) {
        const uint64_t bucket = i % 10;
        if (bucket < 7) {
            queries[i] = corpus[rng() % kPrefixes];
        } else if (bucket < 9) {
            const auto& tmpl = templates[rng() % templates.size()];
            queries[i].insert(queries[i].end(), tmpl.begin(), tmpl.end());
            for (size_t k = kSharedLen; k < kTotalLen; ++k) {
                queries[i].push_back(splitmix64(0xbeef0000ULL + i * 128 + k));
            }
        } else {
            queries[i].resize(kTotalLen);
            for (size_t k = 0; k < kTotalLen; ++k) {
                queries[i][k] = splitmix64(0xcafe0000ULL + i * 128 + k);
            }
        }
    }

    const double kv[kReplicas] = {0.25, 0.45, 0.30, 0.60};
    const double q[kReplicas] = {0.0, 2.0, 1.0, 3.0};
    const uint8_t healthy[kReplicas] = {1, 1, 1, 1};
    PrRouteResult res{};

    // Warmup
    for (size_t i = 0; i < 200; ++i) {
        pr_route(r, queries[i].data(), queries[i].size(), kv, q, healthy, now_ns, &res);
    }

    std::vector<double> lat_us;
    lat_us.reserve(kLookups);
    uint64_t hit_sum = 0;

    for (size_t i = 0; i < kLookups; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        const int32_t rc =
            pr_route(r, queries[i].data(), queries[i].size(), kv, q, healthy, now_ns, &res);
        const auto t1 = std::chrono::steady_clock::now();
        assert(rc == PR_OK);
        hit_sum += res.matched_tokens;
        lat_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }

    std::sort(lat_us.begin(), lat_us.end());
    auto pct = [&](double p) -> double {
        const size_t idx = static_cast<size_t>(std::min(
            static_cast<double>(lat_us.size() - 1),
            std::floor(p * static_cast<double>(lat_us.size() - 1))
        ));
        return lat_us[idx];
    };

    double load_avg[1] = {0.0};
    getloadavg(load_avg, 1);

    const double p50 = pct(0.50);
    const double p95 = pct(0.95);
    const double p99 = pct(0.99);
    const double mean_hit =
        static_cast<double>(hit_sum) / static_cast<double>(kLookups * kTotalLen);

    PrStats st{};
    pr_get_stats(r, &st);

    std::cout << std::fixed << std::setprecision(3)
              << "cpp_microbench cached_prefixes=" << kPrefixes
              << " lookups=" << kLookups
              << " nodes=" << st.total_nodes
              << " p50_us=" << p50
              << " p95_us=" << p95
              << " p99_us=" << p99
              << " mean_hit_ratio=" << mean_hit
              << " load_avg_1m=" << load_avg[0] << "\n";

    if (!jsonl_path.empty()) {
        std::ofstream out(jsonl_path, std::ios::out | std::ios::trunc);
        out << std::fixed << std::setprecision(6)
            << "{\"engine\":\"cpp20\",\"cached_prefixes\":" << kPrefixes
            << ",\"lookups\":" << kLookups
            << ",\"total_nodes\":" << st.total_nodes
            << ",\"p50_us\":" << p50
            << ",\"p95_us\":" << p95
            << ",\"p99_us\":" << p99
            << ",\"mean_hit_ratio\":" << mean_hit
            << ",\"load_avg_1m\":" << load_avg[0]
            << ",\"is_simulated\":false}\n";
    }

    pr_destroy(r);
}

}  // namespace

int main(int argc, char** argv) {
    test_prefix_matching_and_split();
    test_lru_eviction();
    test_ttl_decay_and_evict();
    test_scoring_and_hotspot_shedding();
    std::cout << "cpp_tests_passed=4\n";

    bool do_bench = false;
    std::string jsonl_path;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--bench") {
            do_bench = true;
        } else if (arg == "--jsonl" && i + 1 < argc) {
            jsonl_path = argv[++i];
        }
    }
    if (do_bench) {
        run_benchmark(jsonl_path);
    }
    return 0;
}
