# Review and audit computation

All measurements use Node on the development laptop, exclude neural inference and rendering, and alternate three timed repetitions after one warm-up. They are not browser page-load or merchant-throughput claims.

## Review queue

Decorating each candidate once and sharing the group partition avoids repeated feature and group lookups inside the sort comparator. Across six real development snapshots and three queue modes, all 18 complete queue orders match the published implementation exactly.

The median speedup across these cases is **2.36x**, with a range of **1.78x to 4.52x**. The zero-error 512-review replays also retain exactly 12,947 camera and 5,406 notebook relationships.

## Group audit

Heavy-light tree decomposition assigns candidate counterevidence to path ranges. Top-three witnesses are aggregated in a segment tree. Supporting edges retain their original order and are deduplicated by content at each bridge. This preserves floating-point summation and exact review rankings; an earlier difference-array version changed ties and was rejected.

This is an implementation of established data structures, not a new entity-resolution algorithm. The exact-order support pass can still be expensive on dense deep trees. It does not have a blanket logarithmic end-to-end complexity guarantee.

| Case | Listings | Candidates | Direct path median | Range aggregation median | Speedup |
|---|---:|---:|---:|---:|---:|
| camera-101 | 3,865 | 32,133 | 10.03 ms | 13.39 ms | 0.75x |
| camera-103 | 3,865 | 32,133 | 9.50 ms | 13.69 ms | 0.69x |
| camera-107 | 3,865 | 32,133 | 9.19 ms | 13.42 ms | 0.69x |
| notebook-101 | 1,143 | 9,254 | 4.68 ms | 5.18 ms | 0.90x |
| notebook-103 | 1,143 | 9,254 | 3.90 ms | 6.07 ms | 0.64x |
| notebook-107 | 1,143 | 9,254 | 4.08 ms | 4.60 ms | 0.89x |
| synthetic-chain | 1,000 | 10,000 | 1358.26 ms | 133.22 ms | 10.20x |
| synthetic-balanced | 5,000 | 50,000 | 558.98 ms | 344.21 ms | 1.62x |
| synthetic-star | 5,000 | 50,000 | 77.66 ms | 82.93 ms | 0.94x |

Every run checks exact cut sizes, top-three witnesses, support sums and complete support-risk ranking. The 1,000-node synthetic chain improves about tenfold; the real shallow snapshots are already fast and become slightly slower from setup overhead. The synthetic balanced tree improves, while the star does not. All cases are reported.

A preceding 5,000-node / 50,000-candidate chain reference run was stopped after more than six minutes without completing its first warm-up, while its process used approximately 2.8 GB. That incomplete run is not a speedup measurement. The smaller chain above is the completed controlled comparison.

The live app computes audits in a separate worker, preventing audit computation from blocking the page. It terminates the worker after success or error and invalidates audit evidence after catalog, candidate-search or score changes. Repairs remain explicit human decisions.

[Queue measurements](queue-optimization.json) · [Audit measurements](audit-optimization.json)
