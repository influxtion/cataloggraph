# What is distinctive, and what is established work?

CatalogGraph is an independently implemented product-identity application with trained models and measured systems work. It is **not an established new entity-resolution algorithm**, a reproduction of Shopify's internal system, or a state-of-the-art result. The original contribution is the concrete implementation and experiments; research novelty would require a new method with convincing comparisons beyond this project.

| System or research | Existing capability | What the comparison means for CatalogGraph |
|---|---|---|
| [Dedupe](https://docs.dedupe.io/en/latest/) | Learns matching weights and blocking rules from human labels; supports active learning and clustering. | Human-assisted deduplication and review interfaces are established. Our matched-pair comparator uses the library, not the commercial Dedupe.io service; it does not compare its full workflow. |
| [Splink](https://moj-analytical-services.github.io/splink/) | Fellegi-Sunter probabilistic linkage, explainable diagnostics, DuckDB and distributed backends. Its documented scale greatly exceeds this browser workspace. | We cannot claim superior scale. Splink targets multiple structured fields and explicitly cautions against single bag-of-words inputs; our unstructured product-text task differs. No matched-data Splink benchmark was run. |
| [Ditto](https://www.vldb.org/pvldb/vol14/p50-li.pdf) | Transformer-based entity matching with domain knowledge and augmentation. | Fine-tuning RoBERTa for matching is established. Our three-seed MixDA experiment is a controlled adaptation, not a full-paper reproduction. |
| [BEACON, SIGMOD 2026](https://github.com/nbpulsone/BEACON) | Distribution-aware, budget-aware training and resampling across product domains. | Budget awareness and cross-domain matching are active research topics, not ideas invented here. Its training-label budget differs from our inference and review budgets; no head-to-head win is claimed. |
| [Fault-Tolerant Entity Resolution with the Crowd](https://arxiv.org/abs/1512.00537) and [PERC](https://www.vldb.org/pvldb/vol11/p1922-ke.pdf) | Reason about noisy human evidence and select subsequent questions using graph uncertainty or reliability. | Noisy-feedback auditing is established research. Our bridge-support ranking is a heuristic adaptation with explicit ablations, not a PERC reproduction or a new theoretical guarantee. |
| [Shopify cross-store clustering](https://shopify.engineering/catalog-clustering-part-ii) | ANN retrieval, tiered pair scoring, graph partitioning, learned cluster merges, graph-aware inference queues and feature/model-keyed caching. | The architecture is directly relevant, but substantially smaller. Shopify's UPID groups related variants; our benchmarks primarily label exact product identities. |

## Direct matched-data result

The public Dedupe 3.0.3 API was trained and scored on the same examples as the released matcher. The validation-selected text configuration reaches **33.02 test F1**, versus **73.03** for the browser cascade. The portable feature classifier is a stronger baseline at **60.24**. All three Dedupe configurations and their frozen thresholds are retained. This demonstrates a task-specific advantage, not superiority over Dedupe's full workflow or other data types. [Matched-data study](dedupe-study.md)

## Defensible differentiation

- Actual 125M-parameter inference inside a browser worker, with a fully executed 4,500-pair WebAssembly audit and local catalog data.
- A complete reversible review workflow: Shopify variant CSV import, content-keyed scores, positive and negative group constraints, edit invalidation, export, exact split previews and repair undo.
- Retrieval, inference and queue costs measured separately. A 200,000-offer research index is not mislabeled as a 200,000-item browser clustering workload.
- Frozen selections, public trained artifacts, raw predictions, matched-budget comparisons, independent noise-seed evaluation and visible failed hypotheses.

These differentiate the delivered project as an engineering artifact. They do not establish that no other tool combines similar features.

## Biggest remaining weakness

The deployed matcher reaches 73.03 F1 and 71.16% precision on the difficult unseen-product pair test. Human confirmation remains essential. Exact-product labels differ from merchant variant semantics, and synthetic independent reviewer errors do not establish real reviewer behavior. Graph coverage can be dominated by large products.

The new repair study directly tests the perfect-reviewer assumption. It improves notebook contamination, but the predeclared cross-category promotion rule fails; the simpler impact baseline remains competitive. The remaining research challenge is reliable, domain-general allocation of review effort under systematic, correlated mistakes. The present evidence does not justify claiming that problem is solved.

[Controlled neural study](controlled-study.md) · [Noisy-review repair study](repair-study.md) · [Dedupe protocol](dedupe-protocol.json)

Sources checked November 29, 2026. Tool capabilities and published research results are not directly comparable benchmark scores; project measurements are reported separately.

## Correlated-review follow-up

The subsequent disjoint-path cross-check is tested against 40 direct-audit baselines across three public domains and three error mechanisms, with policy selection frozen before 180 evaluation trials. It reduces remaining false relationships by 67.3% versus the development-selected strongest direct baseline under persistent pair-content misconceptions, retaining 99.991% of initially correct relationships. The paired interval excludes zero for this pooled condition; the camera-only comparison remains uncertain. Source-wide gains do not establish superiority, and identity-wide misconceptions show no gain. The promotion rule fails. These results improve the project's evidence but do not establish a general solution to correlated human error or research novelty. [Complete follow-up](repair-correlated-study.md)

## Fresh-seed replication and conservative follow-up

A further 180 trials retain the frozen previous method and its direct-confirmation reference. Under pair-shared misconceptions, the previous method leaves 5,490 versus 10,324 false relationships: 46.8% fewer, retaining 100% of initially correct relationships. The paired 95% interval is 1,530 to 8,325 fewer; Holm-adjusted p across three secondary conditions is 0.0093. This repeats the direction of the original result with a smaller effect. Source-shared superiority remains unsupported.

Twelve new conservative confirmation configurations were also tested in development; the chosen one failed to beat the prior best on fresh evaluation. The live cross-check now stops on contradictory matching evidence, but that behavioral change is not advertised as an overall accuracy improvement. These experiments support a substantial internship project, not a new state-of-the-art algorithm. [Full study](repair-veto-study.md)
