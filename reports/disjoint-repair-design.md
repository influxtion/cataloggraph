# Disjoint-path review challenges

A positive review creates an edge in a merge forest. One wrong edge may imply hundreds of false product relationships. Auditing the same pair repeatedly can suppress independent mistakes, but cannot resolve a misconception shared by every reviewer of that pair.

## Implemented mechanism

For a proposed bridge audit, remove the bridge temporarily and explore up to two hops from each endpoint. Consider up to 24 nearby listings on each side. Construct alternative pairs across the cut, deduplicate their product-text content, prefer unseen source pairs, and require their paths outside the bridge to be edge-disjoint. The selector receives catalog text, sources, and existing decisions; it never receives benchmark identities or unrevealed model predictions.

The final confirmation rule starts with one alternative question. A same-product answer stops the check. A different-product answer triggers two further questions. Three different-product answers support a split. If the three answers disagree with two different-product votes, the original pair receives a fourth confirmation; splitting requires that answer also to be different. The method reserves four judgments before beginning another audit and never exceeds the 96-judgment cap. The strongest direct baseline uses the same stopping and confirmation rule on the original pair.

If three distinct alternative paths are unavailable, the offline policy falls back to asking the original pair first, with the alternatives that exist. The live UI does not ask one person to repeat identical questions as if they were independent votes: it explains that the connection lacks sufficient independent listing paths and leaves manual review available.

## Why disjoint paths matter

Assume the target bridge is correct and reviewers answer the alternative questions correctly. A different-product answer across that bridge implies that at least one *other* positive edge on that question's path is incorrect. If two such paths share no off-target edges, the two contradictions cannot both be explained by the same neighboring wrong edge. Three disjoint contradictory paths require at least three distinct off-target errors, or a wrong target bridge.

This is a deterministic structural observation, **not a probability guarantee**. Edge-disjoint paths can still share endpoints, sources, incomplete descriptions, and reviewer misconceptions. The experiment explicitly tests persistent pair-content and source-pair errors. It does not assume graph separation makes humans independent.

## Development findings retained

- Naive alternative questions reused the same neighboring paths and could blame an innocent bridge. Those v1 outcomes are retained.
- Disjoint paths removed that structural dependence, but ordinary majority voting still occasionally cut large correct groups. The v2 outcomes are retained.
- Unanimous questions reduced harmful splits but missed some correct repairs. The v3 outcomes are retained.
- The frozen v4 confirmation rule asks an extra question when votes disagree. It also tests model-code conflicts and component-balanced allocation alongside every prior ranking.

Development used five noise seeds in cameras and notebooks only. Commit `b701d8a262b98bd3348ebc4fd4cd8238fa11d862` freezes the candidate `identifier-impact/diverse`, the strongest development baseline `identifier-impact/confirmed`, and the evaluation protocol before evaluation. All 40 direct-baseline combinations and all 10 alternative-question policies are evaluated, rather than hiding unfavorable comparisons. Monitor is reserved for repair-policy transfer, though it appeared in earlier graph experiments.

The 3% marginal-error scenarios are: independent reviewer error; a 2% persistent pair-content misconception plus residual independent error; and a 2% persistent source-pair misconception plus residual error. Initial and secondary reviewers share the systematic component. The source model is deliberately broad: it is a synthetic stress mechanism, not a measured description of merchant reviewers.

## Live behavior

The browser uses the same challenge selector, ranking function, and confirmation state machine as the experiment. It shows listing titles, descriptions, variants, SKUs, and sources. The cross-check produces guidance only. A user must explicitly apply a split, and can undo it. The interface states that one person's answers are not independent votes or a measured error guarantee.

## Relation to prior work

[PERC](https://arxiv.org/abs/1701.08288) and [fault-tolerant entity resolution](https://arxiv.org/abs/1512.00537) already study question selection and graph reasoning with noisy crowds. This implementation is not a claim that crowd-error correction, redundant questions, or graph contradictions are new. Its contribution is a concrete, browser-local workflow and controlled tests of alternative-pair challenges under stated correlation mechanisms. No direct PERC reproduction or research-state-of-the-art claim is made.

## Identity-wide error boundary

A separately registered diagnostic (`85da855`) makes the shared misconception follow an unordered pair of ground-truth product identities across every alias and source. The simulator alone sees those identities. Five seeds per domain compare the already frozen candidate and baseline. They tie in all three domains: 47 remaining false camera relationships, 1,286 notebook relationships, and 272 monitor relationships. Both retain all initially correct relationships in these diagnostic runs.

This is an observed boundary, not evidence of general robustness. Rephrasing the same mistaken identity belief cannot supply new information. External specifications, adjudication with genuinely different evidence, or a reviewer with different knowledge may be necessary. The current algorithm also does not revisit incorrect negative decisions or reconnect groups after a split; retention is measured relative to the initial reviewed graph, not all true pairs in the catalog.

## Additional comparison listings: rejected follow-up

After diagnosing v4 camera failures, an additional hypothesis asked both bridge endpoints about the same reference listing elsewhere in the catalog. Exactly one matching answer implies a different identity; a common flip of both answers preserves that contrast. The implementation selected high-scoring available neighbors, preferred distinct sources and contents, and charged both judgments to the same budget. Two- and three-contrast variants and two score thresholds were tested, alongside the stronger v4 internal policy.

The corrected development comparison failed its predeclared improvement gate: the best eligible anchor candidate scored **0.38450** mean remaining-false-pair fraction across the six development cells, versus **0.38034** for the internal baseline (lower is better). It therefore received no fresh evaluation and was not deployed. The initial implementation's fallback mismatch was corrected in v2, and both iterations are retained. This follow-up used a new registered seed set that remains unexecuted; it does not retroactively alter the v4 results.

See `repair-anchor-protocol.json`, `repair-anchor-selection.json`, and the independently reconstructed `audit_anchor_repair.py` traces. This is a failed hypothesis, not an additional performance claim.
