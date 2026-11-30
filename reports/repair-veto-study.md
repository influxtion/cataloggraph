# Conservative confirmation: fresh evaluation

Candidate: **identifier-impact/strict3**. Strongest development-selected baseline: **identifier-impact/diverse**. Promotion rule passed: **False**.

The development comparison selected among 12 new candidates and 50 previous configurations. Selection was frozen at `75848dc` before fresh evaluation. The baseline also wins without the stricter retention eligibility rule. Each of 180 fresh trials shares its initial state across methods and allows at most 96 additional judgments, after 512 initial judgments and at most 512 neural calls.

| Domain / error model | Previous best false pairs | Conservative false pairs | Previous worst-run true retention | Conservative worst-run true retention |
|---|---:|---:|---:|---:|
| camera/independent | 550 | 639 | 99.936% | 99.936% |
| camera/pair-shared | 287 | 287 | 100.000% | 100.000% |
| camera/source-shared | 1,905 | 1,905 | 100.000% | 100.000% |
| notebook/independent | 1,585 | 2,220 | 100.000% | 100.000% |
| notebook/pair-shared | 4,363 | 4,278 | 100.000% | 100.000% |
| notebook/source-shared | 948 | 1,056 | 99.464% | 99.464% |
| monitor/independent | 8 | 80 | 99.612% | 99.612% |
| monitor/pair-shared | 840 | 840 | 100.000% | 100.000% |
| monitor/source-shared | 111 | 111 | 100.000% | 100.000% |

## Paired uncertainty

| Error model | Fewer false pairs | 95% interval | One-sided p | Holm p |
|---|---:|---|---:|---:|
| independent | -796 | -2353.0 to 93.0 | 0.8757 | control |
| pair-shared | 85 | 0.0 to 255.0 | 0.5047 | 1 |
| source-shared | -108 | -324.0 to 0.0 | 1.0000 | 1 |

10,000 paired bootstrap replicates stratified by catalog; sign-flip tests; Holm correction for the two prespecified correlated conditions. Seeds replicate simulated errors on fixed catalogs, not new merchants or real human reviewers. The JSON retains comparison with the earlier direct-confirmation baseline as a reference.

## What changed and what did not

The new rule stops when any alternative pair matches, and only supports a split after three negative answers. Insufficient alternative paths use explicit direct confirmation in the simulation; the live UI explains that more evidence is needed instead of asking one person to repeat the same question. The live workflow provides guidance and still requires explicit manual repair, with undo. Audit ranking defaults are unchanged.

The known v4 notebook independent-error failure at seed 1009 had answers [different, same, different, different] on a correct bridge, losing 312 initially correct relationships. The new state machine vetoes that answer pattern at its second answer. This is a regression case used to design the follow-up, not an independent accuracy result or proof that every damaging cut is prevented.

A two-alternative shortcut was rejected in development after worst-run retention fell to 89.16%. The selected three-question rule retained 100% in development, but development success does not establish generalization. Fresh evaluation outcomes above determine the comparison. Identity-wide misconceptions and missing candidate links remain unsolved.

## Reproduce

Restore the evidence-v4 archive in a checkout of its recorded source commit. Run `python scripts/audit_veto_repair.py --raw --phase development`, `python scripts/audit_veto_repair.py --raw`, and `python scripts/report_veto_repair.py evaluation`. Raw auditing uses only the standard library; reporting uses NumPy. The archive includes all previous baseline development traces required by the audit.

Evaluation was executed in disjoint seed shards (4 camera, 2 notebook, 2 monitor), reusing already completed identical cached trials after a scheduling restart. `scripts/merge_veto_shards.py` verifies exact coverage with no duplicate seeds before merging. Sharding changed execution order only; selection and policy were unchanged.

## Secondary replication of the previous comparison

The previously frozen diverse and direct-confirmation methods were both included before this run. The following secondary comparison reports their fresh-seed outcomes separately from the primary veto hypothesis. It does not add new domains or measured human reviewers.

| Error model | Direct false pairs | Previous diverse false pairs | Fewer (%) | Paired 95% interval |
|---|---:|---:|---:|---|
| independent | 3,219 | 2,143 | 33.4% | -945.0 to 4331.0 |
| pair-shared | 10,324 | 5,490 | 46.8% | 1530.0 to 8325.0 |
| source-shared | 2,902 | 2,964 | -2.1% | -666.0 to 480.0 |

The JSON includes a separate Holm adjustment across all three secondary replication conditions; this is separate from the two primary veto comparisons. The pair-shared replication has adjusted p = 0.0093. Neither independent nor source-shared errors establish superiority.
