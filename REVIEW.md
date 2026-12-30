# Independent review guide

**Research question.** Can a general-purpose solver reconstruct the parameters of a hidden, randomly sampled network from rounded input–output examples, up to known symmetries?

The archive is self-contained. Reviewers can verify the main results without a model account. For a first pass, read [the report](RESULTS.md), [primary plan](P6_PLAN.md), [paired design](RANK_PROTOCOL.md), [validation plan](P8_PLAN.md) and [tool evidence](TOOLS.md). Start with the small tables below. The interactive page embeds a large copy of the data and can be skipped during a text review.

| Claim to check | Evidence | Challenging case |
|---|---|---|
| 94/100 weight recoveries and 98/100 behavioral passes | [Grouped results](P6/groups.csv), [scoring](rw_metrics.py), [audit](rw_audit.py) | [R055](P6/main/prompts/R055.txt) has full local rank and passes behavior but misses recovery. |
| Recovery changes when one row changes | [Pairs](P8/pairs.csv), [generator](rank_probe.py), [answers](P8/answers/), [scores](P8/scores.csv) | Pairs 8 and 10 miss the threshold in both arms. |
| Numerical methods can approach the main result | [Additional controls](P6/main/sensitivity.csv), [implementation](rw_lm.py) | The 64-start least-squares comparison was added post hoc. |
| Good predictions can coexist with poor parameter recovery | [Width panel](P6/summary.md), [w12-04](P6/panel/prompts/w12-04.txt) | Only eight networks per width, with a fixed observation budget. |
| Missing trials are visible | [P6 status table](P6/summary.md), [P7](P7/summary.md), [P7low](P7low/summary.md), [P8](P8/summary.md) | High-effort multi-output coverage was one of eight. |

## Suggested review request

> Independently audit this study as a skeptical research reviewer. Recompute the primary and paired results from the data where possible. Check the symmetry alignment, the assignment of the hidden target, possible leakage, denominators, missing trials, control budgets and evidence about tool access. Separate errors that could change the main result from limitations on interpretation. Cite repository paths, trial IDs and exact counts for each finding. Identify the strongest supportable claim, the strongest competing explanation and one experiment that could distinguish them. State what you could not verify.

## Reproduction

See [offline commands](P6/REPLAY.md). The [chronology](CHRONOLOGY.md) records local ordering and has no independent timestamp authority. Review the submitted weights before any post hoc correction. The primary metrics count teachers, and the paired validation counts pairs. Reused prompts do not add independent teachers.
