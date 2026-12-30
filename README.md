# Reverse Weight-Space Programming

**Can a language model recover a neural network’s weights from 64 examples of its behavior?**

We sampled 100 independent, untrained ReLU networks with 13 parameters each. Each solver received the formula and 64 input–output pairs, then submitted one array of numbers. We requested GPT-6.3 Astra at high reasoning effort through the Codex CLI.

**94 of 100 submissions recovered the weights within 1%** after accounting for hidden-unit permutation and positive rescaling (95% Wilson interval 87.5–97.2%). **98 of 100** passed the separate prediction test. A post hoc numerical solver with 64 starting points recovered 91 of 100. Compute budgets differed.

[Read the report](RESULTS.md) · [Review the evidence](REVIEW.md) · [Replay offline](P6/REPLAY.md) · [Inspect tool controls](TOOLS.md)

## What changes when one observation changes?

For each of 12 new targets, we constructed two different networks that agree on all 64 displayed outputs. We added one more observation. Point A kept both networks plausible. Point B separated them. Both prompts contained 65 observations, and each went to a fresh session.

| Experiment | Passed the prediction test | Recovered the weights |
|---|---:|---:|
| [Primary sample, 13 parameters](P6/summary.md) | 98/100 | 94/100 |
| [Independent validation, point A](P8/summary.md) | 12/12 | 0/12 |
| [Independent validation, point B](P8/summary.md) | 11/12 | 10/12 |
| [Exploratory grid, 49 parameters](P6/summary.md) | 8/8 | 0/8 |

![Relative weight error on 12 independent pairs. Ten cross the recovery threshold with point B. Pairs 8 and 10 miss the threshold in both conditions.](P8/pairs.svg)

The paired comparison gave a two-sided exact McNemar p-value of 0.001953125. The experimenter used both candidate networks to choose the points. This design tests how the solver uses supplied evidence. It leaves open how often ambiguity arises naturally and whether the solver could find the query itself.

## Check a result in five minutes

1. Read [one prompt](P6/main/prompts/R001.txt), its [submitted weights](P6/main/answers/R001.json) and [event summary](P6/main/logs/R001.json). The [primary plan](P6_PLAN.md) defines both thresholds.
2. Download [the self-contained explorer](P6/explorer.html) using GitHub’s **Download raw file** button and open it locally. Try R017, then compare the A and B submissions for pair 8. The explorer covers P6 and P8. The multi-output tests have [separate tables](WIDE.md).
3. From a clone, run the checks below. Python 3.12 and NumPy 2.5.2 were used for the archive. Node.js enables the optional interactive tests. No account or model calls are needed for replay.

```bash
python3 -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
python3 -m unittest -v
python3 rw_audit.py P6
```

## What the archive establishes

Across P6, P7, P7low and P8, 248 of 284 scheduled trials yielded valid answers. We retained 27 timeouts and nine rate-related rejections as failures. All primary and independent validation answers were valid. Each accepted response passed a single-turn event filter. **We observed no tool calls in accepted client event streams.** The archive contains event summaries and answer digests. It cannot certify hidden server behavior or every tool declaration sent during collection.

The study concerns small synthetic networks with known architectures and precise numerical outputs. It does not establish exact recovery of original floating-point values, a mechanism inside the solver, or recovery of large trained models.

| Files | Contents |
|---|---|
| [P6](P6/summary.md) · [scores](P6/scores.csv) · [audit](P6/audit.json) | Primary sample, initial paired study and exploratory comparisons |
| [P8](P8/summary.md) · [plan](P8_PLAN.md) · [pairs](P8/pairs.csv) | Independent validation after the initial paired result |
| [P7](P7/summary.md) · [P7low](P7low/summary.md) | Multi-output trials and a post hoc comparison at low effort |
| [P1–P5](PILOTS.md) · [collection exceptions](RUNS.md) | Earlier pilots, excluded from the primary estimate |
| [Reproduction guide](P6/REPLAY.md) · [local chronology](CHRONOLOGY.md) | Data layout, offline verification and study sequence |

The project builds on [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/). This repository is an independent research release.
