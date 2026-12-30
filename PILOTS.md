# Pilots before the primary study

December 29–30, 2026 · [Primary report](RESULTS.md) · [Collection log](RUNS.md) · [Offline replay](REPLAY.md)

P1–P4 contain 23 submissions on nine distinct random networks. Each solver received the formula, a table and a request for a flat weight vector. Each context was instructed to avoid tools, files, code and outside help. We manually relayed the prompts and replies. The archive has no independent event logs for these pilots. [P5](P5/README.md) added three new targets with automated client event summaries. All three passed both thresholds.

## A worked example

The first row of [P1 R01](P1/prompts/R01.txt) gives (−0.44635, −0.49390) and output 0.707427. The network has three hidden units, each with a tuple (a, b, h, c), and an output bias d.

$$
f(x,y)=d+\sum_{j=1}^m c_j\max(0,a_jx+b_jy+h_j)
$$

| Unit | a | b | h | c |
|---|---:|---:|---:|---:|
| [Target](P1/weights.json), first unit | 0.9742123 | −0.2256332 | −0.1758770 | −1.4575313 |
| [Submission](P1/answers/R01.json), third unit | 1.4199475 | −0.3288677 | −0.2563480 | −1 |

Multiplying the first three numbers of the target row by 1.4575313 and dividing c by the same factor nearly reproduces the submitted unit. Hidden-unit ordering and positive scales can change without altering a ReLU network’s predictions.

## Pilot results

Behavior required test R² ≥ 0.99 and a 90% reduction in MSE relative to affine regression on 8,192 new points. We evaluated extrapolation on 8,192 more points. Recovery required ≤ 1% relative error after alignment. Effort levels were requested settings. R used random samples and G used a fixed grid.

| Condition | Targets | Behavior | Recovery | Median test RMSE |
|---|---|---:|---:|---:|
| [P1 R](P1/summary.md), high | Six 13-parameter networks | 6/6 | 6/6 | 3.56 × 10⁻⁷ |
| [P1 G](P1/summary.md), high | Same six networks | 6/6 | 6/6 | 1.75 × 10⁻⁷ |
| [P2 G](P2/summary.md), high | Three new 25-parameter networks | 3/3 | 2/3 | 7.08 × 10⁻⁷ |
| [P3 G](P3/summary.md), low | Same prompts as P1 G | 3/6 | 3/6 | 0.171 |

For P1 R, median aligned relative error was 6.43 × 10⁻⁷. The worst test RMSE was 5.80 × 10⁻⁷ and the worst outer R² exceeded 0.999999999999. With permutation alone, parameter errors ranged from 27% to 42%. The 95% Wilson interval for six successes in six independent targets spans roughly 61–100%. All twelve P1 responses matched every held-out gate decision after permutation. See [P1 boundaries](P1/hinges.svg) and [P2 boundaries](P2/hinges.svg).

A transcription error in P2 G03 required a [correction before the answer arrived](RUNS.md). Excluding it leaves two behavioral passes and one recovery in two cases.

## Two networks, one table

P2 G02 reached R² = 0.99999594 with 98.1% weight error. The first and fifth gates differed on just two observations. The fixed-gate matrix had rank 18 of 19. We [constructed a second legal solution](P2/witness.json) by transferring an affine term that vanished at both split points while preserving every observed gate. Where both units were active the changes canceled, and where both were inactive neither contributed.

The two candidates differed by at most 8.88 × 10⁻¹⁶ on the grid. At (−0.2, 0.995), they produced −0.706228 and −0.681925. The actual solver submission also had observation error. Ambiguity alone need not explain its entire deviation.

![Two constructed networks agree at every grid point and diverge in a narrow region between the observations.](P2/ambiguity.svg)

We sent two fresh contexts the same table with one extra row. A used the origin where the candidates agree. B used a point chosen after seeing the candidates to highlight their difference. Both submissions scored R² above 0.999999. This [exploratory comparison](P4/scores.csv) has one answer per condition.

| Extra point | Rank | Test RMSE | Relative weight error |
|---|---:|---:|---:|
| A, (0, 0) | 18/19 | 8.79 × 10⁻⁴ | 7.88% |
| B, (−0.2, 0.995) | 19/19 | 1.19 × 10⁻⁶ | 0.000455% |

## Budget and sign diagnostics

On P1 R, Adam passed behavior in 1/6 with four starts and [6/6 with 64](P1/restarts.csv), with median test RMSE 1.55 × 10⁻⁷ at the higher budget. The piecewise planar solver passed 5/6. Quadratic regression, nearest neighbor, random weights and mismatched answers passed 0/6. Compute was unmatched.

On P3, a [post hoc sign search](P3/signs.csv) using the existing observations brought two of the three failures below 10⁻⁶ test RMSE. Refitting one output bias also brought the remaining case to 1.49 × 10⁻⁶. The original scores exclude these corrections.

[Primary pilot plan](PROTOCOL.md) · [Width](STRESS.md) · [Effort](EFFORT.md) · [Extra observation](P4/README.md)

The pilot design drew on Wenhao Chai’s [Visual Turing Test](https://wenhaochai.com/blogs/visual-turing-test.html), [Penalty Bench](https://wenhaochai.com/blogs/penalty-bench.html) and [AutomationBench rubric analysis](https://wenhaochai.com/blogs/automationbench-rubric.html) for answer locking, disclosure of missing results and multiple metrics on the same response.
