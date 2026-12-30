# Can 64 examples reveal a network’s weights?

*Reverse Weight-Space Programming · Research report · December 30, 2026*

[Study plan](P6_PLAN.md) · [Results by condition](P6/summary.md) · [Offline explorer](P6/explorer.html) · [Reproduction guide](P6/REPLAY.md)

Draw three lines across a square. Each time you cross a line, the slope of a surface changes. Give a solver the formula for the surface and its height at 64 points. Can it recover where the lines are, which side activates each unit, and how much each changes the slope?

We generated **100 independent random networks**. On a single submission per problem, the requested GPT-6.3 Astra model recovered **94 sets of weights within 1%** after alignment. In 93 cases, relative error was at most 0.001%. Four more submissions predicted well while missing the weight threshold. Two failed both tests.

A table can be consistent with multiple networks. In a separate experiment, we changed just the last observation in two equally long prompts. The weight recovery rate changed sharply even though most submissions in both conditions predicted well.

## What the solver saw

In [the first prompt](P6/main/prompts/R001.txt), the first row encodes input (0.82383, −0.11168) and output 0.332251. The solver had to return three groups of four parameters plus a scalar bias.

$$
f(x,y)=d+\sum_{j=1}^3 c_j \max(0,a_jx+b_jy+h_j)
$$

We sampled input normals on the unit circle, with boundaries crossing the input square and signed output coefficients. We never trained these networks. We rounded inputs to five decimal places before computing the outputs, then rounded outputs to six. The solver saw no seed, weight distribution, worked example or score feedback.

We requested high reasoning effort via ChatGPT-authenticated Codex CLI 0.180.0-alpha.5.1. A primary submission took a median of 248 seconds and about 9,703 reasoning tokens. One submission can involve extensive reasoning. We have no measurement of what a single forward pass would achieve.

Each prompt entered a fresh, ephemeral, read-only session via standard input. We disabled the shell tool, web search, memory reads and subagents. We observed no tool calls in the 100 accepted primary event streams. [The client controls and evidence](TOOLS.md) leave the provider’s exact model snapshot and internal computation unverified. All model names and effort levels are requested settings.

## Two tests for the same answer

We used [the 13 submitted numbers](P6/main/answers/R001.json) directly for predictions.

* **Behavior.** On 8,192 new uniform points, require R² ≥ 0.99 and at least 90% lower mean squared error than affine regression fitted to the same observations. Score extrapolation on 8,192 additional points outside the training square separately.
* **Weight recovery.** Require relative Euclidean parameter error ≤ 1% after matching hidden units and normalizing positive scales. Multiplying a unit’s input weights and bias by a positive constant and dividing its output coefficient by that constant leaves its function unchanged. Alignment is a scoring operation. The original floating-point representation is unidentifiable under these symmetries.

The unit of analysis is a target network. For 94/100, the 95% Wilson interval is **87.5–97.2%**. Median aligned relative error was 3.79 × 10⁻⁷. In 93 cases all three matched gates agreed on all 8,192 test inputs. In 98 cases outer-domain R² reached 0.99. We excluded the [P1–P5 pilots](PILOTS.md) from these counts.

## Six missed recoveries

[Trial R017](P6/main/answers/R017.json) scored R² = 0.590. [R026](P6/main/answers/R026.json) scored −0.765. Each answer had reversed all four signs of one unit, changing which side of a ReLU boundary activated.

Searching over signs on the original 64 observations while holding the magnitudes fixed brought test RMSE down to 1.55 × 10⁻⁷ and 7.60 × 10⁻⁸, respectively. We recorded this extra computation in a [post hoc analysis](P6/main/sensitivity.csv) and kept the original scores. The explorer lets you try the sign change for R017.

R038, R070 and R094 were the only naturally occurring cases with local rank 9 out of 10. All three passed behavior and missed recovery. Three examples cannot establish a population trend. The remaining miss, R055, had full local rank, test R² of 0.9966 and 6.46% weight error.

## How much does optimization budget matter?

| Method on the same 100 targets | Behavior | Recovery |
|---|---:|---:|
| Codex, one high-effort answer | 98 | 94 |
| Piecewise planar fit using triples of observations | 77 | 68 |
| Adam, 4 starts | 43 | 13 |
| Adam, 64 starts | 92 | 65 |
| Levenberg–Marquardt, 8 starts | 86 | 53 |
| Levenberg–Marquardt, 64 starts, post hoc | 100 | 91 |

The same-architecture optimizers drew starting points from the known prior and selected fits by observation error. The model and the 64-start least-squares solver recovered 89 targets in common. Five were unique to the model and two to the solver. A post hoc two-sided exact paired test gave p = 0.453. Budgets were unmatched. These data do not establish superiority or equivalence. See the [planned comparisons](P6/summary.md) and [additional fits](P6/main/sensitivity.csv).

## The 65th observation

We [constructed pairs](RANK_PROTOCOL.md) in which two hidden units differed in activation on only two of 64 grid points. An affine function that vanishes at those two points can be added to one unit’s effective coefficients and subtracted from the other’s. Where both units fire, the changes cancel. Where neither fires, the contribution stays zero. At each point where just one fires, the transfer vanishes. We checked that the gates stayed fixed and that two well-separated legal networks gave identical displayed tables.

For each pair we chose nearby queries A and B. A preserved the ambiguity. B separated the candidates and raised the fixed-gate design rank from 9 to 10. Only after selecting the queries did we use an independent fair bit to choose the target. Even someone who knew both candidates could not infer that bit from A. B distinguishes this pair while leaving global uniqueness unproven.

In the first 12 pairs, seven responses triggered rate-related errors and counted as failures. Recovery was 0/12 at A and 7/12 at B. Among the eight complete pairs it was 0/8 and 7/8. Both analyses had seven B-only successes and no A-only successes, giving two-sided exact McNemar p = 0.015625. After seeing this result we [specified a validation study](P8_PLAN.md) on 12 fresh pairs.

### Independent validation

All [24 validation responses](P8/summary.md) were valid. Each condition supplied 65 observations. Only the last row changed within each pair.

| Last point | Behavior | Recovery | Median relative weight error |
|---|---:|---:|---:|
| A, preserves ambiguity | 12/12 | 0/12 | 7.67% |
| B, separates candidates | 11/12 | 10/12 | 0.000448% |

Ten pairs recovered the weights only at B. Two failed in both conditions. The planned two-sided exact McNemar test gave **p = 0.001953125**. In [pairs 8 and 10](P8/pairs.csv) the weight error increased at B despite full local rank. The 8-start least-squares control recovered two B cases and the 4-start Adam control recovered none.

![Aligned relative weight error for every validation pair, with diamonds marking condition B.](P8/pairs.svg)

We selected networks with nearby boundaries and used both candidates to choose the queries. The active region also changes. This study tests the ability to use supplied information. It cannot estimate how often these cases arise naturally, isolate the solver’s internal algorithm or show that the solver can find an informative point.

## What happens at 49 parameters?

We fixed two inputs, one output and 64 grid observations, then varied width. The 13-parameter grid reference uses a separate sample from the primary study.

| Architecture | Valid | Behavior | Recovery | Median relative weight error |
|---|---:|---:|---:|---:|
| 2 → 3 → 1, 13 parameters | 8/8 | 8/8 | 8/8 | 2.74 × 10⁻⁷ |
| 2 → 6 → 1, 25 parameters | 7/8 | 7/8 | 6/8 | 9.59 × 10⁻⁷ |
| 2 → 12 → 1, 49 parameters | 8/8 | 8/8 | 0/8 | 75.9% |

The lowest test R² among the eight widest submissions was about 0.9984. Four targets had rank 37/37. Four were deficient. [Trial w12-04](P6/panel/prompts/w12-04.txt) achieved R² = 0.99999969 with 61.2% weight error. The samples are small, and widening the network reduces the observations per unknown. We cannot infer a universal cutoff at 49 parameters.

In [multi-output trials](P7/summary.md) with 58 and 212 parameters, seven of eight high-effort sessions timed out at 900 seconds. The one returned answer, for 212 parameters, scored R² = 0.841. A [post hoc low-effort run](P7low/summary.md) on the same prompts returned eight answers. None passed. Median test R² was 0.890 and 0.673, respectively. Timeout and incorrect submission have different interpretations.

## Can two answers reveal which bias changed?

For each of eight grid targets, we changed one randomly chosen hidden bias by ±0.03 and regenerated the table. Two independent contexts each saw one table, with no hint that a second table existed.

We matched both answers to the original target’s unit order and subtracted. **All eight pairs identified the coordinate and sign**, with relative change-vector error below 0.006%. In [pair 3](P6/perturb.csv) the true change was +0.03 and the submissions implied +0.02999961. This analysis uses ground truth for alignment. The result covers one fixed-magnitude bias change. Arbitrary parameters, bit flips and reproducing mistakes on trained classifiers remain open.

On the same eight targets, recovery was 8/8 after rounding outputs to three decimals and 8/8 with Gaussian noise of standard deviation 0.001. Using 16 observations reduced recovery to 2/8, including one event rejection. Coverage changed too. On the full reference grid, requested GPT-6.2 Astra and GPT-6.1 Sol each reached 8/8 at high effort. GPT-6.3 Astra went from 8/8 at high effort to 2/8 at low effort. These comparisons are too small for model rankings.

## Does the pattern extend beyond ReLU?

| Activation | Valid | Behavior | Recovery |
|---|---:|---:|---:|
| ReLU | 8/8 | 8/8 | 8/8 |
| Leaky ReLU | 8/8 | 7/8 | 7/8 |
| Tanh | 2/8 | 2/8 | 0/8 |
| Sigmoid | 3/8 | 3/8 | 0/8 |
| SiLU | 3/8 | 2/8 | 2/8 |
| GELU | 4/8 | 4/8 | 3/8 |

With the same three-unit weights and four smooth activations, 20 of 32 trials timed out. Five met the weight threshold. Symmetries, conditioning and computational difficulty vary across activations. The completed subset cannot identify unlimited-time performance. See the [plan](P6_PLAN.md) and [alignment code](rw_metrics.py).

## Interpretation and limits

[Weight-space programming](https://rikiyat.github.io/blog/weight-space-programming/) includes writing weights from task specifications. Related work examines [direct parameter generation from structured examples](https://arxiv.org/abs/2611.19292), [program compilation into weights](https://arxiv.org/abs/2611.21449) and [alternative explanations for weight reading and editing](https://arxiv.org/abs/2612.07194). [Local identifiability of ReLU networks](https://arxiv.org/abs/2206.07424) helps frame the information available in a finite table.

Here the hidden parameters are known to the evaluator. We can distinguish predicting well from recovering those parameters under specified symmetries. The strongest evidence comes from small, untrained networks with precise numerical outputs. We did not observe the internal algorithm or establish that a solver could generally replace training.

## Accounting

P6, P7, P7low and P8 used one ChatGPT subscription. Of 284 scheduled attempts, 248 were valid, 27 exceeded 900 seconds and nine were rejected for rate-related CLI events. No primary or independent validation cases were missing. We never replaced a rejected answer or timeout with a new submission. The provider may reconnect internally. P7low is a separately labeled post hoc run on existing prompts.

[All P6 scores](P6/scores.csv) · [Controls](P6/summary.md) · [Paired records](P8/pairs.csv) · [Numerical audit](P6/audit.json) · [Replay instructions](P6/REPLAY.md) · [Review guide](REVIEW.md)
