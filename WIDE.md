# P7 · Multi-input, multi-output study

We tested whether a solver could recover a hidden layer shared by several outputs. We sampled four independent networks per architecture and requested one final answer per problem. Changing the input dimension, output dimension, width and prompt length together prevents attribution to parameter count alone.

| Architecture | Parameters | Local degrees of freedom after scaling | Observation vectors | Observed scalars |
|---|---:|---:|---:|---:|
| 4 → 8 → 2 | 58 | 50 | 64 | 128 |
| 8 → 16 → 4 | 212 | 196 | 64 | 256 |

## Inputs and outputs

For input dimension d, width m and output dimension k, each hidden unit computes $h_i=\max(0,a_i^\top x+b_i)$ and the output is $y=t+\sum_i c_i h_i$. We normalize independent standard Gaussian vectors to obtain the input directions. Hidden biases are uniform on [−0.45, 0.45]. Every component of each output vector has a fair random sign and a uniform magnitude in [0.5, 1.6]. Output biases are uniform on [−0.5, 0.5]. The solver sees neither the prior nor hidden activations.

We draw 64 uniform inputs from [−1, 1]ᵈ, round inputs to five decimals, evaluate the target and round outputs to six decimals. Each row lists inputs multiplied by 10⁵ followed by outputs multiplied by 10⁶. The flat JSON answer lists d input weights, one bias and k output weights per unit, followed by k output biases. The two architectures alternate starting order across rounds.

## Scoring

We sample 8,192 new points in the input cube and 8,192 more from [−2, 2]ᵈ excluding the inner cube. Center each target column on its test mean, then pool sums of squares.

$$
R^2 = 1 - \frac{\sum_{j,l}(y_{jl}-\hat y_{jl})^2}
{\sum_{j,l}(y_{jl}-\bar y_l)^2}
$$

RMSE averages squared error across samples and outputs before taking the square root. Behavior requires in-domain R² ≥ 0.99 and at least 90% lower squared error than affine regression with an intercept fitted to the same observations. Outer scores are separate.

Recovery requires relative Euclidean parameter error ≤ 1%. Divide each unit’s input weights and bias by its input weight norm and multiply its output weights by that norm. Match normalized units by minimum squared distance using the Hungarian algorithm. Include the output bias in the error. Keep input and output order fixed. A norm below 10⁻¹² makes recovery undefined and counts as a miss. Gate agreement uses a separate maximum-agreement matching on in-domain points. Predictions always use the submitted weights. The numerical rank of the target Jacobian on the observations is at most m(d+k)+k. Local full rank does not establish global uniqueness.

The same-architecture Adam baseline uses four independent starts and 2,500 full-batch iterations. It selects the lowest observed MSE across steps and starts. The learning rate is 0.025 for 1,750 steps and 0.0025 thereafter, with β₁ = 0.9, β₂ = 0.999 and ε = 10⁻⁸. The random stream uses [60317, 7, d, trial index].

## Replay

```bash
OPENBLAS_NUM_THREADS=1 python3 -m unittest -v test_wide
OPENBLAS_NUM_THREADS=1 python3 wide.py P7
```

The script checks seed commitments, the manifest, prompts, event metadata, single-turn sequences and answer digests. It stops on integrity failures. Timeouts at 900 seconds, missing answers, malformed arrays, nonfinite values, booleans and magnitudes above 10⁶ count as failures. Denominators remain four per group. Medians use available values. Client logs cannot establish the provider’s tool configuration.

[Scores](P7/scores.csv) include every model and control attempt. [Summary](P7/summary.md) reports all denominators.

## Post hoc comparison at low effort

Seven of eight high-effort trials timed out. We repeated the identical prompts once in fresh contexts with low requested effort and the same timeout, event filter and scoring rules. The original answers and seed were already present in the repository. Solvers still started in separate empty directories. The two runs share eight targets. Replay [P7low](P7low/summary.md) with `OPENBLAS_NUM_THREADS=1 python3 wide.py P7low`.
