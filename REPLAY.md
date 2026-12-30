# Reproduction guide

Python 3.12.3, NumPy 2.5.2 and one OpenBLAS thread were used for the archived numerical results. The only required package is NumPy. Exact bitwise reproduction of floating-point files may depend on the platform. These commands run offline and do not call a model.

```bash
export OPENBLAS_NUM_THREADS=1
python3 -m unittest -v
for folder in P1 P2 P3
do
  python3 score.py "$folder"
  python3 audit.py "$folder"
  python3 plot.py "$folder"
done
python3 robustness.py P1
python3 robustness.py P2
python3 diagnostics.py
python3 witness_plot.py
python3 extra.py
git diff --exit-code -- P1 P2 P3 P4
```

The Python scripts regenerate scores and figures from archived submissions. Model generation itself is stochastic and requires a separate run. Read `PROTOCOL.md`, `STRESS.md`, `EFFORT.md` and `RUNS.md` for preregistered choices, additions, and protocol limitations. The [local chronology](CHRONOLOGY.md) records the working repository’s sequence without an external timestamp authority.

## Fresh run

```bash
python3 experiment.py fresh 12
# Alternatively, six hidden units and grid only
python3 experiment.py wide 12 --stress
```

1. A run directory must be new. It includes a seed, manifest, and prompts. Keep the seed and repo inaccessible to the solver. Archive the manifest before answers arrive.
2. Send each prompt verbatim in a new context without tools. Save each reply verbatim to `fresh/answers/R01.json` etc. Invalid answers stay invalid. A missing file counts as a failure. Never select by test outcomes.
3. Lock answers, then run `python3 score.py fresh`, `python3 audit.py fresh` and `python3 plot.py fresh`. Use `python3 robustness.py fresh` for the extra optimizer comparison. Use at least two teachers for the cyclic control. Do not mix models in one folder.

For a new experiment with a compatible HTTPS chat completions service, the optional collector takes a user-specified endpoint and a `BENCH_API_KEY` environment variable. This makes paid requests if your provider charges for them. The archived runs did not use this path. Only run it with an authorized provider. The example uses shell variables for the provider URL and model identifier.

```bash
python3 collect.py fresh --url "$CHAT_COMPLETIONS_URL" --model "$MODEL_ID" --effort high
```

The collector sends one user message and no tool definitions, requests `tool_choice=none`, accepts one stopped response and records request, model metadata, usage if returned, and status. It never executes replies. Unsupported API options may cause failures. Existing journals or answer files prevent retries. A timeout is a recorded failure. The collector was tested offline with simulated responses only. Confirm the provider also disables server-side tools. Use fresh seeds for public replications as this repository contains answers.

## Artifacts

| Path inside each run | Contents |
|---|---|
| `manifest.json`, `seed.txt` | SHA-256 commitments to the decimal seed and prompt bytes, plus replay seed |
| `prompts/`, `answers/` | Per-case prompt and numerical submission, with a delivery note in RUNS for P2 G03 |
| `weights.json` | Target and fitted control parameters |
| `scores.csv`, `summary.md` | Per-case scores and descriptive summaries |
| `audit.csv` | Independently parsed observations, scalar cross-checks, local rank, raw weight error and maximum absolute prediction errors |
| `hinges.svg` | Zero-preactivation lines. Coincident lines may have opposite active sides, so also check gate scores |
| `restarts.csv` | P1 and P2 only. Four vs 64 starts, including fitted weights |

## Reading the metrics

With `z=(x,y)`, a unit contributes `c max(0, u·z + h)`. For every positive s the transformation `(u,h,c) → (s u,s h,c/s)` leaves the output unchanged. Canonicalization sets s to the inverse length of u. We compare the canonical vectors by relative Euclidean norm, minimizing over complete permutations of units and including the output bias. If an input normal has effectively zero length, this error is undefined and cannot pass the weight criterion. The separate raw metric permits permutation alone. The gate score maximizes the fraction of matching binary activation decisions across all points and units over permutations independently. Neither diagnostic is used to modify any prediction.

The audit fixes the target's observed activation pattern and absorbs |c| into each input affine form. Each unit then contributes three design columns, its binary gate times x, y and 1. One extra column fits the output bias. Rank and conditioning describe that local linear problem only. The solver receives no gate labels. Full local rank does not imply a globally unique solution.

The paired G and R blocks reuse teachers and tests. P3 reuses G exactly. The numerator in R² is summed squared error and the denominator is the sum of squared deviations of target outputs from their own test mean. MSE reduction uses the held-out error of affine regression fitted to the rounded observations. The same-architecture Adam control uses full batches, 2500 evaluated iterates, learning rate 0.025 for 1750 steps then 0.0025, β₁=0.9, β₂=0.999 and ε=10⁻⁸. Select the lowest training MSE over starts and steps. The first four starts are nested in the 64-start control. No comparison matches compute or cost.
