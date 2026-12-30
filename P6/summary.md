# P6 · Results by condition

All scheduled trials count toward the denominator. Valid responses passed event and format checks. Behavior requires in-distribution R² ≥ 0.99 and at least 90% lower MSE than affine regression. Recovery requires aligned relative parameter error ≤ 1%. Wilson intervals use the number of teachers per condition. Medians use observed values only.

|Condition|Valid|Behavior|Recovery|95% CI for recovery|Recovery among valid|Median relative error|Median test RMSE|Median reasoning tokens|
|---|---:|---:|---:|---|---:|---:|---:|---:|
|Primary · random inputs|100/100|98/100|94/100|87.5%–97.2%|94/100|3.787e-07|1.332e-07|9702|
|8 × 8 grid|8/8|8/8|8/8|67.6%–100.0%|8/8|2.738e-07|9.065e-08|5634|
|Low effort|8/8|3/8|2/8|7.1%–59.1%|2/8|0.1243|0.2231|899|
|GPT-6.2 Astra|8/8|8/8|8/8|67.6%–100.0%|8/8|7.384e-07|3.184e-07|2110|
|GPT-6.1 Sol|8/8|8/8|8/8|67.6%–100.0%|8/8|3.173e-07|1.245e-07|1.857e+04|
|ReLU · 25 parameters|7/8|7/8|6/8|40.9%–92.9%|6/7|9.59e-07|1.97e-07|1.065e+04|
|ReLU · 49 parameters|8/8|8/8|0/8|0.0%–32.4%|0/8|0.7589|0.01835|2.885e+04|
|Leaky ReLU|8/8|7/8|7/8|52.9%–97.8%|7/8|3.104e-07|9.398e-08|7280|
|Tanh|2/8|2/8|0/8|0.0%–32.4%|0/2|0.04962|0.0001922|3.352e+04|
|Sigmoid|3/8|3/8|0/8|0.0%–32.4%|0/3|0.0684|7.02e-06|2.946e+04|
|SiLU|3/8|2/8|2/8|7.1%–59.1%|2/3|0.001066|2.187e-05|2.888e+04|
|GELU|4/8|4/8|3/8|13.7%–69.4%|3/4|0.001911|5.183e-05|2.582e+04|
|One bias changed|8/8|8/8|8/8|67.6%–100.0%|8/8|2.605e-07|9.756e-08|5436|
|Three decimal places|8/8|8/8|8/8|67.6%–100.0%|8/8|0.0003045|0.0001118|5104|
|Noise σ = 0.001|8/8|8/8|8/8|67.6%–100.0%|8/8|0.000882|0.0003166|6344|
|16 observations|7/8|5/8|2/8|7.1%–59.1%|2/7|0.04999|0.007148|4305|
|A · ambiguity preserved|9/12|9/12|0/12|0.0%–24.2%|0/9|0.08977|0.001208|6456|
|B · rank increased|8/12|8/12|7/12|32.0%–80.7%|7/8|3.95e-06|1.881e-07|5810|

## Controls on the primary sample

All methods receive the same observations and use the same test sets. The threshold columns count aligned relative errors at or below each cutoff. Methods without comparable parameters have behavior scores only.

|Method|Behavior|≤ 10⁻⁵|≤ 0.001|≤ 0.01|≤ 0.1|Median test RMSE|
|---|---:|---:|---:|---:|---:|---:|
|Model|98/100|93|94|94|98|1.332e-07|
|Affine regression|0/100|—|—|—|—|0.2401|
|Quadratic regression|1/100|—|—|—|—|0.0883|
|Nearest neighbor|0/100|—|—|—|—|0.1129|
|Random network|0/100|0|0|0|0|1.016|
|Mismatched answer|0/100|0|0|0|0|1.07|
|Piecewise planar fit|77/100|68|68|68|68|5.06e-07|
|Adam × 4|43/100|10|12|13|15|0.0479|
|Adam × 64|92/100|52|63|65|76|2.231e-07|
|LM × 8|86/100|53|53|53|54|2.373e-07|

## Local rank on the primary sample

|Rank / degrees of freedom|Trials|Valid|Behavior|Recovery|
|---|---:|---:|---:|---:|
|9 / 10|3|3|3/3|0/3|
|10 / 10|97|97|95/97|94/97|

## Paired comparisons

Each pair falls into one of four mutually exclusive recovery outcomes. The A/B comparison uses a two-sided exact McNemar test. Where applicable, we also report results restricted to pairs with two valid responses. The other small comparisons are exploratory.

|Left → right|Pairs|Left only|Right only|Both|Neither|p|
|---|---:|---:|---:|---:|---:|---:|
|A · ambiguity preserved → B · rank increased|12|0|7|0|5|0.01562|
|A · ambiguity preserved → B · rank increased (complete pairs)|8|0|7|0|1|0.01562|
|8 × 8 grid → Low effort|8|6|0|2|0|—|
|8 × 8 grid → GPT-6.2 Astra|8|0|0|8|0|—|
|8 × 8 grid → GPT-6.1 Sol|8|0|0|8|0|—|
|8 × 8 grid → ReLU · 25 parameters|8|2|0|6|0|—|
|8 × 8 grid → ReLU · 25 parameters (complete pairs)|7|1|0|6|0|—|
|8 × 8 grid → ReLU · 49 parameters|8|8|0|0|0|—|
|8 × 8 grid → Leaky ReLU|8|1|0|7|0|—|
|8 × 8 grid → Tanh|8|8|0|0|0|—|
|8 × 8 grid → Tanh (complete pairs)|2|2|0|0|0|—|
|8 × 8 grid → Sigmoid|8|8|0|0|0|—|
|8 × 8 grid → Sigmoid (complete pairs)|3|3|0|0|0|—|
|8 × 8 grid → SiLU|8|6|0|2|0|—|
|8 × 8 grid → SiLU (complete pairs)|3|1|0|2|0|—|
|8 × 8 grid → GELU|8|5|0|3|0|—|
|8 × 8 grid → GELU (complete pairs)|4|1|0|3|0|—|
|8 × 8 grid → One bias changed|8|0|0|8|0|—|
|8 × 8 grid → Three decimal places|8|0|0|8|0|—|
|8 × 8 grid → Noise σ = 0.001|8|0|0|8|0|—|
|8 × 8 grid → 16 observations|8|6|0|2|0|—|
|8 × 8 grid → 16 observations (complete pairs)|7|5|0|2|0|—|

## Locating a perturbation

Of 8 pairs of independent answers, 8 identified the correct coordinate and sign. In 8 pairs the relative error of the change vector was also ≤ 10%. [Per-pair estimates](perturb.csv).

## Collection and missing data

|Condition|Status and count|
|---|---|
|Primary · random inputs|ok 100|
|8 × 8 grid|ok 8|
|Low effort|ok 8|
|GPT-6.2 Astra|ok 8|
|GPT-6.1 Sol|ok 8|
|ReLU · 25 parameters|ok 7, rate 1|
|ReLU · 49 parameters|ok 8|
|Leaky ReLU|ok 8|
|Tanh|ok 2, timeout 6|
|Sigmoid|ok 3, timeout 5|
|SiLU|ok 3, timeout 5|
|GELU|ok 4, timeout 4|
|One bias changed|ok 8|
|Three decimal places|ok 8|
|Noise σ = 0.001|ok 8|
|16 observations|ok 7, rate 1|
|A · ambiguity preserved|ok 9, rate 3|
|B · rank increased|ok 8, rate 4|

We received 215 valid answers across 244 scheduled trials. The 224 usage records include 2,315,304 input and 2,286,739 output tokens, including 2,267,038 reasoning tokens. Token counts alone do not measure subscription usage.

[Offline explorer](explorer.html) · [Scores](scores.csv) · [Group statistics](groups.csv) · [Audit](audit.json) · [Replay](REPLAY.md)
