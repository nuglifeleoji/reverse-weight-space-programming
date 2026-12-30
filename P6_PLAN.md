# RWSP · subscription replication plan · 2026-12-30 UTC

## Confirmatory endpoint

Freeze 100 new independent teachers, start in index order, no teacher exclusions. Same distribution and 64 random observations as P1 R. Each independent ChatGPT-authenticated Codex CLI context receives only the P1 math prompt as user input. Model request gpt-6.3-astra, high effort. No API billing fallback. Primary outcome = fraction of teachers with aligned relative error ≤ 1% in one submission. Secondary = R² ≥ .99 AND ≥ 90% MSE reduction vs affine on 8192 hidden uniform points. Additionally report outer-square generalization, training error, activation decisions, local rank, token use, latency, failures, Wilson intervals and sensitivity to error thresholds. No claims of global uniqueness. Independent unit is the teacher, not points or variants. P1–P5 never pooled.

CLI uses empty ephemeral read-only sessions with shell, web search, subagents and memory reading disabled. Reject unexpected events, actions, extra answers, invalid vectors, nonzero exits, and timeouts (900s). No solver retries. No early stopping on quality. If provider limits or infrastructure errors intervene, stop scheduling affected requests, report attempted vs planned and keep failures. CLI warnings alone do not reject. Audit logs retain event types and usage, suppress credentials, unrelated diagnostics and reasoning text. No guarantee that the server offers no other tools. Teacher seeds withheld from the working tree until answer lock.

## Secondary questions

Separately freeze smaller matched panels before their launches. Probe activation, width, reasoning effort, model, observation noise and precision, perturbation and a paired rank intervention. Report all attempts with no best-of selection. Compare affine, quadratic, nearest, shifted submission, random, same-width Adam and task-specific geometry where applicable. These are exploratory analyses with unmatched budgets. No automatic publication.

## P6/rank

12 paired teachers from RANK_PROTOCOL.md. For each, one new high-effort context for each of A and B. Counterbalance order by index. Compare 1% recovery indicators by exact two-sided McNemar test, report paired errors and counts for both. Six decimal labels. No tuning. A allows a second, observationally identical teacher. B separates these two, without guaranteeing global uniqueness.

## P6/panel

Eight new P1-style 13-parameter teacher draws. Each runs in 15 fresh contexts, ordered by an independent within-index shuffle. Pairs share the same hidden test coordinates. No pooling with the confirmatory endpoint.

* Reference grid is P1 G with high effort. Identical prompt at low effort and requested gpt-6.2-astra and gpt-6.1-sol (high). Only Codex subscription. Version requests are not authenticated server snapshots.
* Same hidden weights, replace ReLU in both teacher and instructions by leaky ReLU (0.1), tanh, logistic, SiLU or exact GELU. Positive input scaling for homogeneous functions, joint sign reversal for tanh and centered sigmoid (bias d+Σc/2), permutation alone for SiLU/GELU. No binary gate metric for smooth units. Compare errors within each parameter convention.
* ReLU width 6 and 12 (25 and 49 parameters) at fixed 64 observations. Same-index random streams, distinct networks, no claim of independent scaling law.
* On the original 3 units, take every other row and column (16 observations, coverage also changes), round output to 3 decimals before identical integer scaling, or add disclosed Gaussian noise SD .001 before rounding to 6 decimals. One change at a time.
* Randomly choose one hidden unit and add ±.03 to its hidden bias. Infer independently. Match each answer to the original teacher by canonical distance, then compare the largest absolute parameter change, sign and relative vector error. A strict hit requires the correct coordinate and sign, plus delta error ≤10%. Eligibility is all 8 pairs, with invalid answers counting as misses. Detection uses ground truth only for permutation alignment.
* Compare 4-start full-batch Adam and 8-start damped nonlinear least squares selected by observation MSE. Also 64 starts for Adam on main. Same-width controls have access to the prior for initialization. Time/compute not matched. All secondary tests are descriptive.

## Scheduling note (before unblinding)

The initial collectors requested concurrency caps of 24, 10 and 20 for main, rank and panel respectively. CLI error events classified as rate-related occurred on some tasks, even when a final message followed. Keep these tasks failed per protocol. After cooldown the queue will dispatch only never-started tasks with a shared cap and backoff. Log metadata, including any token usage on failures, is retained. The P7 multi-output stress tests share this queue.
