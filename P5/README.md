# P5 · Subscription pilot · December 30, 2026

We repeated P1 R on three fresh networks. Each problem used a separate empty directory and an ephemeral read-only Codex CLI session authenticated with ChatGPT. We requested gpt-6.3-astra with high reasoning effort. See [the CLI version and settings](cli.json). The exact server snapshot is unknown. The collector kept the seed in memory during collection. All three first submissions passed the behavior and aligned weight thresholds. See [scores](summary.md) and [event summaries](logs/).

We disabled shell_tool, web search, subagents and memory reads. The filter allowed a single final answer within one turn, plus warnings. We retained event types, severity, usage and digests. No accepted stream showed a tool call. System context remained present and the server configuration is unverified. The P1 geometry baseline was fixed before P5 began.

## Offline replay

```bash
OPENBLAS_NUM_THREADS=1 python3 score.py P5
python3 audit.py P5
python3 plot.py P5
```

Running `python3 codex_run.py fresh_trial` separately will use Codex subscription capacity for three new problems.
