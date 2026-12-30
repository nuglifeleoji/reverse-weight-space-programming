# Collection log · 2026-12-29 UTC

All answers came from individual Codex child contexts in the same session, with no inherited conversation (`fork_turns=none`), no explicit model override and one submission per case. The session identifies the model family as GPT-6. No immutable endpoint snapshot, per-attempt compute, token counts, costs or independent tool traces were provided. The per-task message supplied only the math prompt. System and runtime instructions still apply. Code for generation, logging and evaluation ran outside the solver contexts.

| Run | Agent names | Requested reasoning effort | Evidence |
|---|---|---|---|
| P1 | r01–r06 and g01–g06 | high | [Plan](PROTOCOL.md), [results](P1/summary.md) |
| P2 | stress01–stress03 | high | [Plan](STRESS.md), [results](P2/summary.md) |
| P3 | low01–low06 | low | [Plan](EFFORT.md), [results](P3/summary.md) |
| P4 | extra_a and extra_b | high | [Plan](P4/README.md), [results](P4/scores.csv) |

## What blindness means here

Each prompt explicitly prohibited tools, code, files, delegation and external help. The runtime exposes tools to child contexts. We cannot attest at the infrastructure level that zero calls occurred, or establish which internal computations were used. The recorded outputs contain numerical arrays. Prompts and replies were manually relayed. Treat the files as transcriptions. Git digests cover archived prompts and do not authenticate messages sent by the platform.

P1's seed was on the shared filesystem during collection, though it was not supplied to the solvers. P2's seed was held in temporary orchestration state outside the project through the answer lock. In P3 and P4 prior results already existed on disk. A publication-grade replication should disable tools and file access at the endpoint, capture exact messages and usage automatically, pin the model version, and draw new teachers.

## Delivery exception

For P2 G03 the first message contained one extra duplicate in row five. The sent row was

```
-579906 -397361 -365694 -365694 -365694 -649125 -991080 -1333047 -1583172
```

Before receiving any answer, the following correction was sent to the same context. No answer was discarded. Delivery timing inside that context cannot be verified.

```
Prompt transcription correction. Replace row 5 with exactly these eight entries, removing one duplicate -365694. All other rows unchanged. No tools or code. Return only the one final JSON answer.
-579906 -397361 -365694 -365694 -649125 -991080 -1333047 -1583172
```

The archived prompt shows the intended eight entries. Excluding this case leaves P2 G01 and G02 with two behavioral passes and one close parameter match. The P1 primary endpoint is unaffected.
