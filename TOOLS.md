# What the tool-use evidence supports

**We observed no tool calls in accepted client event streams for P6, P7, P7low and P8.** Three questions require different evidence.

| Question | Evidence | Limit |
|---|---|---|
| What did the experimenter disable? | [Command template](P6/main/cli.json), [launcher](codex_run.py), [collector](rw_collect.py) | CLI switches can vary by version and provider. |
| Did the client report a tool call on an accepted trial? | [Example event summary](P6/main/logs/R001.json), [P6 audit](P6/audit.json), [P8 audit](P8/audit.json) | We retained summaries. A warning can remain in an accepted turn. Failed or timed-out calls can lack complete events. |
| Was every tool unavailable throughout inference? | The archive lacks raw outbound request schemas and provider telemetry. | We cannot certify this stronger claim. |

## Historical study

P1–P4 had instruction-level restrictions only. See [the collection log](RUNS.md). P5 was a separate CLI pilot. The P6–P8 collector used empty temporary directories, ephemeral read-only sessions, ignored user configuration and disabled shell_tool, web search, memory reads and subagents. The only task message was the math prompt. Codex could also supply system and runtime context.

The collector required one started and one completed turn, one final answer, a successful process exit and no unexpected action events. Configuration warnings were allowed. A separate validator checked the answer vector. Across the four later blocks we retained 248 valid submissions, 27 timeouts and nine rate-related rejections. Neither alternative fits nor sign repairs entered the model’s score. External programs generated tables and evaluated archived submissions. No execution feedback reached the solver.

## Comparison with the MIT experiments

The authors of [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) describe a single response without tools for their MinAtar experiment. Their [repository](https://github.com/RikiyaT/lm_understand-logs) documents the [feature switches](https://github.com/RikiyaT/lm_understand-logs/blob/main/harness/codex_config.toml) and a per-turn event audit. Their reported 1,125 audited turns concern built-in Codex actions. Some other experiments explicitly ran generated Python in a separate sandbox and returned its output to the model. The same label cannot describe every experiment’s access to computation.

## Post hoc client diagnostic

Run `python3 probe_tools.py` with a compatible Codex executable and permission to bind a local loopback port. The script starts a mock Responses endpoint on 127.0.0.1. It uses a fresh home directory, passes no authentication variables, sends a dummy request and deliberately returns an HTTP error before any generation. It records only tool names from both top-level tools and nested additional_tools entries. The positive control leaves shell and subagent switches at their defaults.

| Synthetic configuration on codex-cli 0.180.0-alpha.5.1 | Declared names |
|---|---:|
| Positive control | 12 |
| Study switches | 5 |
| Study switches plus MIT’s published feature and agent flags | 4 |

The last request still declared `functions.exec`, `functions.wait`, `functions.request_user_input_async` and `functions.send_message_to_user_async`. See the [machine-readable output](tool_declarations.json) and [probe code](probe_tools.py). The names identify advertised interfaces. The mock never tested execution.

A temporary custom provider config replaced the study’s `--ignore-user-config` switch so the client could address the mock. The comparison uses the current local binary and a different provider, authentication state and model catalog. Some flags have changed across versions. We did not reproduce MIT’s original client, service, exact instructions or historical requests. This diagnostic cannot establish which interfaces those experiments exposed. It demonstrates why feature switches and clean event logs alone cannot establish that the outgoing tool list was empty.

For an independent follow-up, preserve the actual outbound tool declarations after removing private metadata, verify a positive control, and retain redacted per-turn event streams. Treat any stricter collection as a separate sample.
