# From prompts to scores

## Offline verification

Run these commands from the repository root in a disposable copy. The archived environment used Python 3.12, NumPy 2.5.2 and one OpenBLAS thread. Install NumPy first. Node.js enables the optional interactive tests. Small floating-point differences can occur across machines.

```bash
export OPENBLAS_NUM_THREADS=1
python3 -m unittest -v
python3 rw_audit.py P6
```

To regenerate the scores and reports, use the commands below. The stored fits allow replay without rerunning the P6 optimizers. The two commented commands are optional and more expensive. P8 and the multi-output scripts recompute their own controls.

```bash
export OPENBLAS_NUM_THREADS=1
# python3 rw_controls.py P6 --workers 5
python3 rw_score.py P6
# python3 rw_sensitivity.py P6 --refit
python3 rw_sensitivity.py P6
python3 rw_report.py P6
python3 rw_audit.py P6
python3 rw_validation.py P8
python3 rw_figure.py P8
python3 build_explorer.py P6 --validation P8
python3 wide.py P7
python3 wide.py P7low
```

The [study plan](../P6_PLAN.md) preceded scoring in the local record. The [audit](../rw_audit.py) reparses the English prompts, checks seed commitments, prompt hashes, responses and event summaries, and verifies P6 predictions and parameter errors with scalar calculations and a separate minimum-cost matching implementation. It shares test coordinate generation with the scorer. For the noise condition the scorer regenerates noise from the seed. The audit checks the displayed prompt without independently deriving the noise. [wide.py](../wide.py) verifies the multi-output archive.

## Fresh draws

```bash
python3 rw_study.py demo
```

This creates new problems and discloses the seeds without calling a model. Use a new directory for each study. A full new collection schedules 252 requests across four blocks. The next command with `--collect` **uses the active ChatGPT account’s Codex allowance**. It requires a compatible CLI and ChatGPT login. Availability, rate limits and models can change. P7low and P8 were separate follow-ups.

```bash
python3 rw_study.py new_run --collect --workers 3
python3 rw_controls.py new_run
python3 rw_score.py new_run
python3 rw_report.py new_run
python3 rw_audit.py new_run
python3 build_explorer.py new_run
python3 wide.py new_run/wide
```

Use `--blocks main` to collect only the 100 primary cases. The full scalar summary requires main, rank and panel. The multi-output block can be scored separately. The collector holds fresh seeds in the parent process during collection. It checks ChatGPT authentication and does not load .env. Each block records a command template in cli.json. Model and effort requests vary by trial. See [client controls](../TOOLS.md).

## Archive layout

* **main** contains 100 independent P1-style networks. **rank** contains 12 constructed pairs. **panel** contains eight blocks of 15 conditions. [Multi-output tests](../WIDE.md) contain four targets per architecture. Table rows, evaluation points and reused targets do not constitute independent samples.
* **manifest.json** stores order, requested settings and prompt digests. **prompts/** contains the solver inputs. **answers/** contains replies accepted by the event filter. **logs/** retains event types, elapsed time, digests and usage where available. Fresh study seeds were written after locking the corresponding submissions. P7low reuses P7. The collector discarded rejected response text.
* **unlogged** means there was no recorded call. **timeout** means the 900-second limit elapsed. **invalid** means the answer failed validation. **rate** records a rate-related diagnostic, including cases with a final answer alongside an error event. Every scheduled trial stays in the primary denominator. Medians use observed values. Reporting valid submissions separately cannot remove selection bias.
* **results.json** feeds the explorer. **scores.csv** contains per-trial scores by method. **groups.csv** contains aggregate results. **pairs.csv** contains paired outcomes and alternative solutions. **perturb.csv** records estimated changes. **fits.json** stores numerical fits keyed by prompt digest. Wilson intervals describe each group separately. Test paired outcomes as pairs.
* [Control methods](../rw_controls.py) use the prompt and public task information. Adam uses four initializations and 2,500 full-batch steps, with 64 nested starts on the primary sample. Levenberg–Marquardt uses analytic derivatives, eight starts and at most 150 attempts per start. Both sample initializations from the base prior and select by observation error. The primary geometry solver fits planes through triples. The shifted control reuses the next answer cyclically within each group. Budgets differ.
* [The paired design](../RANK_PROTOCOL.md) explains the queries. The perturbation check uses the known target to align the hidden-unit order of two independent answers. It checks the largest component of the change, its sign and the relative error of the change vector. The solver saw no target weights or clues that two problems differed by a single parameter.
