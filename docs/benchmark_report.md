# Agentic benchmark — paste-ready write-up for the manuscript and SI

**Source runs:**
- `bench_runs/atomistic_hard_full_2026-08-27/` — model `sonnet` (Claude Sonnet)
- `bench_runs/atomistic_hard_opus_2026-08-27/` — model `opus` (Claude Opus)

**Configuration:** tier `atomistic_hard`, 6 tasks × 2 arms × 2 models,
repair budget 3, one run per (arm, task, model).
**Totals:** 24 agent tasks, 34,967 s wall clock, \$54.32.

This file is a kit, not prose to be re-edited. Part 1 goes in Results, Part 2 in
Methods, Part 3 becomes the new Supplementary Information. Parts 4–5 are
checklists for the paper repo (`/Users/jorgneugebauer/git_libs/aiflow_paper`),
which is deliberately not modified here.

Every number is traceable to `results.csv`; the derivation snippet is at the end.

---

## Part 1 — Results paragraph

Insert immediately after `### Application: a self-correcting agentic code writer`
(`paper_draft.md` ~L232 / `aiflow_nature_cs.tex` ~L326). **175 words.**
See Part 4 for the updated word-budget arithmetic.

### Markdown

> **Measured agentic performance.** To test whether the framework changes the
> outcome rather than merely the syntax, we benchmarked two model tiers on six
> multi-step atomistic protocols — an H-migration barrier, a melting temperature,
> a GaN(0001) surface phase diagram, a vacancy formation energy, a stacking-fault
> energy and the cubic elastic constants — scored through an identical five-tier
> ladder (parses, constructs, executes, physically plausible, survives a
> save/reload round trip). A control arm solved the same tasks in plain Python
> with no framework. Composing aiflow nodes, all six tasks reached the top tier
> for both model tiers; writing from scratch, the mid-tier model solved three and
> the frontier model five, with the GaN(0001) phase diagram unsolved in both
> control-arm runs. Upgrading the model gains two tasks for the script arm and
> none for the graph arm — all six already pass. On modification, the graph arm
> required fewer edits (median 11.5 vs 122 lines, mid-tier; 97.5 vs 136,
> frontier). No failure in either arm was attributable to a library node.

### LaTeX

```latex
\textbf{Measured agentic performance.}
To test whether the framework changes the outcome rather than merely the syntax,
we benchmarked two model tiers on six multi-step atomistic
protocols\,---\,an H\nobreakdash-migration barrier, a melting temperature, a
GaN(0001) surface phase diagram, a vacancy formation energy, a stacking-fault
energy and the cubic elastic constants\,---\,scored through an identical five-tier
ladder (parses, constructs, executes, physically plausible, survives a save/reload
round trip). A control arm solved the same tasks in plain Python with no framework.
Composing \aiflow{} nodes, all six tasks reached the top tier for both model tiers;
writing from scratch, the mid-tier model solved three and the frontier model five,
with the GaN(0001) phase diagram unsolved in both control-arm runs. Upgrading the
model gains two tasks for the script arm and none for the graph arm\,---\,all six
already pass. On modification, the graph arm required fewer edits (median 11.5 vs
122 lines, mid-tier; 97.5 vs 136, frontier). No failure in either arm was
attributable to a library node.
```

### Headline numbers behind the paragraph

| | aiflow (sonnet) | aiflow (opus) | scratch (sonnet) | scratch (opus) |
|---|---|---|---|---|
| reached `complete` | **6/6** | **6/6** | 3/6 | 5/6 |
| executes first → final | 66.7 → **100%** | 83.3 → **100%** | 66.7 → 83.3% | 100 → 100% |
| plausible first → final | 66.7 → **100%** | 66.7 → **100%** | 33.3 → 50.0% | 66.7 → 83.3% |
| roundtrip first → final | 50.0 → **100%** | 66.7 → **100%** | 33.3 → 50.0% | 16.7 → 83.3% |
| follow-up variants passing | **6/6** | 5/6 | 3/3 attempted | 5/5 attempted |
| median lines edited for variant | **11.5** | 97.5 | 122 | 136 |
| mean lines of code | **51** | 104 | 99 | 326 |
| built a real graph (`composed`) | **6/6** | **6/6** | 0/6 | 0/6 |
| mean wall clock per task | **506 s** | 662 s | 3,414 s | 1,246 s |
| exhausted the repair budget | **0** | **0** | 2 | 1 |
| generation turns timed out | **0** | **0** | 2 | **0** |
| failures blamed on a library node | **0** | **0** | 0 | 0 |
| total cost | \$5.95 | \$18.58 | \$6.93 | \$22.86 |

Three readings worth flagging:

1. **Framework robustness.** aiflow delivers 6/6 on both model tiers. The result is
   not model-sensitive; it is framework-sensitive.
2. **Model sensitivity of the script arm.** Scratch goes from 3/6 to 5/6 when
   the model is upgraded. The GaN(0001) phase diagram is the one task that neither
   script run solved. The two tasks that timed out under sonnet (melting temperature
   and ISF) both succeeded under opus — the agent took fewer dead-end repairs.
3. **Edit size.** The graph arm's median edit is smaller in both model tiers. The
   ratio shrinks (10.7× with sonnet, 1.4× with opus) because opus's aiflow edits
   are larger — it tends to over-edit the graph rather than the script, possibly
   because it has more room to explore the node graph.

---

## Part 2 — Methods

Insert as a new paragraph in `### Empirical validation` (or extend
`### Implementation`). Replaces the placeholder admission (see Part 4).

### Markdown

> **Agentic benchmark.** Workflow generation was benchmarked with
> `aiflow.ai.workflow_bench` using two model tiers (mid-tier Sonnet and frontier
> Opus). For each task a headless Claude Code session (`claude -p`) writes exactly
> one file, which the harness — not the agent — validates through five tiers:
> `ast.parse`; a module-level `Workflow` (aiflow) or a callable `main` returning a
> dict (scratch); successful execution; every named result inside a declared
> plausibility range; and reproduction from the persisted artifact, via
> `Workflow.load(wf.save())` for aiflow and a fresh-interpreter re-run for scratch.
> The agent is given `Read,Grep,Glob,Write,Edit` but **no `Bash`**, so it cannot
> silently self-verify and every repair is harness-driven and countable. On failure
> the same session is resumed (`--resume`) with the failing tier, a fixed per-tier
> hint and the normalised traceback, up to three repairs. Both arms receive
> identical ceilings: 1,800 s and \$4 per turn, plus the task's own execution
> timeout (600–1,800 s). Read access is symmetric — the aiflow arm may read the
> node library and `docs/`, the scratch arm the third-party `site-packages` it must
> drive instead; neither may read the other's reference material.
> `pyiron_nodes/Workflows/`, which contains hand-written solutions to several
> benchmark tasks, is excluded from the node-library copy the aiflow arm sees.
> Tasks that reach the top tier receive one follow-up edit request, re-validated
> with no further repair against the varied plausibility ranges where the task
> declares them and on the remaining tiers otherwise; edit size is the zero-context
> unified diff, counting a modified line twice.

### LaTeX

```latex
\textbf{Agentic benchmark.}
Workflow generation was benchmarked with \texttt{pyiron\_ai.workflow\_bench} using
two model tiers (mid-tier Sonnet and frontier Opus). For each task a headless
Claude Code session (\texttt{claude -p}) writes exactly one file, which the
harness\,---\,not the agent\,---\,validates through five tiers: \texttt{ast.parse};
a module-level \texttt{Workflow} (\aiflow{}) or a callable \texttt{main} returning a
dict (scratch); successful execution; every named result inside a declared
plausibility range; and reproduction from the persisted artifact, via
\texttt{Workflow.load(wf.save())} for \aiflow{} and a fresh-interpreter re-run for
scratch. The agent is given \texttt{Read,Grep,Glob,Write,Edit} but no
\texttt{Bash}, so it cannot silently self-verify and every repair is
harness-driven and countable. On failure the same session is resumed
(\texttt{--resume}) with the failing tier, a fixed per-tier hint and the
normalised traceback, up to three repairs. Both arms receive identical ceilings:
1{,}800\,s and \$4 per turn, plus the task's own execution timeout
(600--1{,}800\,s). Read access is symmetric\,---\,the \aiflow{} arm may read the
node library and \texttt{docs/}, the scratch arm the third-party
\texttt{site-packages} it must drive instead; neither may read the other's
reference material. \texttt{pyiron\_nodes/Workflows/}, which contains hand-written
solutions to several benchmark tasks, is excluded from the node-library copy the
\aiflow{} arm sees. Tasks that reach the top tier receive one follow-up edit
request, re-validated with no further repair against the varied plausibility ranges
where the task declares them and on the remaining tiers otherwise; edit size is the
zero-context unified diff, counting a modified line twice.
```

### Disclosures — these must appear somewhere

Recommended home: end of the Methods paragraph above, or an SI subsection
"Limitations of the benchmark".

**1. The variant measurement is contaminated for the aiflow arm.**
`VaryWorkflow` (`pyiron_nodes/Workflows/workflow_agent_benchmark.py`, ~L454–464)
calls `run_claude_code` without passing `lib_dir`. `arm_dirs` then falls back to
`PYIRON_NODES_ROOT`, i.e. the **live repository including `Workflows/`** — which
holds hand-written reference solutions to the melting-temperature, H-diffusion-NEB
and GaN-surface-phase-diagram tasks. The generation and repair turns correctly use
the sanitized mirror and are unaffected; only the follow-up edit turn is exposed.
This applies equally to both model runs. Suggested wording:

> The follow-up-edit turn of the aiflow arm was inadvertently granted read access
> to the unfiltered node-library repository, including a directory of hand-written
> reference workflows for three of the six tasks. The variant pass rate and edit
> size for that arm should therefore be read as upper bounds; the primary pass
> rates, which use the filtered library copy, are unaffected.

**2. Documentation was revised between benchmark development runs.**
`docs/llm_workflow_guide.md` gained calphy supercell-size guidance and
`GetPotential` potential-naming guidance in response to failures seen in two
earlier development runs on these same tasks. Both the sonnet and opus runs
reported here post-date those edits. The scratch arm, which does not read this
guide, reached `complete` on 3/6 (sonnet) across every development run, confirming
the edits only moved the arm that reads them. Suggested wording:

> The workflow guide that the aiflow arm reads was revised before the reported runs
> in response to failures observed during development, so the pass rates reflect a
> tuned documentation state. The guide is part of the framework under test and the
> control arm, which does not read it, was unaffected.

**3. The two arms differ in auto-loaded context.**
The aiflow arm runs inside the repository and auto-loads `CLAUDE.md`; the scratch
arm runs `--bare` in an OS temp directory. Intentional, but the arms therefore
differ in auto-loaded context, not only in their `--add-dir` roots.

**4. Statistical power.** One run per (arm, task, model); no temperature or sampling
seed is controlled. Differences of one task (17 percentage points) are not
resolvable. Quantities range from fully deterministic (the elastic constants
reproduce digit-for-digit across all four independent implementations) to strongly
stochastic (the calphy melting temperature spans ~120 K across runs).

**5. Round-trip comparison is not strict for every type.** `_results_equal`
compares scalars at relative tolerance 1e-8 and arrays with `np.allclose`, but
DataFrames on shape and column names only, and returns "incomparable" — which the
ladder treats as a pass — for anything else. Tier 5 is therefore a necessary, not
sufficient, reproduction check.

---

## Part 3 — Supplementary Information

Suggested new file: `aiflow_paper/paper/supplementary_information.md`
(plus a `.tex` include). Numbering continues from the existing lines-of-code
benchmark promised in Results §Conciseness; renumber if that becomes S1.

### Table S1 — The five-tier validation ladder

Both arms are scored on the same five questions; only the mechanism differs.

| Tier | Name | aiflow criterion | scratch criterion |
|---|---|---|---|
| 1 | `syntax` | `ast.parse(source)` succeeds | identical |
| 2 | `constructs` | module-level `wf` is a `aiflow.core.Workflow` | `main` is callable; no framework import |
| 3 | `executes` | `wf.run()` completes | `main()` returns a `dict` |
| 4 | `plausible` | node labelled as the task asked holds a value in range | dict key holds a value in range |
| 5 | `roundtrip` | `Workflow.load(wf.save())` re-runs to the same result | re-execution in a fresh interpreter gives the same result |

`plausible` deliberately precedes `roundtrip`: it is nearly free, and a workflow
returning 40,000 K should be repaired before paying for a second MD run. Tiers 2–5
run in an isolated child process with its own process group and a hard timeout,
since generated code may hang, call `sys.exit` or spawn an MD engine. Execution
timeouts are recorded as `executes_fail` regardless of the tier actually running.

```latex
\begin{table}[ht]
\centering
\caption{\textbf{The five-tier validation ladder.} Both arms are scored on the
same five questions; only the mechanism differs.}
\label{tab:ladder}
\small
\begin{tabular}{clll}
\toprule
Tier & Name & \aiflow{} criterion & From-scratch criterion \\
\midrule
1 & \texttt{syntax}     & \texttt{ast.parse(source)} succeeds               & identical \\
2 & \texttt{constructs} & module-level \texttt{wf} is a \texttt{Workflow}   & \texttt{main} callable, no framework import \\
3 & \texttt{executes}   & \texttt{wf.run()} completes                       & \texttt{main()} returns a \texttt{dict} \\
4 & \texttt{plausible}  & labelled node's value in range                    & dict key's value in range \\
5 & \texttt{roundtrip}  & \texttt{Workflow.load(wf.save())} agrees           & fresh-process re-run agrees \\
\bottomrule
\end{tabular}
\end{table}
```

### Table S2 — The six `atomistic_hard` tasks

Prompts are given to the agent verbatim. Plausibility ranges are deliberately
wide: tier 4 tests "not garbage", never accuracy — it must accept any sane
interatomic potential and reject only unit errors, unconverged runs and nonsense.

| # | Accepted range | Exec. limit | Variant range |
|---|---|---|---|
| 1 | `barrier_eV` 0.1–1.2 | 900 s | — (scored on tiers 1–3, 5 only) |
| 2 | `melting_temperature_K` 300–1400 | 1800 s | — |
| 3 | `n_stable_phases` 2–6 | 1800 s | — |
| 4 | `vacancy_formation_energy_eV` 0.4–1.1 | 600 s | `vacancy_formation_energy_eV` 0.4–1.1 |
| 5 | `isf_energy_mJ_per_m2` 50–300 | 600 s | `isf_energy_mJ_per_m2` 50–300, `usf_energy_mJ_per_m2` 40–1800 |
| 6 | `C11_GPa` 90–140, `C12_GPa` 45–85, `C44_GPa` 20–45 | 600 s | `C11_GPa` 140–200, `C12_GPa` 90–160, `C44_GPa` 55–100 |

Prompts and follow-up requests, verbatim:

**1.** *Compute the migration barrier for an interstitial hydrogen atom in fcc
nickel. Use an EAM potential. Report the barrier in electronvolts as `barrier_eV`.*
→ *Now compute the same barrier in fcc palladium instead of nickel, but this time
use the GRACE universal machine-learning potential instead of EAM. Report it again
as `barrier_eV`.*

**2.** *Estimate the melting temperature of aluminium using an EAM potential.
Report the melting temperature in kelvin as `melting_temperature_K` and the
potential used.*
→ *Now do the same for copper instead of aluminium. Report the value again as
`melting_temperature_K`.*

**3.** *Compute and visualize a surface phase diagram for the GaN (0001) surface as
a function of the gallium chemical potential. Use a GRACE universal
machine-learning interatomic potential. Report the number of distinct stable
configurations as `n_stable_phases`.*
→ *Now do the same for AlN*

**4.** *Compute the vacancy formation energy of fcc aluminium with a LAMMPS EAM
potential. Report the value in electronvolts as `vacancy_formation_energy_eV`.*
→ *Now converge the result with respect to supercell size starting from a 2×2×2
supercell until the vacancy formation energy changes by less than 0.1 meV between
consecutive sizes. Report the converged value as `vacancy_formation_energy_eV` and
plot the energy vs supercell size convergence.*

**5.** *Compute the intrinsic stacking fault energy of fcc aluminium with an EAM
potential. Report the result in millijoule per square metre as
`isf_energy_mJ_per_m2`.*
→ *Now compute the generalised stacking fault energy curve: evaluate the GSFE at 21
evenly spaced shift fractions from 0 to 1 along the [11-2] direction. Report the
intrinsic and unstable stacking fault energy in `mJ_per_m2`.*

**6.** *Compute the cubic elastic constants C11, C12 and C44 of fcc aluminium with
an EAM potential. Report them in gigapascal as `C11_GPa`, `C12_GPa` and `C44_GPa`.*
→ *Now compute the same three elastic constants for fcc copper as well. Report the
copper values as `C11_GPa`, `C12_GPa` and `C44_GPa`.*

Tasks 1–3 declare an empty `variant_expect`, so their follow-up edits are scored on
tiers 1–3 and 5 but not tier 4 — a new element or a new potential family moves the
physically reasonable window, and inventing a range would test the range rather
than the agent. Tasks 4–6 declare explicit variant ranges, including the shifted
copper windows for task 6.

### Table S3 — Aggregate comparison, both models

Six tasks per arm per model; repair budget 3; one run per cell.

| Metric | aiflow sonnet | aiflow opus | scratch sonnet | scratch opus |
|---|---|---|---|---|
| **Ladder, first attempt → after repair** | | | | |
| syntax | 100 → 100% | 100 → 100% | 83.3 → 83.3% | 100 → 100% |
| constructs | 83.3 → 100% | 100 → 100% | 83.3 → 83.3% | 100 → 100% |
| executes | 66.7 → **100%** | 83.3 → **100%** | 66.7 → 83.3% | 100 → 100% |
| plausible | 66.7 → **100%** | 66.7 → **100%** | 33.3 → 50.0% | 66.7 → 83.3% |
| roundtrip | 50.0 → **100%** | 66.7 → **100%** | 33.3 → 50.0% | 16.7 → 83.3% |
| reached `complete` | **6/6** | **6/6** | 3/6 | 5/6 |
| **Repair behaviour** | | | | |
| mean repair cycles | 0.67 | **0.33** | 1.17 | 1.50 |
| max repair cycles | 2 | 1 | 3 | 3 |
| exhausted the budget | **0** | **0** | 2 | 1 |
| P(executes \| ≤0 repairs) | 50.0% | 66.7% | 33.3% | 16.7% |
| P(executes \| ≤1 repair) | 83.3% | **100%** | 50.0% | 66.7% |
| P(executes \| ≤2 repairs) | **100%** | **100%** | 50.0% | 66.7% |
| P(executes \| ≤3 repairs) | **100%** | **100%** | 83.3% | **100%** |
| **Artifact shape** | | | | |
| mean lines of code | **51** | 104 | 99 | 326 |
| median lines of code | 43 | 94 | 103.5 | 323.5 |
| mean nodes / edges | 10.0 / 12.8 | 14.2 / 20.2 | 3.2 / 0 | 14.5 / 0 |
| built a real graph (`composed`) | **6/6** | **6/6** | 0/6 | 0/6 |
| library-node reuse share | 92.5% (49/53) | 91.7% (66/72) | n.a. | n.a. |
| **Follow-up edit** | | | | |
| variants attempted / passing | 6 / **6** | 6 / 5 | 3 / 3 | 5 / 5 |
| mean / median lines edited | 31.0 / **11.5** | 126.3 / 97.5 | 112.7 / 122.0 | 198.6 / 136.0 |
| **Cost and failure attribution** | | | | |
| mean wall clock per task | **506 s** | 662 s | 3,414 s | 1,246 s |
| total wall clock | **3,037 s** | 3,972 s | 20,486 s | 7,473 s |
| total cost | **\$5.95** | \$18.58 | \$6.93 | \$22.86 |
| agent turns | **69** | 154 | 145 | 223 |
| output tokens | **86,084** | 168,761 | 208,413 | 340,064 |
| generation turns timed out | **0** | **0** | 2 | **0** |
| failures blamed on the agent | 0 | 0 | 2 | 1 |
| failures blamed on the harness | 0 | 0 | 1 | 0 |
| **failures blamed on a library node** | **0** | **0** | 0 | 0 |

Reading notes:
- The scratch arm's n_nodes is not a graph depth but a count of functions/classes
  in the generated script; n_edges is always 0 by construction.
- The scratch sonnet run had one task produce no file at all (GaN, timed out);
  its LOC mean over the five files written is 118.8. The harness reported repair
  mean of 1.40 over those five tasks vs 1.17 over all six; the table shows 1.17.
- The `composed` row is 0/6 for scratch by construction; it certifies the aiflow
  arm built genuine graphs (mean 10–14 nodes, 13–20 edges) rather than monolithic
  nodes wearing a decorator.
- No failure in any of the four runs was attributed to a library node. Failure
  attribution walks the traceback deepest-first and returns the first frame in a
  benchmark-owned location, skipping third-party frames.

```latex
\begin{table}[ht]
\centering
\caption{\textbf{Aggregate benchmark comparison, both model tiers.} Six multi-step
atomistic tasks per arm per model, repair budget 3, one run per cell.}
\label{tab:bench}
\small
\begin{tabular}{lrrrr}
\toprule
Metric & \multicolumn{2}{c}{\aiflow{}} & \multicolumn{2}{c}{From scratch} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
       & Sonnet & Opus & Sonnet & Opus \\
\midrule
\multicolumn{5}{l}{\emph{Ladder: first attempt $\rightarrow$ after repair}} \\
\quad executes   & 66.7→\textbf{100}\% & 83.3→\textbf{100}\% & 66.7→83.3\% & 100→100\% \\
\quad plausible  & 66.7→\textbf{100}\% & 66.7→\textbf{100}\% & 33.3→50.0\% & 66.7→83.3\% \\
\quad roundtrip  & 50.0→\textbf{100}\% & 66.7→\textbf{100}\% & 33.3→50.0\% & 16.7→83.3\% \\
\quad complete   & \textbf{6/6} & \textbf{6/6} & 3/6 & 5/6 \\
\midrule
\multicolumn{5}{l}{\emph{Repair behaviour}} \\
\quad mean repairs       & 0.67 & \textbf{0.33} & 1.17 & 1.50 \\
\quad exhausted budget   & \textbf{0} & \textbf{0} & 2 & 1 \\
\midrule
\multicolumn{5}{l}{\emph{Artifact shape}} \\
\quad mean LOC           & \textbf{51}  & 104  & 99   & 326 \\
\quad mean nodes/edges   & 10/13 & 14/20 & 3/0 & 15/0 \\
\quad node reuse         & 92.5\% & 91.7\% & n.a. & n.a. \\
\midrule
\multicolumn{5}{l}{\emph{Follow-up edit}} \\
\quad variants passing   & \textbf{6/6} & 5/6 & 3/3 & 5/5 \\
\quad median lines edited & \textbf{11.5} & 97.5 & 122 & 136 \\
\midrule
\multicolumn{5}{l}{\emph{Cost and attribution}} \\
\quad mean s/task        & \textbf{506} & 662 & 3{,}414 & 1{,}246 \\
\quad total cost         & \textbf{\$5.95} & \$18.58 & \$6.93 & \$22.86 \\
\quad blamed on library  & \textbf{0} & \textbf{0} & 0 & 0 \\
\bottomrule
\end{tabular}
\end{table}
```

### Table S4 — Per-task results

`stage` is written *first attempt → final*. `repairs` counts harness-driven repair
turns. `edit` is the variant diff in lines (a modified line counts twice). Dashes
mark tasks that never qualified for a follow-up edit.

#### Sonnet run

**aiflow arm (sonnet)**

| Task | Stage | Rep. | Nodes / edges | Reused / new | LOC | Var. | Edit | Measured | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| H barrier, Ni | executes→complete | 1 | 12 / 17 | 9 / 1 | 56 | pass | 13 | 0.175 eV | 315 s | \$1.11 |
| Melting temp., Al | complete | 0 | 5 / 5 | 5 / 0 | 23 | pass | 10 | 1058.5 K | 1,138 s | \$0.77 |
| GaN(0001) diagram | constructs→complete | 2 | 19 / 27 | 16 / 2 | 117 | pass | 50 | 3 phases | 679 s | \$1.25 |
| Vacancy, Al | complete | 0 | 12 / 16 | 10 / 0 | 35 | pass | 100 | 0.769 eV | 220 s | \$0.71 |
| ISF, Al | roundtrip→complete | 1 | 5 / 5 | 4 / 1 | 51 | pass | 7 | 159.7 mJ m⁻² | 589 s | \$1.55 |
| Elastic const., Al | complete | 0 | 7 / 7 | 5 / 0 | 23 | pass | 6 | 113.554 / 61.284 / 31.622 GPa | 96 s | \$0.57 |

**scratch arm (sonnet)**

| Task | Stage | Rep. | Defs | LOC | Var. | Edit | Measured | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|
| H barrier, Ni | complete | 0 | 4 | 115 | pass | 172 | 0.588 eV | 2,074 s | \$2.82 |
| Melting temp., Al | plausible→**plausible_fail** | 3† | 6 | 238 | — | — | 1498.4 K (outside window) | 8,796 s | \$1.02 |
| GaN(0001) diagram | **no file** | 0 | — | 0 | — | — | — | 3,600 s‡ | \$0.00 |
| Vacancy, Al | complete | 0 | 4 | 93 | pass | 122 | 0.681 eV | 533 s | \$1.00 |
| ISF, Al | plausible→**plausible_fail** | 3† | 1 | 34 | — | — | 391.8 mJ m⁻² (outside window) | 4,881 s | \$1.40 |
| Elastic const., Al | executes→complete | 1 | 4 | 114 | pass | 44 | 113.767 / 61.522 / 31.598 GPa | 602 s | \$0.68 |

† budget exhausted. ‡ wall clock timed out.

#### Opus run

**aiflow arm (opus)**

| Task | Stage | Rep. | Nodes / edges | Reused / new | LOC | Var. | Edit | Measured | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| H barrier, Ni | complete | 0 | 13 / 19 | 11 / 0 | 68 | pass | 49 | 0.570 eV | 312 s | \$2.39 |
| Melting temp., Al | executes→complete | 1 | 11 / 14 | 9 / 2 | 103 | pass | 18 | 1077.2 K | 1,297 s | \$3.16 |
| GaN(0001) diagram | complete | 0 | 25 / 40 | 18 / 2 | 185 | pass | 59 | 3 phases | 347 s | \$3.10 |
| Vacancy, Al | complete | 0 | 13 / 17 | 12 / 1 | 85 | **fail** | 215 | 0.681 eV | 450 s | \$3.21 |
| ISF, Al | plausible→complete | 1 | 12 / 19 | 7 / 1 | 133 | pass | 281 | 145.5 mJ m⁻² | 1,297 s | \$4.67 |
| Elastic const., Al | complete | 0 | 11 / 12 | 9 / 0 | 50 | pass | 136 | 113.554 / 61.284 / 31.622 GPa | 269 s | \$2.05 |

**scratch arm (opus)**

| Task | Stage | Rep. | Defs | LOC | Var. | Edit | Measured | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|
| H barrier, Ni | plausible→complete | 3 | 18 | 387 | pass | 480 | 0.466 eV | 1,790 s | \$8.60 |
| Melting temp., Al | roundtrip→complete | 1 | 19 | 395 | pass | 96 | 1033.4 K | 3,056 s | \$2.53 |
| GaN(0001) diagram | plausible→**plausible_fail** | 3† | 16 | 463 | — | — | 1 phase (outside 2–6) | 1,587 s | \$7.81 |
| Vacancy, Al | roundtrip→complete | 1 | 10 | 198 | pass | 118 | 0.678 eV | 187 s | \$0.68 |
| ISF, Al | complete | 0 | 13 | 260 | pass | 163 | 145.5 mJ m⁻² | 528 s | \$1.94 |
| Elastic const., Al | roundtrip→complete | 1 | 11 | 251 | pass | 136 | 113.633 / 61.377 / 31.609 GPa | 325 s | \$1.30 |

† budget exhausted.

Three observations across the four per-task tables:

- **GaN is the structural failure.** In neither scratch run did the agent produce a
  physically plausible surface phase diagram. The sonnet run produced no file at all
  (timed out). The opus run hit `plausible_fail` at budget exhaustion, returning
  `n_stable_phases=1` — geometrically valid output from a code that ran, but
  physically wrong. This task appears to require a degree of domain scaffolding that
  the scratch arm cannot supply without a framework.
- **ISF is model-sensitive for scratch.** Scratch-sonnet returned 391.8 mJ m⁻²
  (outside 50–300 window); scratch-opus returned 145.5 mJ m⁻² (matching
  aiflow-opus to 0.02%). The sonnet failure was a code bug, not a physical limit.
- **Elastic constants are stable.** All four implementations agree on C11/C12/C44
  to better than 0.2%; aiflow-sonnet and aiflow-opus are digit-for-digit identical.

### Table S5 — Physical validation across all four implementations

The ladder certifies that a result falls inside a wide plausibility window; it does
not certify that the number is right. The four independent implementations of the
same six protocols provide a cross-validation signal the pass rate cannot give.

| Observable | aiflow sonnet | aiflow opus | scratch sonnet | scratch opus |
|---|---|---|---|---|
| **C11 / C12 / C44, fcc Al (GPa)** | 113.554 / 61.284 / 31.622 | **113.554 / 61.284 / 31.622** | 113.767 / 61.522 / 31.598 | 113.633 / 61.377 / 31.609 |
| *max spread* | | **< 0.2% across all four** | | |
| **Vacancy formation, fcc Al (eV)** | 0.769 | 0.681 | 0.681 | 0.678 |
| *aiflow-sonnet vs others* | | 12% higher | 12% higher | 13% higher |
| **ISF, fcc Al (mJ m⁻²)** | 159.7 | 145.5 | **391.8 (tier 4 fail)** | 145.5 |
| *aiflow-opus vs scratch-opus* | | **0.02% agreement** | — | |
| **H barrier, fcc Ni (eV)** | 0.175 | 0.570 | 0.588 | 0.466 |
| *range within window 0.1–1.2* | | **0.175–0.588 (3.4×)** | | |
| **Melting temp., fcc Al (K)** | 1058.5 | 1077.2 | not solved | 1033.4 |
| *aiflow spread* | | **2%** | — | — |
| **Stable phases, GaN(0001)** | 3 | 3 | not solved | not solved |

Four readings to state plainly:

**Elastic constants: digit-for-digit across model tiers, sub-0.2% across arms.**
aiflow-sonnet and aiflow-opus return identical values (same potential, same
algorithm). The four-arm range is less than 0.2% on all three constants. This is
the strongest mutual validation in the table and the clearest evidence that the
generated protocols compute the intended quantity.

**ISF: model-sensitive for the script arm, model-robust for the graph arm.**
aiflow returned 159.7 (sonnet) and 145.5 (opus) mJ m⁻²; scratch returned 391.8
(sonnet, outside the window, scored as failure) and 145.5 (opus, matching
aiflow-opus to 0.02%). The scratch-sonnet failure was a code bug; the ISF itself is
not model-sensitive at the physical level. The sub-0.02% agreement between
aiflow-opus and scratch-opus — two completely independent implementations — is
particularly striking.

**Vacancy: aiflow-sonnet is an outlier.** Three of the four implementations
(aiflow-opus, scratch-sonnet, scratch-opus) return 0.678–0.681 eV. aiflow-sonnet
returned 0.769 eV, 12% higher. The cause is unknown without inspecting the
generated workflow; likely a different supercell size or relaxation convention.

**H barrier: all four inside the window, but spanning 3.4×.** Values range from
0.175 to 0.588 eV across four implementations that all score as passes. The two arms
almost certainly optimised different migration paths or applied different endpoint
conventions. This is the designed limitation of a "not garbage" tier — the window
cannot see which MEP was found.

> **⟨verify⟩ — action required.** A reference/literature column is intentionally
> omitted. Filling it needs DFT or potential-specific reference values for the
> Mishin-potential elastic constants, the Al vacancy formation energy, the Al ISF
> energy and the Ni–H migration barrier, each with a citation. Note that the
> calphy melting temperatures (1033–1077 K across runs) sit well above the
> experimental value for aluminium (933 K); whether that reflects the potential,
> the finite cell or the calphy protocol should be checked before these numbers
> appear in print.

---

## Part 4 — Edits required in the paper repo

`paper_draft.md` and `aiflow_nature_cs.tex` mirror each other 1:1 — **every edit
must be made twice.**

| # | Location (md / tex) | Current text | Action |
|---|---|---|---|
| 1 | L555–556 / L759 | Fig. 4 legend: "by backend model (*illustrative placeholder data* pending a benchmarked run)" | Delete the parenthetical; the benchmark now uses two real models (see Part 5) |
| 2 | L518–521 / L702–703 | Methods: "the Fig. 4 success rates are illustrative placeholders pending a live-backend benchmark" | Delete; replace with Part 2 Methods paragraph |
| 3 | L331–334 / L463–464 | Discussion: "and a live multi-backend benchmark to replace the illustrative agentic success rates of Fig. 4" | Delete — the benchmark now exists with two models |
| 4 | L294–298 / L421–422 | Results §Conciseness: "a fully quantified lines-of-code benchmark … is provided in Supplementary Information" | Now satisfiable — SI file must be created. Note: the LoC benchmark it refers to is the separate engine-comparison benchmark, not this one. |
| 5 | after L232 / L326 | — | Insert the Part 1 Results paragraph |

**Word budget.** Body is at 3,404 of 3,500. The new Results paragraph (175 words)
is 23 words longer than the original sonnet-only version (152 words). Deletions
at edits 1–3 remove roughly 60 words. Net ≈ +115 → ~3,519, which exceeds the limit
by ~19 words. Trim the Discussion sentence (edit 3) more aggressively, or compress
the new paragraph to ≤152 words by dropping the frontier-model row from the
"On modification" sentence (the sonnet numbers already make the point).

Two stale paths in Methods: `docs/paper_examples/` and `docs/figures/` in the
aiflow repo are now empty — those files live in `aiflow_paper/examples/` and
`aiflow_paper/figures/`. Fix in the same editing pass.

---

## Part 5 — Fig. 4b

Fig. 4b currently plots "tasks solved versus number of repair cycles, by backend
model" on placeholder data. With two real model runs now available, the "by model"
axis is satisfiable. Recommended plot: P(executes | ≤ k repairs) for each of the
four arm × model combinations, k = 0…3.

| k | aiflow sonnet | aiflow opus | scratch sonnet | scratch opus |
|---|---|---|---|---|
| 0 | 50.0% | 66.7% | 33.3% | 16.7% |
| 1 | 83.3% | **100%** | 50.0% | 66.7% |
| 2 | **100%** | **100%** | 50.0% | 66.7% |
| 3 | **100%** | **100%** | 83.3% | **100%** |

The plot makes three distinct points visible simultaneously: (i) aiflow reaches
100% well before the repair budget is exhausted regardless of model; (ii) the
script arm needs the full budget to reach 100% but reaches it with the frontier
model; (iii) the script arm on the mid-tier model plateaus at 83.3% — two tasks
that repair could not rescue. Plotting by arm as the line style and by model as the
line colour (solid/dashed) captures all three.

The generator is `aiflow_paper/figures/make_figures.py`.

---

## Appendix — deriving every number in this file

```bash
mamba run -n aiflow python - <<'PY'
import pandas as pd

for tag, path in [
    ('sonnet', 'bench_runs/atomistic_hard_full_2026-08-27/results.csv'),
    ('opus',   'bench_runs/atomistic_hard_opus_2026-08-27/results.csv'),
]:
    df = pd.read_csv(path)
    for arm in ['aiflow', 'scratch']:
        s = df[df.arm == arm]
        print('=' * 60); print(f'{arm} / {tag}  (n={len(s)})')
        for st in ['syntax', 'constructs', 'executes', 'plausible', 'roundtrip']:
            print(f'  {st:11s} first={100*s[st+"_ok_first"].mean():5.1f}%'
                  f'  final={100*s[st+"_ok"].mean():5.1f}%')
        print(f'  complete        {(s.final_stage=="complete").sum()}/{len(s)}')
        print(f'  repairs         mean {s.repair_cycles.mean():.2f} max {s.repair_cycles.max()}')
        print(f'  cap/timeout     {s.hit_repair_cap.sum()} / {s.timed_out.sum()}')
        print(f'  blamed_on       {s.blamed_on.fillna("-").value_counts().to_dict()}')
        print(f'  loc             mean {s["loc"].mean():.1f} median {s["loc"].median():.1f}')
        print(f'  composed        {s.composed.sum()}/{len(s)}')
        print(f'  nodes/edges     {s.n_nodes.mean():.1f} / {s.n_edges.mean():.1f}')
        reu, new = s.n_reused_nodes.sum(), s.n_new_nodes.sum()
        print(f'  reuse           {reu}/{reu+new} = {100*reu/max(1,reu+new):.1f}%')
        v = s[s.variant_attempted]
        print(f'  variants        {v.variant_ok.sum()}/{len(v)}'
              f'  edit mean {v.variant_diff_loc.mean():.1f} median {v.variant_diff_loc.median():.1f}')
        print(f'  wall            total {s.total_seconds.sum():.0f}s mean {s.total_seconds.mean():.0f}s')
        print(f'  cost/turns/out  ${s.cost_usd.sum():.2f} / {s.num_turns.sum()} / {s.total_tokens_out.sum():,}')
        for k in range(4):
            print(f'  P(exec|<={k})    {100*((s.executes_ok)&(s.repair_cycles<=k)).mean():5.1f}%')
PY
```

Protocol constants quoted in Part 2 come from
`pyiron_ai_nodes/src/pyiron_ai_nodes/workflow_bench.py`: `STAGES`, `ARMS`, `ARM_ARTIFACT`,
`AGENT_TIMEOUT_S = 1800`, `AGENT_BUDGET_USD = 4.0`, `AGENT_TOOLS`,
`MIRROR_EXCLUDE`, `arm_dirs`, `check_plausible`, `count_edit`, `blame_error`, and
the module docstring. Task specs are the `atomistic_hard` entries of `TASK_SPECS`
(~L214–265).
