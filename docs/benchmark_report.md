# Agentic benchmark — paste-ready write-up for the manuscript and SI

**Source run:** `bench_runs/atomistic_hard_full_2026-08-27/` (`results.csv`)
**Configuration:** tier `atomistic_hard`, 6 tasks × 2 arms, model alias `sonnet`,
repair budget 3, one run per (arm, task).
**Totals:** 12 agent tasks, 23,523 s wall clock, \$12.88.

This file is a kit, not prose to be re-edited. Part 1 goes in Results, Part 2 in
Methods, Part 3 becomes the new Supplementary Information. Parts 4–5 are
checklists for the paper repo (`/Users/jorgneugebauer/git_libs/aiflow_paper`),
which is deliberately not modified here.

Every number below is traceable to `results.csv`; the derivation snippet is at the
end of this file.

---

## Part 1 — Results paragraph

Insert immediately after `### Application: a self-correcting agentic code writer`
(`paper_draft.md` ~L232 / `aiflow_nature_cs.tex` ~L326). **152 words.**

### Markdown

> **Measured agentic performance.** To test whether the framework changes the
> outcome rather than merely the syntax, we gave a headless coding agent six
> multi-step atomistic protocols — an H-migration barrier, a melting temperature,
> a GaN(0001) surface phase diagram, a vacancy formation energy, a stacking-fault
> energy and the cubic elastic constants — and scored each solution through an
> identical five-tier ladder (parses, constructs, executes, physically plausible,
> survives a save/reload round trip). A control arm solved the same tasks in plain
> Python with no framework. Composing aiflow nodes, all six tasks reached the top
> tier; writing from scratch, three did, two exhausting the repair budget and one
> the wall clock. The gap widens on modification: asked for one follow-up change,
> the graph arm passed 6/6 at a median of 11.5 edited lines, the script arm 3/3 of
> those it qualified for at 122. No failure in either arm was attributable to a
> library node.

### LaTeX

```latex
\textbf{Measured agentic performance.}
To test whether the framework changes the outcome rather than merely the syntax,
we gave a headless coding agent six multi-step atomistic protocols\,---\,an
H\nobreakdash-migration barrier, a melting temperature, a GaN(0001) surface phase
diagram, a vacancy formation energy, a stacking-fault energy and the cubic elastic
constants\,---\,and scored each solution through an identical five-tier ladder
(parses, constructs, executes, physically plausible, survives a save/reload round
trip). A control arm solved the same tasks in plain Python with no framework.
Composing \aiflow{} nodes, all six tasks reached the top tier; writing from
scratch, three did, two exhausting the repair budget and one the wall clock. The
gap widens on modification: asked for one follow-up change, the graph arm passed
6/6 at a median of 11.5 edited lines, the script arm 3/3 of those it qualified for
at 122. No failure in either arm was attributable to a library node.
```

### Headline numbers behind the paragraph

| | aiflow | scratch |
|---|---|---|
| reached `complete` (all five tiers) | **6/6** | 3/6 |
| executes, first attempt → after repair | 66.7% → **100%** | 66.7% → 83.3% |
| plausible, first → after repair | 66.7% → **100%** | 33.3% → 50.0% |
| roundtrip, first → after repair | 50.0% → **100%** | 33.3% → 50.0% |
| follow-up variants passing | **6/6** | 3/3 attempted (3 tasks never qualified) |
| median lines edited for the variant | **11.5** | 122.0 |
| mean lines of code | **51** | 99 (119 over files actually written) |
| built a real graph (`composed`) | **6/6** | 0/6 by construction |
| mean wall clock per task | **506 s** | 3,414 s |
| exhausted the repair budget | **0** | 2 |
| generation turns that hit the wall clock | **0** | 2 |
| failures blamed on a library node | **0** | 0 |

Two framings are worth leading with. First, the ladder is *identical* for both
arms — tier 5 asks each the same question, "does your persisted artifact reproduce
the result", which is what makes the two ladders comparable rather than merely
parallel. Second, the variant edit size (11.5 vs 122 median lines) is the
graph-beats-script claim measured instead of asserted.

---

## Part 2 — Methods

Insert as a new paragraph in `### Empirical validation`, or extend
`### Implementation`. Replaces the placeholder admission (see Part 4).

### Markdown

> **Agentic benchmark.** Workflow generation was benchmarked with
> `pyiron_ai.workflow_bench`. For each task a headless Claude Code session
> (`claude -p`, model alias `sonnet`) writes exactly one file, which the harness —
> not the agent — validates through five tiers: `ast.parse`; a module-level
> `Workflow` (aiflow) or a callable `main` returning a dict (scratch); successful
> execution; every named result inside a declared plausibility range; and
> reproduction from the persisted artifact, via `Workflow.load(wf.save())` for
> aiflow and a fresh-interpreter re-run for scratch. The agent is given
> `Read,Grep,Glob,Write,Edit` but **no `Bash`**, so it cannot silently self-verify
> and every repair is harness-driven and countable. On failure the same session is
> resumed (`--resume`) with the failing tier, a fixed per-tier hint and the
> normalised traceback, up to three repairs. Both arms receive identical ceilings:
> 1,800 s and \$4 per turn, plus the task's own execution timeout (600–1,800 s).
> Read access is symmetric — the aiflow arm may read the node library and
> `docs/`, the scratch arm the third-party `site-packages` it must drive instead;
> neither may read the other's reference material. `pyiron_nodes/Workflows/`,
> which contains hand-written solutions to several benchmark tasks, is excluded
> from the node-library copy the aiflow arm sees. Tasks that reach the top tier
> receive one follow-up edit request, re-validated with no further repair against
> the varied plausibility ranges where the task declares them and on the remaining
> tiers otherwise; edit size is the zero-context unified diff, counting a modified
> line twice.

### LaTeX

```latex
\textbf{Agentic benchmark.}
Workflow generation was benchmarked with \texttt{pyiron\_ai.workflow\_bench}. For
each task a headless Claude Code session (\texttt{claude -p}, model alias
\texttt{sonnet}) writes exactly one file, which the harness\,---\,not the
agent\,---\,validates through five tiers: \texttt{ast.parse}; a module-level
\texttt{Workflow} (\aiflow{}) or a callable \texttt{main} returning a dict
(scratch); successful execution; every named result inside a declared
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

Each is something a referee will look for. Recommended home: end of the Methods
paragraph above, or an SI subsection "Limitations of the benchmark".

**1. The variant measurement is contaminated for the aiflow arm.**
`VaryWorkflow` (`pyiron_nodes/Workflows/workflow_agent_benchmark.py`, ~L454–464)
calls `run_claude_code` without passing `lib_dir`. `arm_dirs` then falls back to
`PYIRON_NODES_ROOT`, i.e. the **live repository including `Workflows/`** — the
directory that holds hand-written reference solutions to the melting-temperature,
H-diffusion-NEB and GaN-surface-phase-diagram tasks. The generation and repair
turns correctly use the sanitized mirror and are unaffected; only the follow-up
edit turn is exposed. Suggested wording:

> The follow-up-edit turn of the aiflow arm was inadvertently granted read access
> to the unfiltered node-library repository, including a directory of hand-written
> reference workflows for three of the six tasks. The variant pass rate and edit
> size for that arm should therefore be read as upper bounds; the primary pass
> rates, which use the filtered library copy, are unaffected.

**2. Documentation was revised between runs on this task set.**
`docs/llm_workflow_guide.md` gained calphy supercell-size guidance and
`GetPotential` potential-naming guidance in direct response to failures observed
in two earlier runs of these same six tasks. The reported run post-dates those
edits. This is defensible — the guide is part of the framework under test, and it
is the documented repair mechanism — but it must be stated. Supporting fact: the
scratch arm reached `complete` on 3/6 (once 4/6) in every run, i.e. the guide
edits moved only the arm they apply to. Suggested wording:

> The workflow guide that the aiflow arm reads was revised between benchmark runs
> in response to observed failures, so the reported pass rates reflect a tuned
> documentation state. The guide is part of the framework under test and the
> control arm, which does not read it, was unaffected.

**3. The two arms differ in auto-loaded context.**
The aiflow arm runs inside the repository and auto-loads `CLAUDE.md`; the scratch
arm runs `--bare` in an OS temp directory precisely so it cannot traverse to that
file. Intentional, but the arms therefore differ in auto-loaded context, not only
in their `--add-dir` roots.

**4. Statistical power.** One run per (arm, task); no temperature or sampling seed
is controlled. Differences of one task (17 percentage points) are not resolvable.
Quantities measured here range from fully deterministic (the elastic constants
reproduce to all printed digits across independent runs) to strongly stochastic
(the calphy melting temperature spans ~120 K across runs).

**5. Round-trip comparison is not strict for every type.** `_results_equal`
compares scalars at relative tolerance 1e-8 and arrays with `np.allclose`, but
DataFrames on shape and column names only, and returns "incomparable" — which the
ladder treats as a pass — for anything else. Tier 5 is therefore a necessary, not
sufficient, reproduction check.

---

## Part 3 — Supplementary Information

Suggested new file: `aiflow_paper/paper/supplementary_information.md`
(plus a `.tex` include if the submission needs one). Numbering continues from the
existing lines-of-code benchmark the paper already promises in Results
§Conciseness, so renumber if that becomes S1.

### Table S1 — The five-tier validation ladder

Both arms are scored on the same five questions; only the mechanism differs.

| Tier | Name | aiflow criterion | scratch criterion |
|---|---|---|---|
| 1 | `syntax` | `ast.parse(source)` succeeds | identical |
| 2 | `constructs` | module-level `wf` is a `core.Workflow` | `main` is callable; no framework import |
| 3 | `executes` | `wf.run()` completes | `main()` returns a `dict` |
| 4 | `plausible` | node labelled as the task asked holds a value in range | dict key holds a value in range |
| 5 | `roundtrip` | `Workflow.load(wf.save())` re-runs to the same result | re-execution in a fresh interpreter gives the same result |

`plausible` deliberately precedes `roundtrip`: it is nearly free, and a
melting-point workflow returning 40,000 K should be repaired before paying for a
second execution. Tiers 2–5 run in an isolated child process with its own process
group and a hard timeout, since generated code may hang, call `sys.exit` or spawn
an MD engine. Execution timeouts are all recorded as `executes_fail` regardless of
the tier actually running.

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
1 & \texttt{syntax}     & \texttt{ast.parse(source)} succeeds        & identical \\
2 & \texttt{constructs} & module-level \texttt{wf} is a \texttt{Workflow} & \texttt{main} callable, no framework import \\
3 & \texttt{executes}   & \texttt{wf.run()} completes                & \texttt{main()} returns a \texttt{dict} \\
4 & \texttt{plausible}  & labelled node's value in range            & dict key's value in range \\
5 & \texttt{roundtrip}  & \texttt{Workflow.load(wf.save())} agrees   & fresh-process re-run agrees \\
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

Prompts and follow-up requests, verbatim as given to the agent:

**1.** *Compute the migration barrier for an interstitial hydrogen atom in fcc
nickel. Use an EAM potential. Report the barrier in electronvolts as
`barrier_eV`.*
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
tiers 1–3 and 5 but not on tier 4 — a new element or a new potential family moves
the physically reasonable window, and inventing a range for it would test the range
rather than the agent. Tasks 4–6 do declare one, including the shifted
copper windows for task 6.

### Table S3 — Aggregate comparison

Six tasks per arm, model `sonnet`, repair budget 3, one run per cell.

| Metric | aiflow | scratch |
|---|---|---|
| **Ladder, first attempt → after repair** | | |
| syntax | 100% → 100% | 83.3% → 83.3% |
| constructs | 83.3% → 100% | 83.3% → 83.3% |
| executes | 66.7% → **100%** | 66.7% → 83.3% |
| plausible | 66.7% → **100%** | 33.3% → 50.0% |
| roundtrip | 50.0% → **100%** | 33.3% → 50.0% |
| reached `complete` | **6/6** | 3/6 |
| **Repair behaviour** | | |
| mean repair cycles | **0.67** | 1.17 |
| max repair cycles used | 2 | 3 |
| mean repair cycles, files written only | **0.67** | 1.40 |
| exhausted the budget | **0** | 2 |
| P(executes \| ≤0 repairs) | **50.0%** | 33.3% |
| P(executes \| ≤1 repair) | **83.3%** | 50.0% |
| P(executes \| ≤2 repairs) | **100%** | 50.0% |
| P(executes \| ≤3 repairs) | **100%** | 83.3% |
| **Artifact shape** | | |
| mean lines of code | **50.8** | 99.0 (118.8 over files written) |
| median lines of code | **43** | 103.5 |
| mean nodes / edges | 10.0 / 12.8 | 3.2 / 0 |
| built a real graph (`composed`) | **6/6** | 0/6 |
| library-node reuse share | **92.5%** (49 reused / 4 new) | n.a. — forbidden by construction |
| **Follow-up edit** | | |
| variants attempted | 6 | 3 |
| variants passing (see Table S2 on tiers scored) | **6/6** | 3/3 |
| mean / median lines edited | 31.0 / **11.5** | 112.7 / 122.0 |
| mean variant turn duration | **52 s** | 230 s |
| **Cost and failure attribution** | | |
| mean wall clock per task | **506 s** | 3,414 s |
| total wall clock | **3,037 s** | 20,486 s |
| total cost | **\$5.95** | \$6.93 |
| agent turns | **69** | 145 |
| output tokens | **86,084** | 208,413 |
| generation turns that hit the wall clock | **0** | 2 |
| failures blamed on the agent | 0 | 2 |
| failures blamed on the harness | 0 | 1 |
| **failures blamed on a library node** | **0** | 0 |

Reading notes. Two rows differ from the harness's own console summary because of
the denominator, not because of a discrepancy: the scratch arm's mean lines of
code is depressed by one task that produced no file at all (over the five files it
did write the mean is 118.8), and its mean repair count is 1.17 over all six tasks
but 1.40 over the five that produced a file — the harness prints the latter. The
`composed` row is 0/6 for scratch by construction, not by failure — it has no
graph to build; it is reported because it certifies the aiflow arm built genuine
graphs (mean 10 nodes, 12.8 edges) rather than one monolithic node wearing a
decorator. Failure attribution walks the traceback deepest-first and returns the
first frame in a benchmark-owned location, skipping third-party frames on purpose;
that no failure in either arm was attributable to a library node is the relevant
negative result.

```latex
\begin{table}[ht]
\centering
\caption{\textbf{Aggregate benchmark comparison.} Six multi-step atomistic tasks
per arm, model \texttt{sonnet}, repair budget 3, one run per cell.}
\label{tab:bench}
\small
\begin{tabular}{lrr}
\toprule
Metric & \aiflow{} & From scratch \\
\midrule
\multicolumn{3}{l}{\emph{Ladder, first attempt $\rightarrow$ after repair}} \\
\quad executes            & 66.7\% $\rightarrow$ \textbf{100\%} & 66.7\% $\rightarrow$ 83.3\% \\
\quad plausible           & 66.7\% $\rightarrow$ \textbf{100\%} & 33.3\% $\rightarrow$ 50.0\% \\
\quad roundtrip           & 50.0\% $\rightarrow$ \textbf{100\%} & 33.3\% $\rightarrow$ 50.0\% \\
\quad reached complete    & \textbf{6/6} & 3/6 \\
\midrule
\multicolumn{3}{l}{\emph{Repair behaviour}} \\
\quad mean repair cycles       & \textbf{0.67} & 1.17 \\
\quad exhausted the budget     & \textbf{0}    & 2 \\
\midrule
\multicolumn{3}{l}{\emph{Artifact shape}} \\
\quad mean lines of code       & \textbf{51}   & 99 \\
\quad mean nodes / edges       & 10.0 / 12.8   & 3.2 / 0 \\
\quad node reuse share         & \textbf{92.5\%} & n.a. \\
\midrule
\multicolumn{3}{l}{\emph{Follow-up edit}} \\
\quad variants passing         & \textbf{6/6}  & 3/3 attempted \\
\quad median lines edited      & \textbf{11.5} & 122.0 \\
\midrule
\multicolumn{3}{l}{\emph{Cost and attribution}} \\
\quad mean wall clock per task & \textbf{506\,s} & 3{,}414\,s \\
\quad total cost               & \textbf{\$5.95} & \$6.93 \\
\quad output tokens            & \textbf{86{,}084} & 208{,}413 \\
\quad blamed on a library node & \textbf{0}    & 0 \\
\bottomrule
\end{tabular}
\end{table}
```

### Table S4 — Per-task results

`stage` is written *first attempt → final*. `repairs` counts harness-driven repair
turns. `edit` is the variant diff size in lines (zero-context unified diff; a
modified line counts twice). Dashes mark tasks that never reached the top tier and
so were never offered a follow-up edit.

**aiflow arm**

| Task | Stage | Repairs | Nodes / edges | Reused / new | LOC | Variant | Edit | Measured | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| H migration barrier, Ni | executes_fail → complete | 1 | 12 / 17 | 9 / 1 | 56 | pass | 13 | 0.175 eV | 315 s | \$1.11 |
| Melting temperature, Al | complete → complete | 0 | 5 / 5 | 5 / 0 | 23 | pass | 10 | 1058.5 K | 1,138 s | \$0.77 |
| GaN(0001) phase diagram | constructs_fail → complete | 2 | 19 / 27 | 16 / 2 | 117 | pass | 50 | 3 phases | 679 s | \$1.25 |
| Vacancy formation, Al | complete → complete | 0 | 12 / 16 | 10 / 0 | 35 | pass | 100 | 0.769 eV | 220 s | \$0.71 |
| Stacking fault energy, Al | roundtrip_fail → complete | 1 | 5 / 5 | 4 / 1 | 51 | pass | 7 | 159.7 mJ m⁻² | 589 s | \$1.55 |
| Elastic constants, Al | complete → complete | 0 | 7 / 7 | 5 / 0 | 23 | pass | 6 | 113.6 / 61.3 / 31.6 GPa | 96 s | \$0.57 |

**from-scratch arm**

| Task | Stage | Repairs | Defs | LOC | Variant | Edit | Measured | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|
| H migration barrier, Ni | complete → complete | 0 | 4 | 115 | pass | 172 | 0.588 eV | 2,074 s | \$2.82 |
| Melting temperature, Al | plausible_fail → **plausible_fail** | 3 (budget exhausted) | 6 | 238 | — | — | 1498.4 K, outside 300–1400 K | 8,796 s | \$1.02 |
| GaN(0001) phase diagram | **no file produced** | 0 | — | 0 | — | — | — | 3,600 s (wall clock) | \$0.00 |
| Vacancy formation, Al | complete → complete | 0 | 4 | 93 | pass | 122 | 0.681 eV | 533 s | \$1.00 |
| Stacking fault energy, Al | plausible_fail → **plausible_fail** | 3 (budget exhausted) | 1 | 34 | — | — | 391.8 mJ m⁻², outside 50–300 | 4,881 s | \$1.40 |
| Elastic constants, Al | executes_fail → complete | 1 | 4 | 114 | pass | 44 | 113.8 / 61.5 / 31.6 GPa | 602 s | \$0.68 |

The three from-scratch failures are informative and distinct: one wrong answer
that repair could not rescue (melting temperature, 1498 K), one wrong answer plus
a wall-clock overrun (stacking fault, 392 mJ m⁻²), and one task on which the agent
never produced a file within 3,600 s (GaN surface phase diagram) — the only
failure in the whole run attributed to the harness rather than to the agent.

### Table S5 — Physical validation across independent implementations

The ladder certifies that a result falls inside a wide window; it never certifies
the number is right. Because the two arms wrote independent implementations of the
same six protocols, agreement between them is a validation signal the pass rate
cannot provide.

| Observable | aiflow | from scratch | Inter-arm agreement | Reference |
|---|---|---|---|---|
| C11 / C12 / C44, fcc Al (GPa) | 113.554 / 61.284 / 31.622 | 113.767 / 61.522 / 31.598 | **0.19 / 0.39 / 0.08%** | ⟨verify⟩ |
| Vacancy formation energy, fcc Al (eV) | 0.769 | 0.681 | 12% | ⟨verify⟩ |
| Intrinsic stacking fault energy, fcc Al (mJ m⁻²) | 159.7 | 391.8 (failed tier 4) | — | ⟨verify⟩ |
| H migration barrier, fcc Ni (eV) | 0.175 | 0.588 | 3.4× | ⟨verify⟩ |
| Melting temperature, fcc Al (K) | 1058.5 | not solved | — | ⟨verify⟩ |
| Stable phases, GaN(0001) | 3 | not solved | — | ⟨verify⟩ |

Two readings should be stated plainly rather than smoothed over.

The elastic constants agree to better than 0.4% between two independently written
implementations, and the aiflow values reproduce to every printed digit across
three separate benchmark runs. That is strong mutual validation and the clearest
evidence in the table that the generated workflows compute the intended quantity.

The H migration barrier differs by a factor of 3.4 (0.175 vs 0.588 eV) while
**both** values sit comfortably inside the accepted 0.1–1.2 eV window and both
tasks scored as passes. This is precisely the designed limitation of a
"not garbage" tier: the two arms almost certainly relaxed different migration
paths or applied different endpoint conventions, and the ladder cannot see the
difference. It should be presented as a bound on what the benchmark measures, not
buried.

> **⟨verify⟩ — action required.** The reference column is intentionally
> unpopulated. Filling it needs literature or potential-specific values for the
> Mishin-potential elastic constants, the Al vacancy formation energy, the Al
> intrinsic stacking fault energy and the Ni–H migration barrier, each with a
> citation. These are domain judgements and are left to the authors rather than
> guessed here. Note also that the reported calphy melting temperature (1058 K)
> sits well above the experimental value for aluminium (933 K); whether that is
> the potential, the finite cell or the protocol should be checked before the
> number appears in print.

---

## Part 4 — Edits required in the paper repo

`paper_draft.md` and `aiflow_nature_cs.tex` mirror each other 1:1 — **every edit
must be made twice.** Both files currently have uncommitted changes.

| # | Location (md / tex) | Current text | Action |
|---|---|---|---|
| 1 | L555–556 / L759 | Fig. 4 legend: "by backend model (*illustrative placeholder data* pending a benchmarked run)" | Delete the parenthetical; relabel by arm (see Part 5) |
| 2 | L518–521 / L702–703 | Methods: "the Fig. 4 success rates are illustrative placeholders pending a live-backend benchmark" | Delete the clause; replace with the Part 2 Methods paragraph |
| 3 | L331–334 / L463–464 | Discussion: "and a live multi-backend benchmark to replace the illustrative agentic success rates of Fig. 4" | Delete. The benchmark now exists; if multi-*model* coverage is still wanted, restate it as that specifically |
| 4 | L294–298 / L421–422 | Results §Conciseness: "a fully quantified lines-of-code benchmark … is provided in Supplementary Information" | Now satisfiable — the SI file must actually be created, and the LoC benchmark it promises is *not* in this document (that is the separate engine-comparison benchmark) |
| 5 | after L232 / L326 | — | Insert the Part 1 Results paragraph |

Word budget: the body is at 3,404 of 3,500. Part 1 adds 152 words; deletions 1–3
remove roughly 60. Net ≈ +90, which lands at ~3,494 — inside the limit but with
essentially no margin. If more room is needed, the Discussion sentence (edit 3) can
absorb a fuller cut.

Two stale paths noticed while checking: the Methods cite
`docs/paper_examples/app1_ml_model_search.py` and `docs/figures/make_figures.py`
in the aiflow repo, but those directories are now empty — the files live in
`aiflow_paper/examples/` and `aiflow_paper/figures/`. Worth fixing in the same
pass.

---

## Part 5 — Fig. 4b

Fig. 4b currently plots "tasks solved versus number of repair cycles, by backend
model" on placeholder data. The measured run covers **one** model, so that framing
cannot be honoured as written. Two options:

1. **Relabel by arm** (no new runs). Plot the P(executes | ≤ k repairs) curve from
   Table S3: aiflow 50 → 83 → 100 → 100%, scratch 33 → 50 → 50 → 83%, for
   k = 0…3. This is the same shape of claim, uses real data, and directly supports
   the Results paragraph.
2. **Keep "by backend model"** — requires re-running the tier with at least
   `haiku` and `opus`. The harness already accepts `--model`, so this is a
   configuration change, not a code change; budget roughly 6 h and \$25 per
   additional model at the observed rates.

Option 1 is recommended for this submission. The generator is
`aiflow_paper/figures/make_figures.py`.

---

## Appendix — deriving every number in this file

```bash
mamba run -n aiflow python - <<'PY'
import pandas as pd
df = pd.read_csv('bench_runs/atomistic_hard_full_2026-08-27/results.csv')
for arm in ['aiflow', 'scratch']:
    s = df[df.arm == arm]
    print('=' * 60); print(arm, f'(n={len(s)})')
    for st in ['syntax', 'constructs', 'executes', 'plausible', 'roundtrip']:
        print(f'  {st:11s} first={100*s[st+"_ok_first"].mean():5.1f}%'
              f'  final={100*s[st+"_ok"].mean():5.1f}%')
    print(f'  complete        {(s.final_stage=="complete").sum()}/{len(s)}')
    print(f'  repairs         mean {s.repair_cycles.mean():.2f} max {s.repair_cycles.max()}')
    print(f'  repair cap hit  {s.hit_repair_cap.sum()}   timed_out {s.timed_out.sum()}')
    print(f'  blamed_on       {s.blamed_on.fillna("-").value_counts().to_dict()}')
    print(f'  loc             mean {s.loc[:,"loc"].mean():.1f} median {s.loc[:,"loc"].median():.1f}')
    print(f'  composed        {s.composed.sum()}/{len(s)}')
    print(f'  nodes/edges     {s.n_nodes.mean():.1f} / {s.n_edges.mean():.1f}')
    reu, new = s.n_reused_nodes.sum(), s.n_new_nodes.sum()
    print(f'  reuse           {reu}/{reu+new} = {100*reu/max(1,reu+new):.1f}%')
    v = s[s.variant_attempted]
    print(f'  variants        {v.variant_ok.sum()}/{len(v)}'
          f'  edit mean {v.variant_diff_loc.mean():.1f} median {v.variant_diff_loc.median():.1f}')
    print(f'  wall clock      total {s.total_seconds.sum():.0f}s mean {s.total_seconds.mean():.0f}s')
    print(f'  cost/turns/out  ${s.cost_usd.sum():.2f} / {s.num_turns.sum()} / {s.total_tokens_out.sum():,}')
    for k in range(4):
        print(f'  P(exec|<={k})    {100*((s.executes_ok)&(s.repair_cycles<=k)).mean():5.1f}%')
PY
```

Protocol constants quoted in Part 2 come from
`pyiron_ai/src/pyiron_ai/workflow_bench.py`: `STAGES`, `ARMS`, `ARM_ARTIFACT`,
`AGENT_TIMEOUT_S = 1800`, `AGENT_BUDGET_USD = 4.0`, `AGENT_TOOLS`,
`MIRROR_EXCLUDE`, `arm_dirs`, `check_plausible`, `count_edit`, `blame_error`, and
the module docstring. Task specs are the `atomistic_hard` entries of `TASK_SPECS`
(~L214–265).
