"""The benchmark's tasks: what each asks, how hard it is, and how its answer is judged.

Every task is a :class:`TaskSpec` in :data:`TASK_SPECS`, grouped by tier
(``generic``, ``aiflow_nodes``, ``atomistic``, ``atomistic_hard``);
:data:`TASK_SUITE` is the same as plain prompts.  A task may carry expected ranges for its named results (the
``plausible`` tier) and a follow-up **variant**.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TaskSpec:
    """One benchmark task and how to judge its answer.

    Attributes
    ----------
    prompt :
        The plain-English task, phrased so that both arms can attempt it.  For
        scored tasks the prompt also *names* the result, so the harness knows
        where to look: an aiflow node label, resp. a key of the dict returned by
        the scratch arm's ``main()``.
    expect :
        ``name -> (low, high)`` physical acceptance ranges.  Empty means the task
        is unscored and auto-passes the ``plausible`` tier.  Ranges are wide on
        purpose: they must accept any sane interatomic potential and reject only
        unit errors, unconverged runs and nonsense.  This tier tests "not
        garbage", never accuracy.
    timeout_s :
        Per-task execution limit; ``0`` falls back to the caller's default.
    variant :
        A follow-up change to the finished solution — "now do the same for
        copper", "now for three supercell sizes".  Once a task reaches
        ``complete`` the agent is asked for this one edit and the ladder is run
        again, which measures what a one-shot pass rate cannot: what it costs to
        change your mind.  A graph you rewire should beat a script you rewrite,
        and if it does not, that is worth knowing too.  Empty means no follow-up.
    variant_expect :
        Acceptance ranges for the varied result.  Usually different from
        *expect* — copper does not melt at aluminium's temperature — so an empty
        dict judges the variant on the ``executes``/``roundtrip`` tiers only
        rather than on a range that is knowingly wrong.
    """

    prompt: str
    expect: dict[str, tuple[float, float]] = field(default_factory=dict)
    timeout_s: int = 0
    variant: str = ""
    variant_expect: dict[str, tuple[float, float]] = field(default_factory=dict)


def _t(prompt: str, **kwargs) -> TaskSpec:
    """Terser ``TaskSpec`` constructor, for the table below."""
    return TaskSpec(prompt=prompt, **kwargs)


#: ``tier -> [TaskSpec, …]``.  Tiers are ordered by how much of aiflow they force
#: the agent to understand: plain node composition, then higher-order sweeps and
#: groups, then the atomistic node stack, then real simulation protocols.
TASK_SPECS: dict[str, list[TaskSpec]] = {
    "generic": [
        _t(
            "Sample sin(x) at 50 points between 0 and 2*pi, compute the mean of the "
            "samples, and plot the samples against x."
        ),
        _t(
            "Build a linear ramp of 100 values from -5 to 5, square every value, and "
            "plot the result as a scatter plot."
        ),
        _t(
            "Create an array of the integers from 1 to 20, compute their sum and their "
            "mean, and print both."
        ),
        _t(
            "Generate 200 points between 0 and 4*pi, compute sin(x) and cos(x), and "
            "show both curves in a single plot."
        ),
        _t(
            "Take a linspace of 30 values between 1 and 10, apply a natural logarithm, "
            "and report the mean of the transformed values."
        ),
    ],
    "aiflow_nodes": [
        _t(
            "Sweep a scalar parameter x over the integers 1 to 10, computing x**3 for "
            "each, and collect the results into a pandas DataFrame."
        ),
        _t(
            "Define a group node that shifts a number by an offset and then squares it, "
            "and sweep the input over 10 values, collecting the results in a DataFrame."
        ),
        _t(
            "Sweep the standard deviation of a Gaussian over 8 values, computing the "
            "full width at half maximum for each, collect into a DataFrame and plot "
            "FWHM against the standard deviation."
        ),
        _t(
            "Fit a straight line to a noisy synthetic dataset and report the fitted "
            "slope and intercept."
        ),
        _t(
            "Sweep a damping coefficient over 6 values, computing the decay time of a "
            "damped harmonic oscillator for each, and run the sweep in parallel with a "
            "thread pool executor, collecting results into a DataFrame."
        ),
    ],
    "atomistic": [
        _t(
            "Build a bulk fcc aluminium structure and report its number of atoms and "
            "cell volume."
        ),
        _t(
            "Compute an energy-volume curve for bulk fcc aluminium using the ASE EMT "
            "calculator by scaling the lattice constant over 9 values, and plot energy "
            "against volume."
        ),
        _t(
            "Build a 2x2x2 fcc copper supercell, remove one atom to create a vacancy, "
            "and report the number of atoms before and after."
        ),
        _t(
            "Construct an fcc aluminium (111) surface slab with 4 layers and 10 "
            "angstrom of vacuum, and report the cell dimensions."
        ),
    ],
    # Real simulation protocols.  Every one of these is a multi-step study that a
    # researcher would recognise as a day of work, and every one is scored.
    "atomistic_hard": [
        _t(
            "Compute the migration barrier for an interstitial hydrogen atom in fcc "
            "aluminum. Use an EAM potential. Report the barrier in "
            "electronvolts as `barrier_eV`.",
            expect={"barrier_eV": (0.05, 0.5)},
            timeout_s=900,
            variant="Now compute the same barrier in fcc palladium instead of aluminium, "
            "but this time use the GRACE universal machine-learning potential "
            "instead of EAM. Report it again as `barrier_eV`.",
        ),
        _t(
            "Estimate the melting temperature of aluminium using "
            "an EAM potential. Report "
            "the melting temperature in kelvin as `melting_temperature_K` and the potential used.",
            expect={"melting_temperature_K": (300.0, 1400.0)},
            timeout_s=1800,
            variant="Now do the same for copper instead of aluminium. Report the value "
            "again as `melting_temperature_K`.",
        ),
        _t(
            "Compute and visualize a surface phase diagram for the GaN (0001) surface as a function of "
            "the gallium chemical potential. Use a GRACE universal "
            "machine-learning interatomic potential. Report the number of distinct stable configurations as "
            "`n_stable_phases`.",
            expect={"n_stable_phases": (2, 6)},
            timeout_s=1800,
            variant="Now do the same for AlN",
        ),
        _t(
            "Compute the vacancy formation energy of fcc aluminium with a LAMMPS EAM "
            "potential. Report the value in electronvolts as "
            "`vacancy_formation_energy_eV`.",
            expect={"vacancy_formation_energy_eV": (0.4, 1.1)},
            timeout_s=600,
            variant="Now converge the result with respect to supercell size starting from a "
            "2×2×2 supercell until the vacancy formation energy changes by less than "
            "0.1 meV between consecutive sizes. Report the converged value as "
            "`vacancy_formation_energy_eV` and plot the energy vs supercell size convergence.",
            variant_expect={"vacancy_formation_energy_eV": (0.4, 1.1)},
        ),
        _t(
            "Compute the intrinsic stacking fault energy of fcc aluminium with an "
            "EAM potential. Report the result in "
            "millijoule per square metre as `isf_energy_mJ_per_m2`.",
            expect={"isf_energy_mJ_per_m2": (50.0, 300.0)},
            timeout_s=600,
            variant="Now compute the generalised stacking fault energy curve: evaluate "
            "the GSFE at 21 evenly spaced shift fractions from 0 to 1 along the "
            "[11-2] direction. Report the intrinsic and unstable stacking fault "
            "energy in `mJ_per_m2`.",
            variant_expect={
                "isf_energy_mJ_per_m2": (50.0, 300.0),
                "usf_energy_mJ_per_m2": (40.0, 1800.0),
            },
        ),
        _t(
            "Compute the cubic elastic constants C11, C12 and C44 of fcc aluminium with an "
            "EAM potential. Report them in gigapascal as "
            "`C11_GPa`, `C12_GPa` and `C44_GPa`.",
            expect={
                "C11_GPa": (90.0, 140.0),
                "C12_GPa": (45.0, 85.0),
                "C44_GPa": (20.0, 45.0),
            },
            timeout_s=600,
            variant="Now compute the same three elastic constants for fcc copper as "
            "well. "
            "Report the copper values as `C11_GPa`, `C12_GPa` and `C44_GPa`.",
            variant_expect={
                "C11_GPa": (140.0, 200.0),
                "C12_GPa": (90.0, 160.0),
                "C44_GPa": (55.0, 100.0),
            },
        ),
    ],
}

#: ``tier -> [prompt, …]``.  Derived view, kept because most callers only ever
#: want the prompts.
TASK_SUITE: dict[str, list[str]] = {
    tier: [spec.prompt for spec in specs] for tier, specs in TASK_SPECS.items()
}


def get_tasks(tier: str = "all", limit: int = 0) -> list[str]:
    """Return the prompts for *tier* (``"all"`` concatenates every tier).

    ``limit > 0`` truncates the list — handy for cheap smoke runs.
    """
    if tier == "all":
        tasks = [t for name in TASK_SUITE for t in TASK_SUITE[name]]
    elif tier in TASK_SUITE:
        tasks = list(TASK_SUITE[tier])
    else:
        raise ValueError(
            f"Unknown tier {tier!r}. Use one of {list(TASK_SUITE)} or 'all'."
        )
    return tasks[:limit] if limit and limit > 0 else tasks


def tier_of(task: str) -> str:
    """Reverse-lookup the tier a curated *task* belongs to (``"custom"`` if none)."""
    for name, tasks in TASK_SUITE.items():
        if task in tasks:
            return name
    return "custom"


def spec_of(task: str) -> TaskSpec | None:
    """Return the :class:`TaskSpec` for a curated *task*, or ``None`` if custom."""
    for specs in TASK_SPECS.values():
        for spec in specs:
            if spec.prompt == task:
                return spec
    return None


def expect_of(task: str) -> dict[str, tuple[float, float]]:
    """Acceptance ranges for *task*; empty for unscored or custom tasks."""
    spec = spec_of(task)
    return dict(spec.expect) if spec else {}


def variant_of(task: str) -> tuple[str, dict[str, tuple[float, float]]]:
    """The follow-up edit for *task* and how to judge it; ``("", {})`` if none."""
    spec = spec_of(task)
    if spec is None or not spec.variant:
        return "", {}
    return spec.variant, dict(spec.variant_expect)
