You are writing a **plain Python** program. No workflow framework.

TASK
----
{task}

OUTPUT
------
Write exactly ONE file, `solution.py`, in the current working directory.

Hard requirements:
1. It must define a function `main()` that performs the whole computation and
   returns a `dict` mapping result names to numbers.
2. Nothing may execute at import time. Put every computation inside `main()` or
   helpers it calls; module scope is for imports and function definitions only.
   The harness imports the file and calls `main()` itself.
3. Use ONLY plain Python and the installed third-party stack — `numpy`, `scipy`,
   `pandas`, `matplotlib`, `ase`, `lammps`, `phonopy`, `pymatgen`, `sklearn`.
   You must NOT import `aiflow`, `aiflow_nodes` or `core`; doing so
   fails validation. Their sources are not available to you.
4. No `input()`, no network access, no file downloads. LAMMPS potential files are
   on disk under `$CONDA_PREFIX/share/iprpy/potential_LAMMPS/<name>/` (the CSV
   catalogue is `$CONDA_PREFIX/share/iprpy/potentials_lammps.csv`); a cached
   universal machine-learning potential is reachable through
   `tensorpotential.calculator.grace_fm`.
5. It must run headless in under {timeout} seconds, and calling `main()` twice in
   two separate processes must give the same answer — seed anything random.
6. If you need to check an API, search the library sources rather than
   guessing. These are the only directories you can read:
{lib_roots}

Reply with a one-line summary only; the file is the deliverable.
