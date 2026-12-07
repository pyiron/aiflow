The program you wrote failed validation at the **{stage}** stage.

What each stage checks, and what usually goes wrong there:
- syntax: the file is not valid Python — it failed `ast.parse`.
- constructs: the file could not be imported, or it defines no callable `main`,
  or it imports a forbidden framework module. Nothing may run at import time — a
  computation at module scope surfaces as an import error here.
- executes: `main()` raised, or it did not return a dict of results. Typical
  causes: a wrong library API, a missing file path, or returning a bare number
  instead of a `{{name: value}}` dict.
- plausible: `main()` returned, but the physical result is outside the range
  any reasonable calculation would give — or the expected key is missing from
  the dict. Check the units, that the calculation converged, and the reference
  energies and the sign.
- roundtrip: `main()` gave a different answer when re-run in a fresh process.
  Typical causes: an unseeded random number generator, reliance on dict/set
  iteration order, a temporary file left behind from the first run, or state
  cached in a module-level global.
- timeout: the program did not finish within the time limit — make it cheaper.

Error
-----
{error}

Fix `solution.py` in place. The same hard requirements still apply — `main()`
must return a dict of results, nothing may run at import time, and `aiflow` /
`aiflow_nodes` remain off limits. Readable library sources:
{lib_roots}

Reply with a one-line summary only; the corrected file is the deliverable.
