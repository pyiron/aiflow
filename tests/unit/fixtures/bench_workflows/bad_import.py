"""Fixture: parses, but fails tier 2 — the import target does not exist."""

from aiflow.core import ThisNodeDoesNotExist, Workflow

wf = Workflow("bench_bad_import")
wf.nope = ThisNodeDoesNotExist()
