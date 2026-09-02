"""Fixture: parses, but fails tier 2 — the import target does not exist."""

from core import Workflow
from pyiron_nodes.math_utils import ThisNodeDoesNotExist

wf = Workflow("bench_bad_import")
wf.nope = ThisNodeDoesNotExist()
