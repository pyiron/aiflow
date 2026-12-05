"""The harnesses shipped with aiflow, one subpackage each.

Each is reached only through its ``aiflow.harnesses`` entry point
(:func:`aiflow.ai.harness.available_harnesses`), never imported by the rest of
``aiflow``, so it can move into a distribution of its own with its directory
and its entry point line.
"""
