"""Contract suites: a rule stated once, run by every implementation of it.

A protocol with several implementations (every ``ResultStore``, every
assistant host) keeps one contract.  Its suite lives here, as a module of test
functions parametrised by an implementation factory, and each implementation's
own tests run it: core's tests on core's implementations, the database's tests
on the database's.  That way a package's tests never import a package above
them just to check that the package above keeps core's contract.

A suite imports only ``aiflow`` and ``pytest`` (and what the contract's values
need, such as ``numpy``) — nothing from the tests tree (``fixtures``,
``conftest``, other test modules) — so it can later move unchanged into a
shipped ``aiflow.testing`` for the authors of node libraries and backends.  No
``test_*.py`` files live here: pytest collects a suite where it is run.

The pattern: a consumer module does ``from contracts.<suite> import *`` and
defines the implementations (``contracts/result_store.py`` takes a ``STORES``
dict of factories and lists them in its docstring); the suite's
``pytest_generate_tests`` parametrises its tests from the consumer's module.

A suite counts as core in ``tests/unit/test_layout.py`` unless it declares
another layer with a module-level ``LAYER = "<package>"``.
"""
