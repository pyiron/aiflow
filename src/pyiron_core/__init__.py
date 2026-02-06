# Package marker for pyiron_core shim

# Re-export the workflow module for convenient import.
# This allows statements like:
#     import pyiron_core.pyiron_workflow as wf
# to work as expected.
from . import pyiron_workflow as wf

__all__ = ["pyiron_workflow", "wf"]
