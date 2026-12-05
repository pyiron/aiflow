The workflow failed validation at the **{stage}** stage.

{stage_hint}

Error
-----
{error}

Fix `workflow.py` in place. Every rule still applies — in particular the file
must not run anything at import time, and it must end with a fully wired
module-level `wf`. {repair_hint}Consult `{guide}` for API
questions.
{traceback_hint}
Reply with one sentence; the corrected file is the deliverable.
