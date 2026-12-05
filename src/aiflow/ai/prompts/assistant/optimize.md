The workflow passed validation, but the graph layout has {violations}.

Read `{opt_guide}` for the two hard criteria (C1 / C2) and the four fix
strategies (group nodes, context bundles, passthrough ports,
``@as_out_dataclass_node``).  Then fix `workflow.py` in place so that:

- every terminal node (sink, no outgoing edges) exposes exactly ONE output
  port (C1);
- no edge connects nodes more than one topological layer apart (C2).

Do not change what the workflow computes — only its graph structure.  Every
rule from the original prompt still applies.{opt_hint}

Reply with one sentence; the corrected file is the deliverable.
