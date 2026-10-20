// src/contexts.ts
// Shared React contexts — imported by both App.tsx and CustomNode.tsx.
// Keeping them here breaks the App ↔ CustomNode circular import.

import { createContext } from "react";
import type { UpdateDataFn, SendCommandFn } from "./types";

export { UpdateDataFn, SendCommandFn };

/**
 * Provides the updateData callback to CustomNode input handles.
 * Set by App.tsx, consumed by InputHandle inside CustomNode.tsx.
 */
export const UpdateDataContext = createContext<UpdateDataFn | null>(null);

/**
 * Provides the sendCommand callback to CustomNode toolbar actions.
 * Set by App.tsx (wrapping <ReactFlow>), consumed by NodeComponent.
 * This replaces useModel() which is not available inside ReactFlow's
 * node renderer context.
 */
export const SendCommandContext = createContext<SendCommandFn | null>(null);

/** Whether a node run is in flight, and which node was run. */
export interface RunState {
  running: boolean;
  /** Label of the node whose Run button started it. */
  node: string | null;
  /**
   * Label of the node executing right now, which is where Stop is offered.
   * Pressing Run on the far end of a chain runs everything upstream of it, and
   * that end node may sit idle for the whole run — so `node` is the wrong place
   * to put the button.  Null between nodes, and before the first status
   * arrives; `node` is the fallback then.
   */
  executing: string | null;
  /**
   * Stop has been requested but the run has not ended yet.  Cancellation is
   * cooperative, so the node already executing runs to completion first — which
   * for one long node can be minutes.  The button says "Stopping…" for that
   * whole window, so a Stop that landed is distinguishable from one that did
   * not.
   */
  stopping: boolean;
}

/**
 * Provides the current run state to CustomNode toolbars.
 * Set by App.tsx from the `run_state` traitlet, consumed by NodeComponent to
 * swap the running node's Run button for Stop and to disable every other Run.
 */
export const RunStateContext = createContext<RunState>({
  running: false,
  node: null,
  executing: null,
  stopping: false,
});