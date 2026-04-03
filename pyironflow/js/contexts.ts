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