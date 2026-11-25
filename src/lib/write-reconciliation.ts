import {
  reconcileIncomingRecordCore,
  sanitizeMergedUpdates,
  selectReconcileTarget,
  systemClock,
  type MemoryRecord,
  type NeighborCandidate,
  type WriteReconciliationAction,
  type WriteReconciliationResult
} from '@claude-memory/core'
import { createAnthropicClient } from './anthropic.js'
import { createLocalLlmTransport, createLocalTokenUsageRecorder } from './core-adapters.js'
import { resolveMaintenanceModel } from './settings.js'
import type { Config } from './types.js'

export {
  sanitizeMergedUpdates,
  selectReconcileTarget,
  type NeighborCandidate,
  type WriteReconciliationAction,
  type WriteReconciliationResult
}

/**
 * Reconcile an extracted memory against top semantic neighbors at write time.
 * Returns null if the LLM is unavailable or errors so the caller falls back to
 * threshold-based dedup cleanly.
 */
export async function reconcileIncomingRecord(
  incoming: MemoryRecord,
  neighbors: NeighborCandidate[],
  config: Config,
  options: { sessionId?: string; runId?: string; timeoutMs?: number; model?: string } = {}
): Promise<WriteReconciliationResult | null> {
  const model = options.model ?? resolveMaintenanceModel()
  if (neighbors.length === 0) {
    return {
      action: 'ADD',
      reason: 'no_similar_neighbors',
      model
    }
  }

  return reconcileIncomingRecordCore(incoming, neighbors, {
    llm: createLocalLlmTransport(createAnthropicClient),
    model,
    clock: systemClock,
    tokenUsage: createLocalTokenUsageRecorder(config.lancedb.table),
    sessionId: options.sessionId,
    runId: options.runId,
    timeoutMs: options.timeoutMs
  })
}
