import {
  runConflictResolutionCore,
  systemClock,
  type ConflictAdjudicationVerdict,
  type ConflictMaintenanceAction,
  type ConflictPair,
  type MaintenanceCandidateGroup
} from '@claude-memory/core'
import {
  createLanceDbMemoryStore,
  createLocalLlmTransport,
  createLocalTokenUsageRecorder
} from '../core-adapters.js'
import { createLogger } from '../logger.js'
import { resolveMaintenanceModel, resolveMaintenanceSettings, type MaintenanceSettings } from '../settings.js'
import { DEFAULT_CONFIG, type Config } from '../types.js'
import { getAnthropicClient } from './prompts.js'

export {
  type ConflictAdjudicationVerdict as ConflictVerdict,
  type ConflictMaintenanceAction,
  type ConflictPair
}

const logger = createLogger('maintenance')

export async function runConflictResolution(
  dryRun: boolean,
  config: Config = DEFAULT_CONFIG,
  settings?: MaintenanceSettings
): Promise<{
  actions: ConflictMaintenanceAction[]
  summary: Record<string, number>
  candidates: MaintenanceCandidateGroup[]
  error?: string
}> {
  const maintenance = resolveMaintenanceSettings(settings)
  return runConflictResolutionCore(dryRun, maintenance, {
    store: createLanceDbMemoryStore(config),
    llm: createLocalLlmTransport(getAnthropicClient),
    model: resolveMaintenanceModel(),
    maxTokens: config.extraction.maxTokens,
    clock: systemClock,
    tokenUsage: createLocalTokenUsageRecorder(config.lancedb.table),
    logger
  })
}
