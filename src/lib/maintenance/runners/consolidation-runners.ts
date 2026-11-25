import {
  runConsolidationCore,
  runCrossTypeConsolidationCore,
  systemClock,
  type MaintenanceRunResult,
  type MemoryRecord,
  type ProgressCallback
} from '@claude-memory/core'
import {
  createLanceDbMemoryStore,
  createLocalEmbeddingClient,
  createLocalLlmTransport,
  createLocalTokenUsageRecorder
} from '../../core-adapters.js'
import { createLogger } from '../../logger.js'
import { canonicalizePath } from '../../paths.js'
import { resolveMaintenanceModel, resolveMaintenanceSettings, type MaintenanceSettings } from '../../settings.js'
import { DEFAULT_CONFIG, type Config } from '../../types.js'
import {
  cleanupConsolidationNoMergeVerdicts,
  loadConsolidationNoMergeVerdict,
  saveConsolidationNoMergeVerdict
} from '../consolidation-verdicts.js'
import { getAnthropicClient } from '../prompts.js'

const logger = createLogger('maintenance')

function createConsolidationRunnerDeps(config: Config) {
  return {
    store: createLanceDbMemoryStore(config),
    embedder: createLocalEmbeddingClient(config),
    llm: createLocalLlmTransport(getAnthropicClient),
    model: resolveMaintenanceModel(),
    maxTokens: config.extraction.maxTokens,
    clock: systemClock,
    tokenUsage: createLocalTokenUsageRecorder(config.lancedb.table),
    canonicalizePath,
    verdictCache: {
      loadConsolidationNoMerge: (mode: 'same-type' | 'cross-type', records: MemoryRecord[], options: { backoffDays: number; dryRun: boolean }) =>
        loadConsolidationNoMergeVerdict(mode, records, {
          collection: config.lancedb.table,
          backoffDays: options.backoffDays,
          deleteInvalid: !options.dryRun
        }),
      saveConsolidationNoMerge: async (mode: 'same-type' | 'cross-type', records: MemoryRecord[], reason: string, model: string, checkedAt: number) =>
        Boolean(saveConsolidationNoMergeVerdict(mode, records, reason, model, {
          collection: config.lancedb.table,
          now: checkedAt
        })),
      cleanupConsolidationNoMerge: (backoffDays: number) =>
        cleanupConsolidationNoMergeVerdicts({
          collection: config.lancedb.table,
          backoffDays
        })
    },
    logger
  }
}

export async function runConsolidation(
  dryRun: boolean,
  config: Config = DEFAULT_CONFIG,
  settings?: MaintenanceSettings,
  onProgress?: ProgressCallback
): Promise<MaintenanceRunResult> {
  const maintenance = resolveMaintenanceSettings(settings)
  return runConsolidationCore(
    dryRun,
    maintenance,
    createConsolidationRunnerDeps(config),
    onProgress
  )
}

export async function runCrossTypeConsolidation(
  dryRun: boolean,
  config: Config = DEFAULT_CONFIG,
  settings?: MaintenanceSettings,
  onProgress?: ProgressCallback
): Promise<MaintenanceRunResult> {
  const maintenance = resolveMaintenanceSettings(settings)
  return runCrossTypeConsolidationCore(
    dryRun,
    maintenance,
    createConsolidationRunnerDeps(config),
    onProgress
  )
}
