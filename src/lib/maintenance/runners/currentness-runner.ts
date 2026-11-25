import {
  runCurrentnessCheckCore,
  systemClock,
  type DiscoveryRecord,
  type MaintenanceRunResult,
  type ProgressCallback
} from '@claude-memory/core'
import {
  createLanceDbMemoryStore,
  createLocalEmbeddingClient,
  createLocalLlmTransport,
  createLocalTokenUsageRecorder
} from '../../core-adapters.js'
import { createLogger } from '../../logger.js'
import { resolveMaintenanceModel, resolveMaintenanceSettings, type MaintenanceSettings } from '../../settings.js'
import { DEFAULT_CONFIG, type Config } from '../../types.js'
import {
  cleanupCurrentnessNoChangeVerdicts,
  loadCurrentnessNoChangeVerdict,
  saveCurrentnessNoChangeVerdict
} from '../currentness-verdicts.js'
import { getAnthropicClient } from '../prompts.js'

const logger = createLogger('maintenance')

export async function runCurrentnessCheck(
  dryRun: boolean,
  config: Config = DEFAULT_CONFIG,
  _settings?: MaintenanceSettings,
  onProgress?: ProgressCallback
): Promise<MaintenanceRunResult> {
  const maintenance = resolveMaintenanceSettings(_settings)

  return runCurrentnessCheckCore(
    dryRun,
    maintenance,
    {
      store: createLanceDbMemoryStore(config),
      embedder: createLocalEmbeddingClient(config),
      llm: createLocalLlmTransport(getAnthropicClient),
      model: resolveMaintenanceModel(),
      maxTokens: config.extraction.maxTokens,
      clock: systemClock,
      tokenUsage: createLocalTokenUsageRecorder(config.lancedb.table),
      verdictCache: {
        loadCurrentnessNoChange: (records, options) =>
          Boolean(loadCurrentnessNoChangeVerdict(records as DiscoveryRecord[], {
            collection: config.lancedb.table,
            backoffDays: options.backoffDays,
            deleteInvalid: !options.dryRun
          })),
        saveCurrentnessNoChange: async (records, model, checkedAt) =>
          Boolean(saveCurrentnessNoChangeVerdict(records as DiscoveryRecord[], model, {
            collection: config.lancedb.table,
            now: checkedAt
          })),
        cleanupCurrentnessNoChange: backoffDays =>
          cleanupCurrentnessNoChangeVerdicts({
            collection: config.lancedb.table,
            backoffDays
          })
      },
      logger
    },
    onProgress
  )
}
