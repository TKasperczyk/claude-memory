import {
  runWarningSynthesisRunnerCore,
  systemClock,
  type MaintenanceRunResult
} from '@claude-memory/core'
import {
  createLanceDbMemoryStore,
  createLocalEmbeddingClient,
  createLocalLlmTransport,
  createLocalTokenUsageRecorder,
  nodeIdGenerator
} from '../../core-adapters.js'
import { resolveMaintenanceModel, resolveMaintenanceSettings, type MaintenanceSettings } from '../../settings.js'
import { DEFAULT_CONFIG, type Config } from '../../types.js'
import { getAnthropicClient } from '../prompts.js'

export async function runWarningSynthesis(
  dryRun: boolean,
  config: Config = DEFAULT_CONFIG,
  settings?: MaintenanceSettings
): Promise<MaintenanceRunResult> {
  const maintenance = resolveMaintenanceSettings(settings)
  return runWarningSynthesisRunnerCore(dryRun, maintenance, {
    store: createLanceDbMemoryStore(config),
    llm: createLocalLlmTransport(getAnthropicClient),
    embedder: createLocalEmbeddingClient(config),
    ids: nodeIdGenerator,
    model: resolveMaintenanceModel(),
    maxTokens: config.extraction.maxTokens,
    clock: systemClock,
    tokenUsage: createLocalTokenUsageRecorder(config.lancedb.table)
  })
}
