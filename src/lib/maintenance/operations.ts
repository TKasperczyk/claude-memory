import {
  GLOBAL_PROMOTION_MIN_CONFIDENCE,
  WARNING_SYNTHESIS_DEDUP_THRESHOLD,
  checkGlobalPromotionCore,
  isConfidenceSufficient,
  markDeprecatedCore,
  systemClock,
  type GlobalPromotionResult,
  type MemoryRecord,
  type WarningCandidate,
  type WarningSynthesisAction,
  type WarningSynthesisResult
} from '@claude-memory/core'
import {
  createLanceDbMemoryStore,
  createLocalLlmTransport,
  createLocalTokenUsageRecorder
} from '../core-adapters.js'
import { resolveMaintenanceModel } from '../settings.js'
import { DEFAULT_CONFIG, type Config } from '../types.js'
import { getAnthropicClient } from './prompts.js'

export {
  GLOBAL_PROMOTION_MIN_CONFIDENCE,
  WARNING_SYNTHESIS_DEDUP_THRESHOLD,
  isConfidenceSufficient,
  type GlobalPromotionResult,
  type WarningCandidate,
  type WarningSynthesisAction,
  type WarningSynthesisResult
}

export async function markDeprecated(
  id: string,
  config: Config = DEFAULT_CONFIG,
  options: { supersedingRecordId?: string; reason?: string } = {}
): Promise<boolean> {
  return markDeprecatedCore(id, createLanceDbMemoryStore(config), options, systemClock)
}

export async function checkGlobalPromotion(
  record: MemoryRecord,
  config: Config
): Promise<GlobalPromotionResult> {
  return checkGlobalPromotionCore(record, createLocalLlmTransport(getAnthropicClient), {
    model: resolveMaintenanceModel(),
    maxTokens: config.extraction.maxTokens,
    clock: systemClock,
    tokenUsage: createLocalTokenUsageRecorder(config.lancedb.table)
  })
}
