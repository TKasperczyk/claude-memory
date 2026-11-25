import {
  CROSS_TYPE_PRIORITY,
  consolidateClusterCore,
  findCrossTypeClustersCore,
  findSimilarClustersCore,
  llmVerifyConsolidationCore,
  pickConsolidationFallback,
  resolveMergeGroups,
  systemClock,
  type ConsolidationCluster,
  type ConsolidationClusterMember,
  type ConsolidationMergeGroup,
  type ConsolidationResult,
  type ConsolidationVerificationResult,
  type MemoryRecord
} from '@claude-memory/core'
import {
  createLanceDbMemoryStore,
  createLocalEmbeddingClient,
  createLocalLlmTransport,
  createLocalTokenUsageRecorder
} from '../core-adapters.js'
import { resolveMaintenanceModel, resolveMaintenanceSettings, type MaintenanceSettings } from '../settings.js'
import { DEFAULT_CONFIG, type Config } from '../types.js'
import { getAnthropicClient } from './prompts.js'

export {
  CROSS_TYPE_PRIORITY,
  pickConsolidationFallback,
  resolveMergeGroups,
  type ConsolidationCluster,
  type ConsolidationClusterMember,
  type ConsolidationMergeGroup,
  type ConsolidationResult,
  type ConsolidationVerificationResult
}

export async function findSimilarClusters(
  similarityThreshold: number | undefined = undefined,
  config: Config = DEFAULT_CONFIG,
  settings?: MaintenanceSettings,
  options?: { onScannedSingletons?: (singletons: MemoryRecord[]) => void }
): Promise<ConsolidationCluster[]> {
  return findSimilarClustersCore(createLanceDbMemoryStore(config), resolveMaintenanceSettings(settings), {
    embedder: createLocalEmbeddingClient(config),
    similarityThreshold,
    clock: systemClock,
    onScannedSingletons: options?.onScannedSingletons
  })
}

export async function findCrossTypeClusters(
  similarityThreshold: number | undefined = undefined,
  config: Config = DEFAULT_CONFIG,
  settings?: MaintenanceSettings,
  options?: { onScannedSingletons?: (singletons: MemoryRecord[]) => void }
): Promise<ConsolidationCluster[]> {
  return findCrossTypeClustersCore(createLanceDbMemoryStore(config), resolveMaintenanceSettings(settings), {
    embedder: createLocalEmbeddingClient(config),
    similarityThreshold,
    clock: systemClock,
    onScannedSingletons: options?.onScannedSingletons
  })
}

export async function consolidateCluster(
  cluster: MemoryRecord[],
  config: Config = DEFAULT_CONFIG,
  options: { keeperId?: string; deprecationReasonPrefix?: string } = {}
): Promise<ConsolidationResult | null> {
  return consolidateClusterCore(cluster, createLanceDbMemoryStore(config), {
    ...options,
    clock: systemClock
  })
}

export async function llmVerifyConsolidation(
  cluster: MemoryRecord[],
  config: Config,
  options: { crossType?: boolean } = {}
): Promise<ConsolidationVerificationResult> {
  return llmVerifyConsolidationCore(cluster, createLocalLlmTransport(getAnthropicClient), {
    model: resolveMaintenanceModel(),
    maxTokens: config.extraction.maxTokens,
    crossType: options.crossType,
    clock: systemClock,
    tokenUsage: createLocalTokenUsageRecorder(config.lancedb.table)
  })
}
