export type {
  MaintenanceCandidateGroup,
  MaintenanceCandidateRecord
} from '@claude-memory/core'

export { GLOBAL_PROMOTION_MIN_CONFIDENCE } from './operations.js'

export {
  findStaleRecords,
  findGlobalCandidates,
  findLowUsageRecords,
  findLowUsageHighRetrieval,
  findStaleUnusedRecords,
  checkValidity
} from './scans.js'

export {
  markDeprecated,
  checkGlobalPromotion,
  isConfidenceSufficient
} from './operations.js'

export {
  findSimilarClusters,
  findCrossTypeClusters,
  consolidateCluster,
  resolveMergeGroups,
  pickConsolidationFallback,
  llmVerifyConsolidation
} from './consolidation.js'

export {
  runConflictResolution
} from './conflicts.js'
