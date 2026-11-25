export type { MaintenanceRunResult, ProgressCallback } from '@claude-memory/core'

export {
  runStaleCheck,
  runLowUsageDeprecation,
  runStaleUnusedDeprecation,
  runLowUsageCheck
} from './deprecation-runners.js'

export {
  runQualityDeprecation
} from './quality-deprecation-runner.js'

export {
  runCurrentnessCheck
} from './currentness-runner.js'

export {
  runConsolidation,
  runCrossTypeConsolidation
} from './consolidation-runners.js'

export {
  runGlobalPromotion
} from './promotion-runner.js'

export { runRelationDiscovery } from './relations.js'

export { runEntityOverlapDiscovery } from './entities.js'

export { runWarningSynthesis } from './warning-synthesis-runner.js'

export {
  runStaticDocReconciliation,
  migrateCatchAllScopeRecords,
  type CatchAllScopeMigrationResult
} from './static-doc-runner.js'
