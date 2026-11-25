import {
  classifyQualityDeprecationCandidate,
  runQualityDeprecationCore,
  systemClock,
  type MaintenanceRunResult,
  type QualityMatch
} from '@claude-memory/core'
import { createLanceDbMemoryStore } from '../../core-adapters.js'
import { DEFAULT_CONFIG, type Config } from '../../types.js'

export { classifyQualityDeprecationCandidate, type QualityMatch }

export async function runQualityDeprecation(
  dryRun: boolean,
  config: Config = DEFAULT_CONFIG
): Promise<MaintenanceRunResult> {
  return runQualityDeprecationCore(dryRun, {
    store: createLanceDbMemoryStore(config),
    clock: systemClock
  })
}
