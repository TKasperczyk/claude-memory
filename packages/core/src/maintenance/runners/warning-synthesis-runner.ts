import type { MaintenanceSettings } from '../../types.js'
import { runWarningSynthesisCore, type RunWarningSynthesisDeps } from '../operations.js'
import { buildErrorResult, buildResult } from './shared.js'
import type { MaintenanceRunResult } from './types.js'

export async function runWarningSynthesisRunnerCore(
  dryRun: boolean,
  maintenance: MaintenanceSettings,
  deps: RunWarningSynthesisDeps
): Promise<MaintenanceRunResult> {
  try {
    const result = await runWarningSynthesisCore(dryRun, maintenance, deps)
    return buildResult(result.actions, result.summary, result.candidates)
  } catch (error) {
    return buildErrorResult([], {}, [], error)
  }
}
