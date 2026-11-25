import {
  runLowUsageCheckCore,
  runLowUsageDeprecationCore,
  runStaleCheckCore,
  runStaleUnusedDeprecationCore,
  systemClock,
  type MaintenanceRunResult
} from '@claude-memory/core'
import { createLanceDbMemoryStore } from '../../core-adapters.js'
import { resolveMaintenanceSettings, type MaintenanceSettings } from '../../settings.js'
import { DEFAULT_CONFIG, type Config } from '../../types.js'
import { checkValidity } from '../scans.js'

export async function runStaleCheck(
  dryRun: boolean,
  config: Config = DEFAULT_CONFIG,
  settings?: MaintenanceSettings
): Promise<MaintenanceRunResult> {
  const maintenance = resolveMaintenanceSettings(settings)
  return runStaleCheckCore(dryRun, maintenance, {
    store: createLanceDbMemoryStore(config),
    clock: systemClock,
    validityChecker: {
      checkCommandValidity: record => checkValidity(record, maintenance)
    }
  })
}

export async function runLowUsageDeprecation(
  dryRun: boolean,
  config: Config = DEFAULT_CONFIG,
  settings?: MaintenanceSettings
): Promise<MaintenanceRunResult> {
  const maintenance = resolveMaintenanceSettings(settings)
  return runLowUsageDeprecationCore(dryRun, maintenance, {
    store: createLanceDbMemoryStore(config),
    clock: systemClock
  })
}

export async function runStaleUnusedDeprecation(
  dryRun: boolean,
  config: Config = DEFAULT_CONFIG,
  settings?: MaintenanceSettings
): Promise<MaintenanceRunResult> {
  const maintenance = resolveMaintenanceSettings(settings)
  return runStaleUnusedDeprecationCore(dryRun, maintenance, {
    store: createLanceDbMemoryStore(config),
    clock: systemClock
  })
}

export async function runLowUsageCheck(
  dryRun: boolean,
  config: Config = DEFAULT_CONFIG,
  settings?: MaintenanceSettings
): Promise<MaintenanceRunResult> {
  const maintenance = resolveMaintenanceSettings(settings)
  return runLowUsageCheckCore(dryRun, maintenance, {
    store: createLanceDbMemoryStore(config),
    clock: systemClock
  })
}
