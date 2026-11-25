import {
  CONTENT_MAX_LENGTH,
  runEntityOverlapDiscoveryCore,
  systemClock,
  type MaintenanceRunResult,
  type RetrievalSettings
} from '@claude-memory/core'
import { createLanceDbMemoryStore } from '../../core-adapters.js'
import { createLogger } from '../../logger.js'
import { loadSettings } from '../../settings.js'
import { DEFAULT_CONFIG, type Config } from '../../types.js'

const logger = createLogger('maintenance')
const CONTENT_SIZE_MARGIN = 16_000

export async function runEntityOverlapDiscovery(
  dryRun: boolean,
  config: Config = DEFAULT_CONFIG,
  settings: Pick<RetrievalSettings, 'maxRelationsPerRecord'> = loadSettings()
): Promise<MaintenanceRunResult> {
  return runEntityOverlapDiscoveryCore(dryRun, settings, {
    store: createLanceDbMemoryStore(config),
    clock: systemClock,
    maxSerializedBytes: Math.min(CONTENT_MAX_LENGTH, CONTENT_SIZE_MARGIN),
    logger
  })
}
