import {
  runRelationDiscoveryCore,
  type MaintenanceRunResult,
  type RetrievalSettings
} from '@claude-memory/core'
import {
  createLanceDbMemoryStore,
  createLocalRetrievalEventSource
} from '../../core-adapters.js'
import { createLogger } from '../../logger.js'
import { loadSettings } from '../../settings.js'
import { DEFAULT_CONFIG, type Config } from '../../types.js'

const logger = createLogger('maintenance')

export async function runRelationDiscovery(
  dryRun: boolean,
  config: Config = DEFAULT_CONFIG,
  settings: Pick<RetrievalSettings, 'maxRelationsPerRecord'> = loadSettings()
): Promise<MaintenanceRunResult> {
  return runRelationDiscoveryCore(dryRun, settings, {
    store: createLanceDbMemoryStore(config),
    eventSource: createLocalRetrievalEventSource(config.lancedb.table),
    logger
  })
}
