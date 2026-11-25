import {
  createMemoryStatsAccumulator,
  type MemoryStatsSummary
} from '@claude-memory/core'
import { iterateRecords } from './lancedb.js'
import { DEFAULT_CONFIG, type Config } from './types.js'

export async function buildMemoryStats(
  config: Config = DEFAULT_CONFIG
): Promise<MemoryStatsSummary> {
  const acc = createMemoryStatsAccumulator()
  for await (const record of iterateRecords({}, config)) {
    acc.add(record)
  }
  return acc.finish()
}
