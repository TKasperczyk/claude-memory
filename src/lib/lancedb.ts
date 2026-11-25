/**
 * LanceDB operations for Claude Memory.
 *
 * Canonical internal API surface for vector database operations.
 */

export type { MemoryStats } from '@claude-memory/core'

export { escapeFilterValue, buildEmbeddingInput } from '@claude-memory/core'

export { initLanceDB, closeLanceDB, compactTable, ensureFtsIndex, resolveDirectory } from './lancedb-client.js'

export {
  insertRecord,
  updateRecord,
  patchRecordsByIds,
  batchUpdateRecords,
  backfillSearchText,
  incrementRecordCounters,
  incrementRecordsCounters,
  deleteRecord,
  deleteByFilter,
  deleteRecordsByIds,
  resetCollection,
  getRecord,
  resolveMemoryRecord,
  getRecordStats,
  flushCollection,
  queryRecords,
  fetchRecordsByIds,
  iterateRecords,
  countRecords
} from './lancedb-crud.js'
export type {
  BackfillSearchTextResult,
  BatchUpdateFailure,
  BatchUpdateOptions,
  BatchUpdateResult,
  FlushMode,
  MemoryRecordResolution,
  WriteOptions
} from './lancedb-crud.js'

export {
  hybridSearch,
  bm25Search,
  findSimilar,
  vectorSearchSimilar,
  buildFilter,
  buildKeywordFilter,
  escapeLikeValue,
  computeUsageRatio
} from './lancedb-search.js'

export { buildLanceRow } from './lancedb-records.js'
