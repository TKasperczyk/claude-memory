#!/usr/bin/env bun
/// <reference path="../packages/proxy-server/src/bun-env.d.ts" />

import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import { connect } from '@lancedb/lancedb'
import {
  CONTENT_MAX_LENGTH,
  DEFAULT_SERVER_EMBEDDING_DIM,
  EXACT_TEXT_MAX_LENGTH,
  SEARCH_TEXT_MAX_LENGTH,
  buildEmbeddingInput,
  buildExactText,
  buildSearchText,
  cosineSimilarity,
  isValidTableName,
  normalizeExactText,
  normalizePortableProject,
  normalizeRecord,
  parseRecordFromRow,
  resolveProject,
  serializeRecord,
  truncateAndNormalizeMrl,
  type EmbeddingClient,
  type MemoryRecord,
  type RecordScope,
  type RecordType
} from '@claude-memory/core'
import type { Database } from 'bun:sqlite'
import {
  DEFAULT_OPENROUTER_EMBEDDING_MODEL,
  createOpenRouterEmbedder
} from '../packages/proxy-server/src/openrouter-embed.js'
import { isProcessEntrypoint } from '../src/lib/node-runtime.js'

const TARGET_EMBEDDING_DIM = DEFAULT_SERVER_EMBEDDING_DIM
const PAGE_SIZE = 1000
export const DEFAULT_REEMBED_BATCH_SIZE = 32
export const DEFAULT_REEMBED_MAX_RETRIES = 4
export const DEFAULT_REEMBED_INITIAL_BACKOFF_MS = 500
export const DEFAULT_REEMBED_MAX_BACKOFF_MS = 16_000
export const DEFAULT_PARITY_SAMPLE_SIZE = 5
export const DEFAULT_PARITY_MIN_COSINE = 0.90
const IMPORT_NAMESPACE_PATTERN = /^[a-zA-Z0-9_-]{1,64}$/

export interface ImportCliArgs {
  sources: string[]
  table: string
  output: string
  dataDir?: string
  namespace?: string
  userHomes: string[]
  dryRun: boolean
  reEmbed: boolean
  verifyParity: boolean
  skipParityCheck: boolean
  help: boolean
}

export interface PreparedImportRow {
  id: string
  record: MemoryRecord
  contentJson: string
  exactText: string
  searchText: string
  project: string
  scope: RecordScope
  embeddingBlob: Uint8Array
  embeddingDim: number
  dedupKey: string
  recency: number
}

export interface VectorParityCheckResult {
  status: 'passed' | 'skipped' | 'unverified' | 're-embedded'
  sampled: number
  minCosine?: number
  meanCosine?: number
  threshold?: number
}

export interface ImportSummary {
  dryRun: boolean
  reEmbed: boolean
  sources: string[]
  table: string
  output: string
  scanned: number
  valid: number
  skippedInvalid: number
  skippedCorruptEmbedding: number
  skippedOversize: number
  dedupedById: number
  dedupedByContent: number
  reEmbedded: number
  parityCheck: VectorParityCheckResult
  existingSkipped: number
  imported: number
  byType: Record<RecordType, number>
  byScope: Record<RecordScope, number>
}

export interface SqliteWriteResult {
  existingSkipped: number
  imported: number
}

export interface ExistingSqliteKeys {
  existingIds: Set<string>
  existingContentKeys: Set<string>
}

export interface ImportRuntime {
  connect: typeof connect
  now: () => number
  logStdout: (message: string) => void
  logStderr: (message: string) => void
  writeToSqlite: (
    resolvedOutput: string,
    rows: PreparedImportRow[],
    targetDim: number,
    nowMs?: number
  ) => Promise<SqliteWriteResult>
  readExistingKeys?: (
    resolvedOutput: string,
    targetDim: number
  ) => Promise<ExistingSqliteKeys>
  sleep?: (ms: number) => Promise<void>
  embedder?: EmbeddingClient
  openRouterApiKey?: string
  reEmbedBatchSize?: number
  reEmbedMaxRetries?: number
  reEmbedInitialBackoffMs?: number
  paritySampleSize?: number
  parityMinCosine?: number
}

export function usageText(): string {
  return `Usage: bun run scripts/import-lancedb-to-sqlite.ts [options]

Migrate one or more local LanceDB memory directories into a per-namespace SQLite DB.

Options:
  --source <dir>       Source LanceDB directory (repeatable)
  --table <name>       LanceDB table name (default: memories)
  --output <path>      Output SQLite .db file path (mutually exclusive with --data-dir/--namespace)
  --data-dir <dir>     Sidecar data directory (used with --namespace -> <data-dir>/<namespace>.db)
  --namespace <ns>     Validated namespace identifier (used with --data-dir)
  --user-home <dir>    Treat <dir>, <dir>/Downloads, and <dir>/Desktop as environment scope (repeatable)
  --re-embed           Re-embed new surviving records incrementally in batches via OpenRouter (${DEFAULT_OPENROUTER_EMBEDDING_MODEL}, ${TARGET_EMBEDDING_DIM}-dim) using OPENROUTER_API_KEY
  --verify-parity      Require sampled cosine parity check against OpenRouter (fails if OPENROUTER_API_KEY is unset or similarity < ${DEFAULT_PARITY_MIN_COSINE.toFixed(2)})
  --skip-parity-check  Explicitly bypass cosine parity verification when copying existing LanceDB vectors without OPENROUTER_API_KEY
  --dry-run            Validate, normalize, and deduplicate without writing SQLite files
  --help, -h           Show this help message

Examples:
  bun run scripts/import-lancedb-to-sqlite.ts \\
    --source /path/to/host-a/lancedb \\
    --source /path/to/host-b/lancedb \\
    --data-dir /var/lib/claude-memory \\
    --namespace personal \\
    --dry-run

  OPENROUTER_API_KEY=... bun run scripts/import-lancedb-to-sqlite.ts \\
    --source /path/to/lancedb \\
    --table memories \\
    --user-home /home/alice \\
    --re-embed \\
    --data-dir /var/lib/claude-memory \\
    --namespace personal`
}

function consumeOptionValue(
  argv: string[],
  index: number,
  flagName: string,
  inlineValue?: string
): { value: string; nextIndex: number } {
  if (inlineValue !== undefined) {
    if (!inlineValue) {
      throw new Error(`${flagName} requires a non-empty value`)
    }
    return { value: inlineValue, nextIndex: index }
  }
  const next = argv[index + 1]
  if (next === undefined || next.startsWith('-')) {
    throw new Error(`${flagName} requires a value`)
  }
  return { value: next, nextIndex: index + 1 }
}

export function parseImportArgs(argv: string[]): ImportCliArgs {
  const sources: string[] = []
  const userHomes: string[] = []
  let table = 'memories'
  let output = ''
  let dataDir = ''
  let namespace = ''
  let dryRun = false
  let reEmbed = false
  let verifyParity = false
  let skipParityCheck = false
  let help = false

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]!
    if (arg === '--') continue
    if (arg === '--help' || arg === '-h') {
      help = true
      continue
    }
    if (arg === '--dry-run') {
      dryRun = true
      continue
    }
    if (arg === '--re-embed') {
      reEmbed = true
      continue
    }
    if (arg === '--verify-parity') {
      verifyParity = true
      continue
    }
    if (arg === '--skip-parity-check') {
      skipParityCheck = true
      continue
    }

    if (arg === '--source' || arg.startsWith('--source=')) {
      const inline = arg.startsWith('--source=') ? arg.slice('--source='.length) : undefined
      const consumed = consumeOptionValue(argv, i, '--source', inline)
      sources.push(consumed.value)
      i = consumed.nextIndex
      continue
    }

    if (arg === '--table' || arg.startsWith('--table=')) {
      const inline = arg.startsWith('--table=') ? arg.slice('--table='.length) : undefined
      const consumed = consumeOptionValue(argv, i, '--table', inline)
      if (!isValidTableName(consumed.value)) {
        throw new Error(`Invalid --table name: "${consumed.value}"`)
      }
      table = consumed.value
      i = consumed.nextIndex
      continue
    }

    if (arg === '--output' || arg.startsWith('--output=')) {
      const inline = arg.startsWith('--output=') ? arg.slice('--output='.length) : undefined
      const consumed = consumeOptionValue(argv, i, '--output', inline)
      output = consumed.value
      i = consumed.nextIndex
      continue
    }

    if (arg === '--data-dir' || arg.startsWith('--data-dir=')) {
      const inline = arg.startsWith('--data-dir=') ? arg.slice('--data-dir='.length) : undefined
      const consumed = consumeOptionValue(argv, i, '--data-dir', inline)
      dataDir = consumed.value
      i = consumed.nextIndex
      continue
    }

    if (arg === '--namespace' || arg.startsWith('--namespace=')) {
      const inline = arg.startsWith('--namespace=') ? arg.slice('--namespace='.length) : undefined
      const consumed = consumeOptionValue(argv, i, '--namespace', inline)
      namespace = consumed.value
      i = consumed.nextIndex
      continue
    }

    if (arg === '--user-home' || arg.startsWith('--user-home=')) {
      const inline = arg.startsWith('--user-home=') ? arg.slice('--user-home='.length) : undefined
      const consumed = consumeOptionValue(argv, i, '--user-home', inline)
      userHomes.push(consumed.value)
      i = consumed.nextIndex
      continue
    }

    throw new Error(`Unknown argument: ${arg}`)
  }

  if (reEmbed && verifyParity) {
    throw new Error('--re-embed cannot be combined with --verify-parity')
  }
  if (verifyParity && skipParityCheck) {
    throw new Error('--verify-parity cannot be combined with --skip-parity-check')
  }

  const hasOutput = output.trim().length > 0
  const hasDataDir = dataDir.trim().length > 0
  const hasNamespace = namespace.trim().length > 0

  if (hasOutput && (hasDataDir || hasNamespace)) {
    throw new Error('--output cannot be combined with --data-dir or --namespace')
  }
  if (hasDataDir !== hasNamespace) {
    throw new Error('--data-dir and --namespace must be provided together')
  }
  if (hasNamespace && (!IMPORT_NAMESPACE_PATTERN.test(namespace) || !isValidTableName(namespace))) {
    throw new Error(
      `Invalid --namespace "${namespace.slice(0, 80)}": must match ${IMPORT_NAMESPACE_PATTERN.source}`
    )
  }

  if (!help) {
    if (sources.length === 0) {
      throw new Error('At least one --source <dir> is required')
    }
    if (!hasOutput && !(hasDataDir && hasNamespace)) {
      throw new Error('Either --output <path> or both --data-dir <dir> and --namespace <ns> are required')
    }
  }

  const effectiveOutput = hasOutput
    ? output
    : hasDataDir && hasNamespace
      ? path.join(dataDir, `${namespace}.db`)
      : ''

  return {
    sources,
    table,
    output: effectiveOutput,
    ...(hasDataDir ? { dataDir } : {}),
    ...(hasNamespace ? { namespace } : {}),
    userHomes,
    dryRun,
    reEmbed,
    verifyParity,
    skipParityCheck,
    help
  }
}

function assertNoSymlinkFile(filePath: string, label: string): void {
  try {
    const stat = fs.lstatSync(filePath)
    if (stat.isSymbolicLink()) {
      throw new Error(`Refusing symlinked ${label}: ${filePath}`)
    }
    if (!stat.isFile()) {
      throw new Error(`${label} exists and is not a regular file: ${filePath}`)
    }
  } catch (error) {
    const err = error as NodeJS.ErrnoException
    if (err.code === 'ENOENT') return
    throw error
  }
}

export function validateOutputPath(rawOutput: string): string {
  if (typeof rawOutput !== 'string' || rawOutput.trim().length === 0) {
    throw new Error('--output must be a non-empty path')
  }
  if (rawOutput.includes('\0')) {
    throw new Error('--output path contains null byte')
  }

  const rawSegments = rawOutput.split(/[\\/]/)
  if (rawSegments.includes('..')) {
    throw new Error(`Refusing --output path with ".." traversal segment: ${rawOutput}`)
  }

  const resolved = path.resolve(rawOutput)
  assertNoSymlinkFile(resolved, '--output file')
  assertNoSymlinkFile(`${resolved}-wal`, '--output WAL file')
  assertNoSymlinkFile(`${resolved}-shm`, '--output SHM file')

  const OS_SYSTEM_SYMLINK_DIRS = new Set(['/tmp', '/var', '/var/tmp'])
  const immediateParent = path.dirname(resolved)
  let cursor = immediateParent
  while (true) {
    try {
      const stat = fs.lstatSync(cursor)
      if (stat.isSymbolicLink()) {
        if (!OS_SYSTEM_SYMLINK_DIRS.has(cursor)) {
          const kind = cursor === immediateParent ? 'parent' : 'ancestor'
          throw new Error(`Refusing symlinked --output ${kind} directory: ${cursor}`)
        }
      } else if (!stat.isDirectory()) {
        throw new Error(`--output parent path is not a directory: ${cursor}`)
      }
    } catch (error) {
      const err = error as NodeJS.ErrnoException
      if (err.code !== 'ENOENT') throw error
    }

    const next = path.dirname(cursor)
    if (next === cursor) break
    cursor = next
  }

  return resolved
}

export function validateSourceDirs(rawSources: string[]): string[] {
  const resolvedSources: string[] = []
  for (const rawSource of rawSources) {
    if (typeof rawSource !== 'string' || rawSource.trim().length === 0) {
      throw new Error('--source must be a non-empty directory path')
    }
    if (rawSource.includes('\0')) {
      throw new Error('--source path contains null byte')
    }
    const resolved = path.resolve(rawSource)
    let stat: fs.Stats
    try {
      stat = fs.statSync(resolved)
    } catch {
      throw new Error(`Source LanceDB directory does not exist: ${resolved}`)
    }
    if (!stat.isDirectory()) {
      throw new Error(`Source path is not a directory: ${resolved}`)
    }
    resolvedSources.push(resolved)
  }
  return resolvedSources
}

function cleanPosixOrWinPath(raw: string): string {
  const normalized = raw.trim().replace(/\\/g, '/').replace(/\/+/g, '/')
  if (normalized.length > 1 && !/^[A-Za-z]:\/$/.test(normalized)) {
    return normalized.replace(/\/+$/, '')
  }
  return normalized
}

function matchesUserHomeCatchAll(rawProject: string, cleanedUserHomes: string[]): boolean {
  if (cleanedUserHomes.length === 0 || !rawProject) return false
  const cleanedProject = cleanPosixOrWinPath(rawProject)
  const isWin = /^[A-Za-z]:\//.test(cleanedProject)
  const projCmp = isWin ? cleanedProject.toLowerCase() : cleanedProject

  for (const home of cleanedUserHomes) {
    const homeCmp = isWin ? home.toLowerCase() : home
    if (
      projCmp === homeCmp
      || projCmp === `${homeCmp}/downloads`
      || projCmp === `${homeCmp}/desktop`
      || projCmp === `${home}/Downloads`
      || projCmp === `${home}/Desktop`
    ) {
      return true
    }
  }
  return false
}

export function normalizeImportedScopeAndProject(
  record: MemoryRecord,
  cleanedUserHomes: string[]
): { scope: RecordScope; project: string } {
  if (record.scope === 'global') {
    return { scope: 'global', project: '' }
  }
  if (record.scope === 'environment') {
    return { scope: 'environment', project: '' }
  }

  const rawProject = (
    (typeof record.project === 'string' && record.project.trim())
    || (resolveProject(record)?.trim() ?? '')
  )

  if (!rawProject) {
    return { scope: 'environment', project: '' }
  }

  if (matchesUserHomeCatchAll(rawProject, cleanedUserHomes)) {
    return { scope: 'environment', project: '' }
  }

  const portable = normalizePortableProject(rawProject)
  return {
    scope: portable.scope,
    project: portable.project
  }
}

function applyScopeAndProject(
  record: MemoryRecord,
  scope: RecordScope,
  project: string
): MemoryRecord {
  const updated = {
    ...record,
    scope,
    project
  } as MemoryRecord

  if ('context' in updated && updated.context && typeof updated.context === 'object') {
    const nextContext = { ...(updated.context as Record<string, unknown>) }
    if (project) {
      nextContext.project = project
    } else if (updated.type === 'procedure') {
      delete nextContext.project
    } else {
      nextContext.project = ''
    }
    ;(updated as unknown as Record<string, unknown>).context = nextContext
  }

  return updated
}

function nonEmptyString(value: unknown): string | undefined {
  if (typeof value !== 'string') return undefined
  const trimmed = value.trim()
  return trimmed.length > 0 ? trimmed : undefined
}

function truncateString(value: string, maxLength: number): string {
  return value.length <= maxLength ? value : value.slice(0, maxLength)
}

function encodeEmbeddingBlob(vec: Float32Array): Uint8Array {
  return new Uint8Array(vec.buffer, vec.byteOffset, vec.byteLength)
}

function decodeEmbeddingBlob(blob: Uint8Array, expectedDim: number): Float32Array {
  const expectedBytes = expectedDim * Float32Array.BYTES_PER_ELEMENT
  if (blob.byteLength !== expectedBytes) {
    throw new Error(
      `Invalid embedding blob byteLength ${blob.byteLength} (expected ${expectedBytes} for dim=${expectedDim})`
    )
  }
  if (blob.byteOffset % Float32Array.BYTES_PER_ELEMENT === 0) {
    return new Float32Array(blob.buffer, blob.byteOffset, expectedDim)
  }
  const aligned = new Uint8Array(expectedBytes)
  aligned.set(blob)
  return new Float32Array(aligned.buffer, 0, expectedDim)
}

function computeDedupKey(record: MemoryRecord, fallbackExactText?: string): string {
  const exact = normalizeExactText(buildExactText(record) || fallbackExactText || '').toLowerCase()
  const extraParts: string[] = [
    record.type,
    record.scope ?? 'project',
    record.project ?? '',
    exact
  ]
  if (record.type === 'command') {
    extraParts.push(record.outcome)
  } else if (record.type === 'error') {
    extraParts.push(record.errorType, normalizeExactText(record.resolution).toLowerCase())
  } else if (record.type === 'warning') {
    extraParts.push(record.severity)
  }
  return crypto.createHash('sha256').update(extraParts.join('\u0000')).digest('hex')
}

function mergeMetrics(winner: PreparedImportRow, loser: PreparedImportRow): PreparedImportRow {
  const mergedRecord: MemoryRecord = {
    ...winner.record,
    successCount: Math.max(winner.record.successCount ?? 0, loser.record.successCount ?? 0),
    failureCount: Math.max(winner.record.failureCount ?? 0, loser.record.failureCount ?? 0),
    retrievalCount: Math.max(winner.record.retrievalCount ?? 0, loser.record.retrievalCount ?? 0),
    usageCount: Math.max(winner.record.usageCount ?? 0, loser.record.usageCount ?? 0),
    lastRetrievedAt: Math.max(winner.record.lastRetrievedAt ?? 0, loser.record.lastRetrievedAt ?? 0),
    lastUsed: Math.max(winner.record.lastUsed ?? 0, loser.record.lastUsed ?? 0)
  }

  // Never resurrect a record deprecated more recently than the winning active copy.
  if (!mergedRecord.deprecated && loser.record.deprecated) {
    const winnerActivity = Math.max(winner.record.timestamp ?? 0, winner.record.lastUsed ?? 0)
    const loserDeprecatedAt = loser.record.deprecatedAt ?? loser.recency
    if (loserDeprecatedAt >= winnerActivity) {
      mergedRecord.deprecated = true
      if (loser.record.deprecatedAt !== undefined) mergedRecord.deprecatedAt = loser.record.deprecatedAt
      if (loser.record.deprecatedReason !== undefined) mergedRecord.deprecatedReason = loser.record.deprecatedReason
      if (loser.record.supersedingRecordId !== undefined) mergedRecord.supersedingRecordId = loser.record.supersedingRecordId
    }
  } else if (mergedRecord.deprecated && loser.record.deprecated) {
    const winnerDepAt = winner.record.deprecatedAt ?? 0
    const loserDepAt = loser.record.deprecatedAt ?? 0
    if (loserDepAt > winnerDepAt) {
      mergedRecord.deprecatedAt = loser.record.deprecatedAt
      if (loser.record.deprecatedReason !== undefined) mergedRecord.deprecatedReason = loser.record.deprecatedReason
      if (loser.record.supersedingRecordId !== undefined) mergedRecord.supersedingRecordId = loser.record.supersedingRecordId
    }
  }

  const contentJson = serializeRecord(mergedRecord)
  if (contentJson.length > CONTENT_MAX_LENGTH) {
    return winner
  }
  return {
    ...winner,
    record: mergedRecord,
    contentJson,
    recency: Math.max(winner.recency, loser.recency)
  }
}

function rowUtilityScore(row: PreparedImportRow): number {
  return (
    (row.record.usageCount ?? 0) * 10
    + (row.record.successCount ?? 0) * 5
    + (row.record.retrievalCount ?? 0)
  )
}

export function prepareRawRow(
  rawRow: Record<string, unknown>,
  cleanedUserHomes: string[],
  nowMs: number,
  targetDim: number = TARGET_EMBEDDING_DIM,
  options: { allowMissingEmbedding?: boolean } = {}
): { ok: true; row: PreparedImportRow } | { ok: false; reason: 'invalid' | 'corrupt_embedding' | 'oversize'; id?: string; detail?: string } {
  const parsed = parseRecordFromRow(rawRow, nowMs)
  if (!parsed) {
    return { ok: false, reason: 'invalid' }
  }

  let embeddingBlob: Uint8Array
  let embeddingDim: number

  if (!parsed.embedding || parsed.embedding.length < targetDim) {
    if (!options.allowMissingEmbedding) {
      return {
        ok: false,
        reason: 'corrupt_embedding',
        id: parsed.id,
        detail: `missing or short embedding (len=${parsed.embedding?.length ?? 0}, required>=${targetDim})`
      }
    }
    embeddingBlob = new Uint8Array(0)
    embeddingDim = 0
  } else {
    try {
      const normalizedVec = truncateAndNormalizeMrl(parsed.embedding, targetDim)
      embeddingBlob = encodeEmbeddingBlob(normalizedVec)
      embeddingDim = targetDim
    } catch (error) {
      if (!options.allowMissingEmbedding) {
        return {
          ok: false,
          reason: 'corrupt_embedding',
          id: parsed.id,
          detail: error instanceof Error ? error.message : String(error)
        }
      }
      embeddingBlob = new Uint8Array(0)
      embeddingDim = 0
    }
  }

  const { scope, project } = normalizeImportedScopeAndProject(parsed, cleanedUserHomes)
  const scopedRecord = applyScopeAndProject(parsed, scope, project)
  const normalized = normalizeRecord(scopedRecord, nowMs)
  normalized.scope = scope
  normalized.project = project

  const contentJson = serializeRecord(normalized)
  if (contentJson.length > CONTENT_MAX_LENGTH) {
    return {
      ok: false,
      reason: 'oversize',
      id: normalized.id,
      detail: `content JSON length ${contentJson.length} exceeds ${CONTENT_MAX_LENGTH}`
    }
  }

  const exactText = truncateString(
    nonEmptyString(rawRow.exact_text) ?? buildExactText(normalized),
    EXACT_TEXT_MAX_LENGTH
  )
  const searchText = truncateString(
    nonEmptyString(rawRow.search_text) ?? (buildSearchText(normalized) || exactText),
    SEARCH_TEXT_MAX_LENGTH
  )

  return {
    ok: true,
    row: {
      id: normalized.id,
      record: normalized,
      contentJson,
      exactText,
      searchText,
      project,
      scope,
      embeddingBlob,
      embeddingDim,
      dedupKey: computeDedupKey(normalized, exactText),
      recency: Math.max(normalized.timestamp ?? 0, normalized.lastUsed ?? 0, normalized.deprecatedAt ?? 0)
    }
  }
}

export function deduplicatePreparedRows(rows: PreparedImportRow[]): {
  survivors: PreparedImportRow[]
  dedupedById: number
  dedupedByContent: number
} {
  const byId = new Map<string, PreparedImportRow>()
  let dedupedById = 0

  for (const row of rows) {
    const existing = byId.get(row.id)
    if (!existing) {
      byId.set(row.id, row)
      continue
    }
    dedupedById += 1
    const keepIncoming = row.recency > existing.recency
      || (row.recency === existing.recency && Boolean(row.record.deprecated) && !existing.record.deprecated)
    const winner = keepIncoming ? row : existing
    const loser = keepIncoming ? existing : row
    byId.set(row.id, mergeMetrics(winner, loser))
  }

  const byContent = new Map<string, PreparedImportRow>()
  let dedupedByContent = 0

  for (const row of byId.values()) {
    const existing = byContent.get(row.dedupKey)
    if (!existing) {
      byContent.set(row.dedupKey, row)
      continue
    }
    dedupedByContent += 1
    const keepIncoming = row.recency > existing.recency
      || (
        row.recency === existing.recency
        && (
          (Boolean(row.record.deprecated) && !existing.record.deprecated)
          || (Boolean(row.record.deprecated) === Boolean(existing.record.deprecated) && rowUtilityScore(row) > rowUtilityScore(existing))
        )
      )
    const winner = keepIncoming ? row : existing
    const loser = keepIncoming ? existing : row
    byContent.set(row.dedupKey, mergeMetrics(winner, loser))
  }

  return {
    survivors: Array.from(byContent.values()),
    dedupedById,
    dedupedByContent
  }
}

export function selectParitySampleRows(
  rows: readonly PreparedImportRow[],
  maxSamples: number = DEFAULT_PARITY_SAMPLE_SIZE,
  targetDim: number = TARGET_EMBEDDING_DIM
): PreparedImportRow[] {
  const expectedBytes = targetDim * Float32Array.BYTES_PER_ELEMENT
  const eligible = rows.filter(row => row.embeddingBlob.byteLength === expectedBytes)
  const count = Math.max(1, Math.trunc(maxSamples))
  if (eligible.length <= count) return eligible.slice()
  if (count === 1) return [eligible[0]!]

  const sampled: PreparedImportRow[] = []
  const seen = new Set<number>()
  for (let i = 0; i < count; i += 1) {
    const idx = Math.floor((i * (eligible.length - 1)) / (count - 1))
    if (!seen.has(idx)) {
      seen.add(idx)
      sampled.push(eligible[idx]!)
    }
  }
  return sampled
}

export function isTransientEmbeddingError(error: unknown): boolean {
  if (!error) return false
  if (typeof error === 'object' && 'status' in error) {
    const status = Number((error as { status?: unknown }).status)
    if (status === 429 || (status >= 500 && status < 600)) {
      return true
    }
    if (status >= 400 && status < 500) {
      return false
    }
  }
  const msg = error instanceof Error ? error.message : String(error)
  if (/\b(?:HTTP\s*)?(?:400|401|403|404|422)\b/i.test(msg)) {
    return false
  }
  if (/API key is not configured|count mismatch|zero-norm|Non-finite|aborted/i.test(msg)) {
    return false
  }
  if (/\b(?:HTTP\s*)?(?:429|5\d{2})\b/i.test(msg)) {
    return true
  }
  return /\b(?:rate limit|too many requests|timed out|timeout|ECONNRESET|ECONNREFUSED|ETIMEDOUT|EAI_AGAIN|socket hang up|fetch failed|network error|temporarily unavailable|overloaded)\b/i.test(msg)
}

function defaultSleep(ms: number): Promise<void> {
  return new Promise(resolve => setTimeout(resolve, ms))
}

async function embedBatchWithRetry(
  embedder: EmbeddingClient,
  inputs: string[],
  options: {
    apiKey?: string
    maxRetries: number
    initialBackoffMs: number
    sleep: (ms: number) => Promise<void>
    logStderr?: (message: string) => void
  }
): Promise<Array<ArrayLike<number>>> {
  const callOptions = options.apiKey ? { apiKey: options.apiKey } : undefined
  let attempt = 0

  while (true) {
    try {
      const vectors = await embedder.embed(inputs, callOptions)
      if (vectors.length !== inputs.length) {
        throw new Error(
          `Re-embed count mismatch: sent ${inputs.length} texts, received ${vectors.length} embeddings`
        )
      }
      return vectors
    } catch (error) {
      if (attempt >= options.maxRetries || !isTransientEmbeddingError(error)) {
        throw error
      }
      const delayMs = Math.min(
        DEFAULT_REEMBED_MAX_BACKOFF_MS,
        Math.max(1, Math.trunc(options.initialBackoffMs * Math.pow(2, attempt)))
      )
      attempt += 1
      options.logStderr?.(
        `[import-lancedb-to-sqlite] Transient embedding failure (retry ${attempt}/${options.maxRetries} in ${delayMs}ms): `
        + `${error instanceof Error ? error.message : String(error)}`
      )
      await options.sleep(delayMs)
    }
  }
}

export async function reEmbedPreparedRows(
  rows: readonly PreparedImportRow[],
  embedder: EmbeddingClient,
  options: {
    targetDim?: number
    batchSize?: number
    apiKey?: string
    maxRetries?: number
    initialBackoffMs?: number
    sleep?: (ms: number) => Promise<void>
    logStderr?: (message: string) => void
    onBatch?: (batch: PreparedImportRow[]) => Promise<void> | void
  } = {}
): Promise<PreparedImportRow[]> {
  if (rows.length === 0) return []
  const targetDim = options.targetDim ?? TARGET_EMBEDDING_DIM
  const batchSize = Math.max(1, Math.trunc(options.batchSize ?? DEFAULT_REEMBED_BATCH_SIZE))
  const maxRetries = Math.max(0, Math.trunc(options.maxRetries ?? DEFAULT_REEMBED_MAX_RETRIES))
  const initialBackoffMs = Math.max(
    1,
    Math.trunc(options.initialBackoffMs ?? DEFAULT_REEMBED_INITIAL_BACKOFF_MS)
  )
  const sleep = options.sleep ?? defaultSleep
  const out: PreparedImportRow[] = []

  for (let start = 0; start < rows.length; start += batchSize) {
    const batch = rows.slice(start, start + batchSize)
    const inputs = batch.map(row => buildEmbeddingInput(row.record, row.exactText, row.contentJson))
    const vectors = await embedBatchWithRetry(embedder, inputs, {
      apiKey: options.apiKey,
      maxRetries,
      initialBackoffMs,
      sleep,
      logStderr: options.logStderr
    })
    const embeddedBatch: PreparedImportRow[] = []
    for (let i = 0; i < batch.length; i += 1) {
      const normalizedVec = truncateAndNormalizeMrl(vectors[i]!, targetDim)
      embeddedBatch.push({
        ...batch[i]!,
        embeddingBlob: encodeEmbeddingBlob(normalizedVec),
        embeddingDim: targetDim
      })
    }
    if (options.onBatch) {
      await options.onBatch(embeddedBatch)
    }
    out.push(...embeddedBatch)
  }

  return out
}

export async function verifyVectorParity(
  rows: readonly PreparedImportRow[],
  embedder: EmbeddingClient,
  options: {
    targetDim?: number
    sampleSize?: number
    minCosine?: number
    apiKey?: string
  } = {}
): Promise<VectorParityCheckResult> {
  const targetDim = options.targetDim ?? TARGET_EMBEDDING_DIM
  const sampleSize = Math.max(1, Math.trunc(options.sampleSize ?? DEFAULT_PARITY_SAMPLE_SIZE))
  const minCosineThreshold = options.minCosine ?? DEFAULT_PARITY_MIN_COSINE

  const sampledRows = selectParitySampleRows(rows, sampleSize, targetDim)
  if (sampledRows.length === 0) {
    return { status: 'skipped', sampled: 0 }
  }

  const inputs = sampledRows.map(row => buildEmbeddingInput(row.record, row.exactText, row.contentJson))
  const callOptions = options.apiKey ? { apiKey: options.apiKey } : undefined
  const freshVectors = await embedder.embed(inputs, callOptions)
  if (freshVectors.length !== sampledRows.length) {
    throw new Error(
      `Parity probe embedding count mismatch: sent ${sampledRows.length} texts, received ${freshVectors.length} embeddings`
    )
  }

  let minCosine = Number.POSITIVE_INFINITY
  let sumCosine = 0
  for (let i = 0; i < sampledRows.length; i += 1) {
    const storedVec = decodeEmbeddingBlob(sampledRows[i]!.embeddingBlob, targetDim)
    const freshVec = truncateAndNormalizeMrl(freshVectors[i]!, targetDim)
    const rawCos = cosineSimilarity(storedVec, freshVec)
    const cos = Number.isFinite(rawCos) ? rawCos : 0
    if (cos < minCosine) minCosine = cos
    sumCosine += cos
  }
  const meanCosine = sumCosine / sampledRows.length

  if (minCosine < minCosineThreshold || meanCosine < minCosineThreshold) {
    throw new Error(
      `Embedding vector parity check failed across ${sampledRows.length} sampled record(s): `
      + `min cosine=${minCosine.toFixed(4)}, mean cosine=${meanCosine.toFixed(4)} `
      + `(threshold=${minCosineThreshold.toFixed(2)}). `
      + `Copied LanceDB vectors do not align with OpenRouter ${DEFAULT_OPENROUTER_EMBEDDING_MODEL} (${targetDim}-dim). `
      + `Re-run with --re-embed to regenerate compatible embeddings, or pass --skip-parity-check to force copying existing vectors.`
    )
  }

  return {
    status: 'passed',
    sampled: sampledRows.length,
    minCosine,
    meanCosine,
    threshold: minCosineThreshold
  }
}

function resolveImportEmbedder(
  runtime: ImportRuntime,
  targetDim: number
): { embedder: EmbeddingClient; apiKey?: string } | null {
  const resolvedApiKey = runtime.openRouterApiKey !== undefined
    ? runtime.openRouterApiKey.trim()
    : (process.env.OPENROUTER_API_KEY ?? '').trim()

  if (runtime.embedder) {
    return {
      embedder: runtime.embedder,
      apiKey: resolvedApiKey || undefined
    }
  }

  if (resolvedApiKey.length > 0) {
    return {
      embedder: createOpenRouterEmbedder({
        dimensions: targetDim,
        defaultApiKey: resolvedApiKey
      }),
      apiKey: resolvedApiKey
    }
  }

  return null
}

function readExistingKeysFromDb(db: Database): ExistingSqliteKeys {
  const existingIds = new Set<string>()
  const existingContentKeys = new Set<string>()
  const existingRows = db
    .query<{
      id: string
      type: string
      scope: string
      project: string
      content_json: string
      exact_text: string
    }, []>('SELECT id, type, scope, project, content_json, exact_text FROM memories')
    .all()

  for (const row of existingRows) {
    existingIds.add(row.id)
    const parsed = parseRecordFromRow({
      id: row.id,
      type: row.type,
      scope: row.scope,
      project: row.project,
      content: row.content_json,
      exact_text: row.exact_text
    })
    if (parsed) {
      existingContentKeys.add(computeDedupKey(parsed, row.exact_text))
    }
  }

  return { existingIds, existingContentKeys }
}

async function defaultReadExistingKeys(
  resolvedOutput: string,
  targetDim: number
): Promise<ExistingSqliteKeys> {
  if (!fs.existsSync(resolvedOutput)) {
    return { existingIds: new Set<string>(), existingContentKeys: new Set<string>() }
  }

  const [
    { Database },
    { initializeNamespaceSchema }
  ] = await Promise.all([
    import('bun:sqlite'),
    import('../packages/proxy-server/src/db.js')
  ])

  const db: Database = new Database(resolvedOutput, { create: false, readwrite: true })
  try {
    initializeNamespaceSchema(db, targetDim)
    return readExistingKeysFromDb(db)
  } finally {
    try {
      db.close(false)
    } catch {
      // ignore close errors
    }
  }
}

async function validateNamespaceIfSupported(rawNamespace: string): Promise<string> {
  try {
    const { validateNamespace } = await import('../packages/proxy-server/src/db.js')
    return validateNamespace(rawNamespace)
  } catch (error) {
    if (error instanceof Error && error.name === 'InvalidNamespaceError') {
      throw error
    }
    if (!IMPORT_NAMESPACE_PATTERN.test(rawNamespace) || !isValidTableName(rawNamespace)) {
      throw new Error(
        `Invalid namespace "${rawNamespace.slice(0, 80)}": must match ${IMPORT_NAMESPACE_PATTERN.source}`
      )
    }
    return rawNamespace
  }
}

async function defaultWriteToSqlite(
  resolvedOutput: string,
  rows: PreparedImportRow[],
  targetDim: number,
  nowMs?: number
): Promise<SqliteWriteResult> {
  const [
    { Database },
    { initializeNamespaceSchema, enforceDbFilePermissions },
    { insertPreparedMemoryBatch }
  ] = await Promise.all([
    import('bun:sqlite'),
    import('../packages/proxy-server/src/db.js'),
    import('../packages/proxy-server/src/sqlite-memory-store.js')
  ])

  const parentDir = path.dirname(resolvedOutput)
  fs.mkdirSync(parentDir, { recursive: true, mode: 0o700 })

  const db: Database = new Database(resolvedOutput, { create: true, readwrite: true })
  let existingSkipped = 0
  let imported = 0

  try {
    initializeNamespaceSchema(db, targetDim)

    const { existingIds, existingContentKeys } = readExistingKeysFromDb(db)

    const toInsert: PreparedImportRow[] = []
    for (const row of rows) {
      if (existingIds.has(row.id) || existingContentKeys.has(row.dedupKey)) {
        existingSkipped += 1
        continue
      }
      existingIds.add(row.id)
      existingContentKeys.add(row.dedupKey)
      toInsert.push(row)
    }

    if (toInsert.length > 0) {
      imported = insertPreparedMemoryBatch(db, toInsert, {
        embeddingDim: targetDim,
        nowMs
      })
    }

    enforceDbFilePermissions(resolvedOutput)
  } finally {
    try {
      db.close(false)
    } catch {
      // ignore close errors
    }
    enforceDbFilePermissions(resolvedOutput)
  }

  return { existingSkipped, imported }
}

const DEFAULT_RUNTIME: ImportRuntime = {
  connect,
  now: () => Date.now(),
  logStdout: (msg) => console.log(msg),
  logStderr: (msg) => console.error(msg),
  writeToSqlite: defaultWriteToSqlite
}

export async function runImport(
  argv: string[] = process.argv.slice(2),
  runtimeOverrides: Partial<ImportRuntime> = {}
): Promise<ImportSummary | null> {
  const runtime: ImportRuntime = { ...DEFAULT_RUNTIME, ...runtimeOverrides }
  const args = parseImportArgs(argv)
  if (args.help) {
    runtime.logStdout(usageText())
    return null
  }

  let rawTargetOutput = args.output
  if (args.dataDir && args.namespace) {
    const validNamespace = await validateNamespaceIfSupported(args.namespace)
    rawTargetOutput = path.join(args.dataDir, `${validNamespace}.db`)
  }

  const resolvedOutput = validateOutputPath(rawTargetOutput)
  const resolvedSources = validateSourceDirs(args.sources)
  const resolvedEmbedder = resolveImportEmbedder(runtime, TARGET_EMBEDDING_DIM)

  if (args.reEmbed && !args.dryRun && !resolvedEmbedder) {
    throw new Error(
      `--re-embed requires OPENROUTER_API_KEY (or an injected embedder) to embed records into ${DEFAULT_OPENROUTER_EMBEDDING_MODEL} (${TARGET_EMBEDDING_DIM}-dim)`
    )
  }
  if (args.verifyParity && !resolvedEmbedder) {
    throw new Error(
      `--verify-parity requires OPENROUTER_API_KEY (or an injected embedder) to check vector alignment against ${DEFAULT_OPENROUTER_EMBEDDING_MODEL} (${TARGET_EMBEDDING_DIM}-dim)`
    )
  }
  if (!args.reEmbed && !args.skipParityCheck && !args.dryRun && !resolvedEmbedder) {
    throw new Error(
      `Refusing to copy unverified local LanceDB vectors without OPENROUTER_API_KEY (or an injected embedder) to verify parity against ${DEFAULT_OPENROUTER_EMBEDDING_MODEL} (${TARGET_EMBEDDING_DIM}-dim). `
      + `Set OPENROUTER_API_KEY, pass --re-embed to regenerate compatible embeddings, or pass --skip-parity-check to explicitly bypass vector parity verification.`
    )
  }

  const cleanedUserHomes = args.userHomes
    .map(cleanPosixOrWinPath)
    .filter(Boolean)

  const nowMs = runtime.now()
  let scanned = 0
  let skippedInvalid = 0
  let skippedCorruptEmbedding = 0
  let skippedOversize = 0
  const prepared: PreparedImportRow[] = []

  for (const sourceDir of resolvedSources) {
    const conn = await runtime.connect(sourceDir)
    try {
      const tables = await conn.tableNames()
      if (!tables.includes(args.table)) {
        throw new Error(`Table "${args.table}" not found in LanceDB directory: ${sourceDir}`)
      }
      const table = await conn.openTable(args.table)
      try {
        const totalRows = await table.countRows()
        if (totalRows === 0) continue

        let offset = 0
        while (true) {
          const batch = await table
            .query()
            .limit(PAGE_SIZE)
            .offset(offset)
            .toArray()
          if (!batch || batch.length === 0) break

          for (const rawRow of batch) {
            scanned += 1
            const res = prepareRawRow(
              rawRow as Record<string, unknown>,
              cleanedUserHomes,
              nowMs,
              TARGET_EMBEDDING_DIM,
              { allowMissingEmbedding: args.reEmbed }
            )
            if (res.ok) {
              prepared.push(res.row)
            } else if (res.reason === 'invalid') {
              skippedInvalid += 1
            } else if (res.reason === 'corrupt_embedding') {
              skippedCorruptEmbedding += 1
              runtime.logStderr(
                `[import-lancedb-to-sqlite] Skipping row id=${res.id ?? 'unknown'}: ${res.detail ?? 'corrupt embedding'}`
              )
            } else {
              skippedOversize += 1
              runtime.logStderr(
                `[import-lancedb-to-sqlite] Skipping row id=${res.id ?? 'unknown'}: ${res.detail ?? 'oversize'}`
              )
            }
          }

          if (batch.length < PAGE_SIZE) break
          offset += batch.length
        }
      } finally {
        table.close()
      }
    } finally {
      conn.close()
    }
  }

  const { survivors, dedupedById, dedupedByContent } = deduplicatePreparedRows(prepared)
  let reEmbedded = 0
  let existingSkipped = 0
  let imported = 0
  let parityCheck: VectorParityCheckResult = { status: 'skipped', sampled: 0 }

  if (args.reEmbed) {
    if (!args.dryRun && resolvedEmbedder) {
      const existingKeys: ExistingSqliteKeys = runtimeOverrides.readExistingKeys
        ? await runtimeOverrides.readExistingKeys(resolvedOutput, TARGET_EMBEDDING_DIM)
        : runtimeOverrides.writeToSqlite === undefined
          ? await defaultReadExistingKeys(resolvedOutput, TARGET_EMBEDDING_DIM)
          : { existingIds: new Set<string>(), existingContentKeys: new Set<string>() }

      const toEmbed: PreparedImportRow[] = []
      for (const row of survivors) {
        if (existingKeys.existingIds.has(row.id) || existingKeys.existingContentKeys.has(row.dedupKey)) {
          existingSkipped += 1
          continue
        }
        existingKeys.existingIds.add(row.id)
        existingKeys.existingContentKeys.add(row.dedupKey)
        toEmbed.push(row)
      }

      if (toEmbed.length > 0) {
        await reEmbedPreparedRows(toEmbed, resolvedEmbedder.embedder, {
          targetDim: TARGET_EMBEDDING_DIM,
          batchSize: runtime.reEmbedBatchSize,
          apiKey: resolvedEmbedder.apiKey,
          maxRetries: runtime.reEmbedMaxRetries,
          initialBackoffMs: runtime.reEmbedInitialBackoffMs,
          sleep: runtime.sleep,
          logStderr: runtime.logStderr,
          onBatch: async (embeddedBatch) => {
            const writeRes = await runtime.writeToSqlite(
              resolvedOutput,
              embeddedBatch,
              TARGET_EMBEDDING_DIM,
              nowMs
            )
            reEmbedded += embeddedBatch.length
            existingSkipped += writeRes.existingSkipped
            imported += writeRes.imported
          }
        })
      } else if (survivors.length === 0) {
        const writeRes = await runtime.writeToSqlite(resolvedOutput, [], TARGET_EMBEDDING_DIM, nowMs)
        existingSkipped += writeRes.existingSkipped
        imported += writeRes.imported
      }
      parityCheck = { status: 're-embedded', sampled: 0 }
    }
  } else if (args.skipParityCheck) {
    parityCheck = { status: 'skipped', sampled: 0 }
  } else if (survivors.length > 0) {
    if (resolvedEmbedder) {
      parityCheck = await verifyVectorParity(survivors, resolvedEmbedder.embedder, {
        targetDim: TARGET_EMBEDDING_DIM,
        sampleSize: runtime.paritySampleSize,
        minCosine: runtime.parityMinCosine,
        apiKey: resolvedEmbedder.apiKey
      })
    } else {
      parityCheck = { status: 'unverified', sampled: 0 }
      runtime.logStderr(
        `[import-lancedb-to-sqlite] WARNING: Dry-run skipped vector parity verification against OpenRouter `
        + `(${DEFAULT_OPENROUTER_EMBEDDING_MODEL}, ${TARGET_EMBEDDING_DIM}-dim) because OPENROUTER_API_KEY is not set. `
        + `Live imports require OPENROUTER_API_KEY, --re-embed, or --skip-parity-check.`
      )
    }
  }

  const byType: Record<RecordType, number> = {
    command: 0,
    error: 0,
    discovery: 0,
    procedure: 0,
    warning: 0
  }
  const byScope: Record<RecordScope, number> = {
    global: 0,
    environment: 0,
    project: 0
  }
  for (const item of survivors) {
    byType[item.record.type] += 1
    byScope[item.scope] += 1
  }

  if (!args.dryRun && !args.reEmbed) {
    const writeRes = await runtime.writeToSqlite(resolvedOutput, survivors, TARGET_EMBEDDING_DIM, nowMs)
    existingSkipped = writeRes.existingSkipped
    imported = writeRes.imported
  }

  const summary: ImportSummary = {
    dryRun: args.dryRun,
    reEmbed: args.reEmbed,
    sources: resolvedSources,
    table: args.table,
    output: resolvedOutput,
    scanned,
    valid: survivors.length,
    skippedInvalid,
    skippedCorruptEmbedding,
    skippedOversize,
    dedupedById,
    dedupedByContent,
    reEmbedded,
    parityCheck,
    existingSkipped,
    imported,
    byType,
    byScope
  }

  runtime.logStdout(JSON.stringify(summary, null, 2))
  return summary
}

export const importLanceDbToSqlite = runImport

if (isProcessEntrypoint(import.meta.url)) {
  runImport().catch((error) => {
    console.error(error instanceof Error ? error.message : String(error))
    process.exitCode = 1
  })
}
