#!/usr/bin/env node
/**
 * Post-session hook launcher - spawns worker as detached process for fast exit.
 *
 * This file also exports the core logic for testing.
 */

import fs, { appendFileSync } from 'fs'
import { spawn } from 'child_process'
import { dirname, join } from 'path'
import { fileURLToPath } from 'url'
import { randomUUID } from 'crypto'
import {
  applyUsageCounters,
  buildUpdates,
  deriveUsageDelta,
  ingestExtractedRecords,
  systemClock,
  type ExtractionFailure,
  type ExtractionTimingStage,
  type InjectedMemoryEntry,
  type MemoryRecord,
  type MemoryWriteHintEvent,
  type PostSessionRecordOutcome,
  type TokenUsage
} from '@claude-memory/core'
import { extractRecords } from '../lib/extract.js'
import { findGitRoot } from '../lib/context.js'
import {
  createLanceDbMemoryStore,
  createLocalEmbeddingClient,
  createLocalLlmTransport,
  createLocalTokenUsageRecorder
} from '../lib/core-adapters.js'
import type { FlushMode } from '../lib/lancedb.js'
import { isProcessEntrypoint } from '../lib/node-runtime.js'
import { resolveAttributionScope } from '../lib/scope-attribution.js'
import { loadSettings, resolveMaintenanceModel } from '../lib/settings.js'
import { findStaticDocOverlap, loadStaticProjectDocs } from '../lib/static-docs.js'
import { parseTranscript, computeIncrementalStartIndex, sliceTranscript, type Transcript } from '../lib/transcript.js'
import { DEFAULT_CONFIG, type Config, type ExtractionHookInput } from '../lib/types.js'
import { canonicalizePath, CLAUDE_MEMORY_ROOT, DEBUG_LOG_FILE } from '../lib/paths.js'
import { loadConfig } from '../lib/config.js'
import { resetSessionInjectionLedger } from '../lib/session-tracking.js'
import { POST_SESSION_WORKER_SCRIPT } from '../lib/runtime-artifacts.js'

export { applyUsageCounters, buildUpdates, deriveUsageDelta, type PostSessionRecordOutcome }

const __filename = fileURLToPath(import.meta.url)
const __dirname = dirname(__filename)

export type PostSessionTimingStage = ExtractionTimingStage

export type PostSessionTimings = Partial<Record<PostSessionTimingStage, number>>

export interface PostSessionDiagnostic {
  level: 'warn'
  stage: 'embedding'
  records?: number
  cause: string
}

export interface PostSessionResult {
  inserted: number
  updated: number
  skipped: number
  failed: number
  supersedesMissing?: number
  records: MemoryRecord[]
  recordOutcomes?: PostSessionRecordOutcome[]
  insertedIds: string[]
  updatedIds: string[]
  transcript?: Transcript
  reason?: 'clear' | 'no_transcript' | 'no_records' | 'too_short' | 'no_new_events' | 'wrong_event'
  tokenUsage?: TokenUsage
  extractionError?: ExtractionFailure
  extractedEventCount?: number
  isIncremental?: boolean
  hasRememberMarker?: boolean
  /** Helpful injected memory IDs rated during the merged extraction LLM call. */
  helpfulMemoryIds?: string[]
  /** True when usefulness rating already ran inside extractRecords (skips duplicate LLM call). */
  usefulnessRatedDuringExtraction?: boolean
  timings?: PostSessionTimings
  diagnostics?: PostSessionDiagnostic[]
}

/**
 * Core post-session hook logic. Exported for testing.
 *
 * Extracts records from transcript and stores them in LanceDB.
 */
export async function handlePostSession(
  input: ExtractionHookInput,
  config: Config = DEFAULT_CONFIG,
  options: {
    flush?: FlushMode
    recordAugmenter?: (record: MemoryRecord, transcript: Transcript) => MemoryRecord
    /** Memories injected during this session - used for dedup/anti-amplification & change detection */
    injectedMemories?: InjectedMemoryEntry[]
    /** Subset of `injectedMemories` IDs still awaiting usefulness rating (defaults to all injectedMemories). */
    rateableMemoryIds?: string[]
    /** Event count from a prior extraction of this session -- enables incremental mode */
    previousExtractionEventCount?: number
    /** How many user turns to overlap for context (default: from settings) */
    contextOverlapTurns?: number
    /** Planned run ID for token-attribution correlation. */
    plannedRunId?: string
    /** Native memory_write calls captured outside the transcript. */
    memoryWriteHints?: MemoryWriteHintEvent[]
  } = {}
): Promise<PostSessionResult> {
  const timings: PostSessionTimings = {}

  // Accept both SessionEnd and PreCompact events
  if (input.hook_event_name !== 'SessionEnd' && input.hook_event_name !== 'PreCompact') {
    return {
      inserted: 0,
      updated: 0,
      skipped: 0,
      failed: 0,
      records: [],
      insertedIds: [],
      updatedIds: [],
      reason: 'wrong_event'
    }
  }

  // Skip extraction if session was cleared (only applies to SessionEnd)
  if (input.hook_event_name === 'SessionEnd' && input.reason === 'clear') {
    return {
      inserted: 0,
      updated: 0,
      skipped: 0,
      failed: 0,
      records: [],
      insertedIds: [],
      updatedIds: [],
      reason: 'clear'
    }
  }

  if (!input.transcript_path || !fs.existsSync(input.transcript_path)) {
    return {
      inserted: 0,
      updated: 0,
      skipped: 0,
      failed: 0,
      records: [],
      insertedIds: [],
      updatedIds: [],
      reason: 'no_transcript'
    }
  }

  const parseStart = Date.now()
  const fullTranscript = await parseTranscript(input.transcript_path)
  timings.parse = Date.now() - parseStart
  if (fullTranscript.parseErrors > 0) {
    console.error(`[claude-memory] Transcript parse warnings: ${fullTranscript.parseErrors}`)
  }

  const totalEventCount = fullTranscript.events.length
  const settings = loadSettings()
  const memoryWriteHints = settings.enableMemoryWriteHints
    ? options.memoryWriteHints?.filter(Boolean) ?? []
    : []
  const hasMemoryWriteHints = memoryWriteHints.length > 0

  // Incremental extraction: skip if no new events since last extraction
  const priorEventCount = options.previousExtractionEventCount
  let isIncremental = false
  let overlapEventCount = 0
  let extractionTranscript = fullTranscript

  if (priorEventCount !== undefined && priorEventCount > 0) {
    if (totalEventCount <= priorEventCount && !hasMemoryWriteHints) {
      return {
        inserted: 0,
        updated: 0,
        skipped: 0,
        failed: 0,
        records: [],
        insertedIds: [],
        updatedIds: [],
        reason: 'no_new_events',
        transcript: fullTranscript,
        extractedEventCount: totalEventCount,
        timings
      }
    }

    const sliceStart = Date.now()
    const overlapTurns = options.contextOverlapTurns ?? settings.extractionContextOverlapTurns
    const extractionBoundary = Math.min(priorEventCount, totalEventCount)
    const startIndex = computeIncrementalStartIndex(fullTranscript.events, extractionBoundary, overlapTurns)
    overlapEventCount = Math.max(0, extractionBoundary - startIndex)
    extractionTranscript = sliceTranscript(fullTranscript, startIndex)
    timings.slice = Date.now() - sliceStart
    isIncremental = true
    console.error(
      `[claude-memory] Incremental extraction: ${Math.max(0, totalEventCount - priorEventCount)} new events` +
      `${hasMemoryWriteHints ? `, ${memoryWriteHints.length} memory_write hint(s)` : ''}, ` +
      `starting from event ${startIndex} (${overlapTurns}-turn overlap)`
    )
  }

  // Use extraction transcript for min-length check so we skip if only overlap, no real new content
  const transcript = extractionTranscript

  // Remember marker is detected during streaming parseTranscript() without reading the entire file into memory.
  const hasRememberMarker = Boolean(fullTranscript.hasRememberMarker)

  // Skip extraction for very short conversations (~4 chars per token)
  // unless user explicitly flagged content with /remember
  if (!hasRememberMarker && !hasMemoryWriteHints) {
    const minChars = settings.extractionMinTokens * 4
    if (minChars > 0) {
      const conversationChars = transcript.messages.reduce((sum, m) => sum + m.text.length, 0)
      if (conversationChars < minChars) {
        return {
          inserted: 0,
          updated: 0,
          skipped: 0,
          failed: 0,
          records: [],
          insertedIds: [],
          updatedIds: [],
          reason: 'too_short',
          transcript: fullTranscript,
          timings
        }
      }
    }
  }

  const gitRoot = findGitRoot(input.cwd)
  const attribution = resolveAttributionScope(input.cwd, gitRoot)
  const projectRoot = attribution.isCatchAll ? undefined : attribution.project
  const staticDocs = loadStaticProjectDocs(projectRoot, input.cwd)
  const llmStart = Date.now()
  const {
    records: extractedRecords,
    helpfulMemoryIds,
    usefulnessRated,
    tokenUsage,
    error
  } = await extractRecords(transcript, {
    sessionId: input.session_id,
    runId: options.plannedRunId,
    cwd: input.cwd,
    project: projectRoot,
    transcriptPath: input.transcript_path,
    injectedMemories: options.injectedMemories,
    rateableMemoryIds: options.rateableMemoryIds,
    rateUsefulness: (options.rateableMemoryIds ?? options.injectedMemories ?? []).length > 0,
    memoryWriteHints,
    staticDocsDigest: staticDocs.digest || undefined,
    isIncremental,
    overlapEventCount,
    maxTranscriptChars: settings.maxTranscriptChars
  }, config)
  timings.llm = Date.now() - llmStart

  // Use fullTranscript for recordAugmenter (e.g. sourceExcerpt matching) -- it has more context
  const records = options.recordAugmenter
    ? extractedRecords.map(record => options.recordAugmenter!(record, fullTranscript))
    : extractedRecords

  if (records.length === 0) {
    return {
      inserted: 0,
      updated: 0,
      skipped: 0,
      failed: 0,
      records: [],
      insertedIds: [],
      updatedIds: [],
      reason: 'no_records',
      transcript: fullTranscript,
      extractedEventCount: totalEventCount,
      isIncremental: isIncremental || undefined,
      hasRememberMarker: hasRememberMarker || undefined,
      ...(usefulnessRated ? { helpfulMemoryIds, usefulnessRatedDuringExtraction: true } : {}),
      tokenUsage,
      extractionError: error,
      timings
    }
  }

  const embedder = createLocalEmbeddingClient(config, { preferBatch: true })

  const flushMode = options.flush ?? 'always'
  const ingestResult = await ingestExtractedRecords(
    {
      records,
      sessionId: input.session_id,
      runId: options.plannedRunId,
      settings: {
        enableWriteReconciliation: settings.enableWriteReconciliation,
        writeReconciliationThreshold: settings.writeReconciliationThreshold,
        extractionDedupThreshold: settings.extractionDedupThreshold,
        maintenanceModel: resolveMaintenanceModel()
      },
      initialTokenUsage: tokenUsage
    },
    {
      store: createLanceDbMemoryStore(config, { flush: flushMode }),
      embedder,
      llm: createLocalLlmTransport(),
      tokenUsage: createLocalTokenUsageRecorder(config.lancedb.table),
      clock: systemClock,
      shouldSkipRecord: (record) => {
        // Tier-0 static doc dedup: skip non-/remember records already verbatim-covered in CLAUDE.md/AGENTS.md.
        if (!hasRememberMarker && staticDocs.entries.length > 0) {
          const staticOverlap = findStaticDocOverlap(record, staticDocs, 0.80, 6)
          if (staticOverlap) {
            console.error(`[claude-memory] Skipped record already covered by Tier-0 doc ${staticOverlap.matchedLabel} (overlap=${staticOverlap.overlapRatio})`)
            return true
          }
        }
        return false
      }
    }
  )

  timings.embed = ingestResult.embedMs
  timings.store = ingestResult.storeMs

  const diagnostics: PostSessionDiagnostic[] = ingestResult.embedError
    ? [{
        level: 'warn',
        stage: 'embedding',
        records: ingestResult.embedTargetCount,
        cause: ingestResult.embedError
      }]
    : []

  return {
    inserted: ingestResult.inserted,
    updated: ingestResult.updated,
    skipped: ingestResult.skipped,
    failed: ingestResult.failed,
    supersedesMissing: ingestResult.supersedesMissing,
    records,
    recordOutcomes: ingestResult.recordOutcomes,
    insertedIds: ingestResult.insertedIds,
    updatedIds: ingestResult.updatedIds,
    transcript: fullTranscript,
    tokenUsage: ingestResult.tokenUsage,
    extractionError: error,
    extractedEventCount: totalEventCount,
    isIncremental: isIncremental || undefined,
    hasRememberMarker: hasRememberMarker || undefined,
    ...(usefulnessRated ? { helpfulMemoryIds, usefulnessRatedDuringExtraction: true } : {}),
    timings,
    diagnostics: diagnostics.length > 0 ? diagnostics : undefined
  }
}

const DEBUG = process.env.CLAUDE_MEMORY_DEBUG === '1'

function debugLog(msg: string): void {
  if (!DEBUG) return
  const ts = new Date().toISOString()
  const line = `[launcher] ${ts} ${msg}\n`
  console.error(line.trim())
  try {
    appendFileSync(DEBUG_LOG_FILE, line)
  } catch {
    // ignore
  }
}

/**
 * Launcher main - spawns worker as detached process and exits immediately.
 *
 * Writes stdin to a temp file and passes the path to the worker.
 * This completely decouples the launcher from data transfer so Claude Code
 * doesn't wait for the stdin fd to close.
 */
function launcherMain(): void {
  const startTime = Date.now()
  debugLog(`START pid=${process.pid}`)

  // Read stdin synchronously (it's small, ~300 bytes)
  let input = ''
  const BUFSIZE = 1024
  const buf = Buffer.alloc(BUFSIZE)
  let bytesRead: number

  try {
    while ((bytesRead = fs.readSync(0, buf, 0, BUFSIZE, null)) > 0) {
      input += buf.toString('utf8', 0, bytesRead)
    }
  } catch (e: unknown) {
    // EOF or error - that's fine
    if ((e as NodeJS.ErrnoException).code !== 'EOF' && (e as NodeJS.ErrnoException).code !== 'EAGAIN') {
      debugLog(`stdin read error: ${e}`)
    }
  }

  debugLog(`Read stdin: ${input.length} bytes in ${Date.now() - startTime}ms`)

  if (!input.trim()) {
    debugLog('Empty input, exiting')
    return
  }

  // Immediately reset the compaction-scoped injection ledger on PreCompact so
  // any prompt submitted right after compaction starts fresh without racing the worker.
  try {
    const parsed = JSON.parse(input) as { hook_event_name?: unknown; session_id?: unknown; cwd?: unknown }
    if (parsed.hook_event_name === 'PreCompact' && typeof parsed.session_id === 'string' && parsed.session_id) {
      const cwd = typeof parsed.cwd === 'string' ? parsed.cwd : ''
      const configRoot = (cwd ? findGitRoot(cwd) : undefined) ?? (cwd ? canonicalizePath(cwd) : process.cwd())
      const config = loadConfig(configRoot)
      resetSessionInjectionLedger(parsed.session_id, config.lancedb.table, {
        embeddingDim: config.embeddings.dimensions
      })
      debugLog(`Reset compaction injection ledger for session=${parsed.session_id}`)
    }
  } catch {
    // Non-fatal: worker will also reset ledger on PreCompact.
  }

  // Write to temp file
  const tempFile = join(CLAUDE_MEMORY_ROOT, `hook-input-${process.pid}-${Date.now()}-${randomUUID()}.json`)
  try {
    fs.mkdirSync(dirname(tempFile), { recursive: true })
    fs.writeFileSync(tempFile, input, { flag: 'wx' })
    debugLog(`Wrote temp file: ${tempFile}`)
  } catch (e) {
    debugLog(`Failed to write temp file: ${e}`)
    return
  }

  const cleanupTempFile = (): void => {
    try {
      fs.unlinkSync(tempFile)
      debugLog(`Cleaned up temp file after spawn failure: ${tempFile}`)
    } catch {
      // ignore
    }
  }

  // Determine worker path
  const workerPath = __filename.endsWith('.ts')
    ? join(__dirname, 'post-session-worker.ts')
    : join(__dirname, POST_SESSION_WORKER_SCRIPT)
  const usesTsWorker = workerPath.endsWith('.ts')

  debugLog(`Spawning worker: ${workerPath}`)

  // Spawn worker with temp file path as argument
  // Stdin/stdout stay ignored; stderr goes to a regular file fd so worker diagnostics survive.
  const command = usesTsWorker ? 'npx' : 'node'
  const args = usesTsWorker ? ['tsx', workerPath, tempFile] : [workerPath, tempFile]
  let stderrFd: number | undefined
  let stderrStdio: 'ignore' | number = 'ignore'

  try {
    fs.mkdirSync(dirname(DEBUG_LOG_FILE), { recursive: true })
    stderrFd = fs.openSync(DEBUG_LOG_FILE, 'a')
    stderrStdio = stderrFd
  } catch (error) {
    debugLog(`Failed to open worker stderr log: ${error}`)
  }

  let child: ReturnType<typeof spawn> | null = null
  try {
    child = spawn(command, args, {
      detached: true,
      stdio: ['ignore', 'ignore', stderrStdio]
    })
  } finally {
    if (stderrFd !== undefined) {
      try {
        fs.closeSync(stderrFd)
      } catch (error) {
        debugLog(`Failed to close parent worker stderr fd: ${error}`)
      }
    }
  }

  if (!child) return

  child.on('error', error => {
    debugLog(`Worker spawn failed: ${error}`)
    console.error('[claude-memory] Failed to spawn post-session worker:', error)
    cleanupTempFile()
    process.exitCode = 2
  })

  debugLog(`Worker spawned pid=${child.pid}, took ${Date.now() - startTime}ms`)

  child.unref()

  debugLog(`EXIT after ${Date.now() - startTime}ms`)
}

// Only run launcher when executed directly (not imported)
if (isProcessEntrypoint(import.meta.url)) {
  try {
    launcherMain()
    process.exitCode = 0
  } catch (error) {
    console.error('[claude-memory] post-session launcher failed:', error)
    process.exitCode = 2
  }
}
