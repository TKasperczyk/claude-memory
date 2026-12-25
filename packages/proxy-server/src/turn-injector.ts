import type { Database } from 'bun:sqlite'
import {
  isPlainObject,
  redactSecrets,
  systemClock,
  type Clock,
  type InjectedMemoryEntry,
  type PortableProject
} from '@claude-memory/core'
import { anthropicWireAdapter } from './anthropic-parser.js'
import { codexWireAdapter } from './codex-parser.js'
import { geminiWireAdapter } from './gemini-parser.js'
import { parseLosslessJson, stringifyWithGeminiTextEdits } from './lossless-json.js'
import {
  createSqliteSessionInjectionRepo,
  type SessionEpochState,
  type SessionInjectionRepo,
  type StoredInjectionRow
} from './sqlite-sessions.js'
import type {
  ParsedAnchor,
  ParsedFailureInfo,
  ParsedPromptInfo,
  ParsedTurnKind,
  ParsedWireRequest,
  PrepareMode,
  WireProvider
} from './wire-types.js'
import {
  makeAnchorLookupKey,
  type AnalyzedWireRequest,
  type WireProviderAdapter
} from './wire-utils.js'

export type {
  AnalyzedWireRequest,
  ParsedAnchor,
  ParsedFailureInfo,
  ParsedPromptInfo,
  ParsedTurnKind,
  ParsedWireRequest,
  PrepareMode,
  SessionEpochState,
  SessionInjectionRepo,
  StoredInjectionRow,
  WireProvider,
  WireProviderAdapter
}

export type TurnKind = ParsedTurnKind
export type TurnAnchor = ParsedAnchor

const WIRE_ADAPTERS: Record<WireProvider, WireProviderAdapter> = {
  anthropic: anthropicWireAdapter,
  openai: codexWireAdapter,
  google: geminiWireAdapter
}

const DEFAULT_INJECTION_REPO: SessionInjectionRepo = createSqliteSessionInjectionRepo()

export interface CompactionEvent {
  sessionId: string
  provider: WireProvider
  previousEpoch: number
  newEpoch: number
  reason: 'explicit' | 'missing_anchors' | 'progress_drop'
  nowMs: number
}

export interface SessionInjectionStoreOptions {
  clock?: Clock
  repo?: SessionInjectionRepo
  minProgressBytesForDrop?: number
  progressDropRatio?: number
}

export interface PrepareTurnParams {
  db: Database
  provider: WireProvider
  path: string
  headers: Record<string, string>
  sessionId?: string | null
  rawBody: string
  mode?: PrepareMode
  nowMs?: number
}

export interface PrepareContext {
  provider: WireProvider
  path: string
  mode: PrepareMode
  sessionId: string
  nowMs: number
  kind: TurnKind
  compactionEpoch: number
  compacted: boolean
  compactionEvent?: CompactionEvent
  isDeltaMode: boolean
  previousResponseId?: string
  eligible: boolean
  invalidJson: boolean
  cwd?: string
  portableProject: PortableProject
  prompt?: ParsedPromptInfo
  failure?: ParsedFailureInfo
  currentAnchor: TurnAnchor | null
  dbAnchor: TurnAnchor | null
  alreadyAnchoredCurrentTurn: boolean
  replayedIds: string[]
  replayedCount: number
  replayedAny: boolean
  /** Distinct memory IDs already injected in `(sessionId, provider, compactionEpoch)`. */
  epochInjectedIds?: string[]
  prunedAnchorCount: number
  progressBytes: number
  itemCount: number
  parsedBody: Record<string, unknown> | null
  stringify: ((val: unknown) => string) | null
  wire: AnalyzedWireRequest | null
  adapter: WireProviderAdapter | null
}

export interface CommitSuppressionOptions {
  enabled: boolean
  windowSize: number
  expectedRetrievalStateVersion?: number
}

export interface CommitInjectionParams {
  db: Database
  ctx: PrepareContext
  userId?: string
  injectedText: string
  memoryIds: string[]
  kind: 'prompt' | 'failure'
  injectedMemories?: InjectedMemoryEntry[]
  suppression?: CommitSuppressionOptions
  signal?: AbortSignal
  nowMs?: number
}

export interface PrepareResult {
  modified: boolean
  body?: string
  injectedCount: number
  injectedIds: string[]
  kind: TurnKind
  compacted?: boolean
}

export interface RecordNoopOrReplayParams {
  db: Database
  ctx: PrepareContext
  nowMs?: number
}

export interface AdvanceCompactionEpochParams {
  sessionId: string
  provider: WireProvider
  now?: number
  expectedEpoch?: number
  cwd?: string
  project?: string
  progressBytes?: number
}

export interface AdvanceCompactionEpochResult {
  previousEpoch: number
  newEpoch: number
}

/**
 * Atomically advance `compaction_epoch` for a `(session_id, provider)` pair,
 * clearing topic suppression (`recently_injected_ids_json`, `previous_prompt_embedding`,
 * `last_prompt_at`), incrementing `retrieval_state_version`, and recording the monotonic
 * epoch in `session_epochs`.
 */
export function advanceCompactionEpochForSession(
  db: Database,
  params: AdvanceCompactionEpochParams,
  repo: SessionInjectionRepo = DEFAULT_INJECTION_REPO
): AdvanceCompactionEpochResult {
  return repo.advanceCompactionEpochTx(db, {
    sessionId: params.sessionId,
    provider: params.provider,
    nowMs: params.now ?? systemClock.now(),
    ...(params.expectedEpoch !== undefined ? { expectedEpoch: params.expectedEpoch } : {}),
    ...(params.cwd !== undefined ? { cwd: params.cwd } : {}),
    ...(params.project !== undefined ? { project: params.project } : {}),
    ...(params.progressBytes !== undefined ? { progressBytes: params.progressBytes } : {})
  })
}

function resolveCurrentAnchor(wire: AnalyzedWireRequest): TurnAnchor | null {
  if (wire.kind === 'prompt' && wire.prompt) {
    return {
      anchorKey: wire.prompt.anchorKey,
      occurrenceIdx: wire.prompt.occurrenceIdx
    }
  }
  if (wire.kind === 'failure' && wire.failure) {
    let occ = 0
    for (const anchor of wire.anchorsInRequest) {
      if (anchor.anchorKey === wire.failure.anchorKey) {
        occ = anchor.occurrenceIdx
      }
    }
    return {
      anchorKey: wire.failure.anchorKey,
      occurrenceIdx: occ
    }
  }
  return null
}

function replayStoredRows(
  adapter: WireProviderAdapter,
  parsedBody: Record<string, unknown>,
  wire: AnalyzedWireRequest,
  storedRows: StoredInjectionRow[]
): { replayedAny: boolean; replayedIdSet: Set<string> } {
  let replayedAny = false
  const replayedIdSet = new Set<string>()
  if (storedRows.length === 0) {
    return { replayedAny, replayedIdSet }
  }

  if (!wire.isDeltaMode) {
    for (const row of storedRows) {
      const edit = adapter.stageAnchor(
        parsedBody,
        {
          anchorKey: row.anchorKey,
          occurrenceIdx: row.occurrenceIdx
        },
        row.injectedText,
        wire.anchorTargets
      )
      if (edit) {
        edit()
        replayedAny = true
        for (const id of row.memoryIds) {
          replayedIdSet.add(id)
        }
      }
    }
    return { replayedAny, replayedIdSet }
  }

  // Delta mode retry replay: only match rows committed for the same previousResponseId.
  const prevRespId = wire.previousResponseId ?? null
  for (const anchor of wire.anchorsInRequest) {
    const matchingDeltaRows = storedRows.filter(
      r => r.anchorKey === anchor.anchorKey && (r.previousResponseId ?? null) === prevRespId
    )
    if (matchingDeltaRows.length === 0) continue
    const matchedRow =
      matchingDeltaRows[anchor.occurrenceIdx]
      ?? matchingDeltaRows[matchingDeltaRows.length - 1]!
    const edit = adapter.stageAnchor(
      parsedBody,
      {
        anchorKey: matchedRow.anchorKey,
        occurrenceIdx: anchor.occurrenceIdx
      },
      matchedRow.injectedText,
      wire.anchorTargets
    )
    if (edit) {
      edit()
      replayedAny = true
      for (const id of matchedRow.memoryIds) {
        replayedIdSet.add(id)
      }
    }
  }

  return { replayedAny, replayedIdSet }
}

export class SessionInjectionStore {
  private readonly clock: Clock
  private readonly repo: SessionInjectionRepo
  private readonly minProgressBytesForDrop: number
  private readonly progressDropRatio: number

  constructor(options: SessionInjectionStoreOptions = {}) {
    this.clock = options.clock ?? systemClock
    this.repo = options.repo ?? DEFAULT_INJECTION_REPO
    this.minProgressBytesForDrop = options.minProgressBytesForDrop ?? 512
    this.progressDropRatio = options.progressDropRatio ?? 0.5
  }

  async prepareTurn(params: PrepareTurnParams): Promise<PrepareContext> {
    const now = params.nowMs ?? this.clock.now()
    const requestedMode: PrepareMode = params.mode ?? 'full'
    const fallbackSessionId = params.sessionId ?? ''
    const baseNoop = (invalidJson: boolean): PrepareContext => ({
      provider: params.provider,
      path: params.path,
      mode: requestedMode,
      sessionId: fallbackSessionId,
      nowMs: now,
      kind: 'noop',
      compactionEpoch: 0,
      compacted: false,
      isDeltaMode: false,
      eligible: false,
      invalidJson,
      portableProject: { scope: 'environment', project: '' },
      currentAnchor: null,
      dbAnchor: null,
      alreadyAnchoredCurrentTurn: false,
      replayedIds: [],
      replayedCount: 0,
      replayedAny: false,
      prunedAnchorCount: 0,
      progressBytes: 0,
      itemCount: 0,
      parsedBody: null,
      stringify: null,
      wire: null,
      adapter: null
    })

    let parsedResult: { value: Record<string, unknown>; stringify: (val: unknown) => string }
    try {
      parsedResult = parseLosslessJson<Record<string, unknown>>(params.rawBody)
      if (params.provider === 'google') {
        parsedResult.stringify = value => stringifyWithGeminiTextEdits(params.rawBody, value)
      }
    } catch {
      return baseNoop(true)
    }

    if (!isPlainObject(parsedResult.value)) {
      return baseNoop(true)
    }

    const parsedBody = parsedResult.value
    const adapter = WIRE_ADAPTERS[params.provider]
    const wire = adapter.analyze({
      path: params.path,
      headers: params.headers,
      body: parsedBody,
      sessionId: params.sessionId
    })

    if (!wire.sessionId) {
      return {
        ...baseNoop(false),
        ...(wire.cwd ? { cwd: wire.cwd } : {}),
        portableProject: wire.portableProject,
        isDeltaMode: wire.isDeltaMode,
        ...(wire.previousResponseId ? { previousResponseId: wire.previousResponseId } : {}),
        progressBytes: wire.progressBytes,
        itemCount: wire.itemCount,
        parsedBody,
        stringify: parsedResult.stringify,
        wire,
        adapter
      }
    }

    const sessionId = wire.sessionId
    const isCompaction = requestedMode === 'compaction' || wire.isCompactionRequest
    const isReplayOnly =
      !isCompaction
      && (requestedMode === 'replay_only' || !wire.eligible || wire.kind === 'noop')

    const epochState = this.repo.readSessionEpochState(params.db, sessionId, params.provider)
    let compactionEpoch = epochState.maxEpoch
    let storedRows = this.repo.loadEpochInjections(
      params.db,
      sessionId,
      params.provider,
      compactionEpoch
    )

    // 1. Explicit compaction: replay matching stored anchors from the pre-compaction epoch
    //    so compaction hits prompt cache and emit compactionEvent for pre-compaction flush,
    //    but do NOT bump compaction_epoch yet! Retried or cancelled compaction requests must
    //    keep replaying all pre-compaction anchors until post-compaction history is observed
    //    or upstream 2xx compaction is reported via /v1/memory/observe (isCompaction: true).
    if (isCompaction) {
      const { replayedAny, replayedIdSet } = replayStoredRows(
        adapter,
        parsedBody,
        wire,
        storedRows
      )
      const replayedIds = Array.from(replayedIdSet)

      const compactionEvent: CompactionEvent = {
        sessionId,
        provider: params.provider,
        previousEpoch: compactionEpoch,
        newEpoch: compactionEpoch,
        reason: 'explicit',
        nowMs: now
      }

      return {
        provider: params.provider,
        path: params.path,
        mode: 'compaction',
        sessionId,
        nowMs: now,
        kind: 'compaction',
        compactionEpoch,
        compacted: false,
        compactionEvent,
        isDeltaMode: wire.isDeltaMode,
        ...(wire.previousResponseId ? { previousResponseId: wire.previousResponseId } : {}),
        eligible: true,
        invalidJson: false,
        ...(wire.cwd ? { cwd: wire.cwd } : {}),
        portableProject: wire.portableProject,
        currentAnchor: null,
        dbAnchor: null,
        alreadyAnchoredCurrentTurn: false,
        replayedIds,
        replayedCount: replayedIds.length,
        replayedAny,
        prunedAnchorCount: 0,
        progressBytes: wire.progressBytes,
        itemCount: wire.itemCount,
        parsedBody,
        stringify: parsedResult.stringify,
        wire,
        adapter
      }
    }

    // 2. Replay-only mode (or non-main/non-streaming/no-tools/subagent wire):
    //    replay any matching stored anchors byte-for-byte with ZERO DB writes,
    //    ZERO anchor pruning, and ZERO epoch mutations.
    if (isReplayOnly) {
      const { replayedAny, replayedIdSet } = replayStoredRows(
        adapter,
        parsedBody,
        wire,
        storedRows
      )
      const replayedIds = Array.from(replayedIdSet)

      return {
        provider: params.provider,
        path: params.path,
        mode: 'replay_only',
        sessionId,
        nowMs: now,
        kind: replayedAny ? 'replay' : 'noop',
        compactionEpoch,
        compacted: false,
        isDeltaMode: wire.isDeltaMode,
        ...(wire.previousResponseId ? { previousResponseId: wire.previousResponseId } : {}),
        eligible: false,
        invalidJson: false,
        ...(wire.cwd ? { cwd: wire.cwd } : {}),
        portableProject: wire.portableProject,
        currentAnchor: null,
        dbAnchor: null,
        alreadyAnchoredCurrentTurn: false,
        replayedIds,
        replayedCount: replayedIds.length,
        replayedAny,
        prunedAnchorCount: 0,
        progressBytes: wire.progressBytes,
        itemCount: wire.itemCount,
        parsedBody,
        stringify: parsedResult.stringify,
        wire,
        adapter
      }
    }

    // 3. Full mode: reconcile stored anchors (partial prune vs full compaction),
    //    replay intact anchors, and allow fresh retrieval on the current turn.
    let compacted = false
    let compactionEvent: CompactionEvent | undefined
    let prunedAnchorCount = 0

    const currentAnchor = resolveCurrentAnchor(wire)

    let presentRows: StoredInjectionRow[] = storedRows
    let missingRows: StoredInjectionRow[] = []
    if (!wire.isDeltaMode && storedRows.length > 0) {
      const requestAnchorSet = new Set(
        wire.anchorsInRequest.map(a => makeAnchorLookupKey(a.anchorKey, a.occurrenceIdx))
      )
      presentRows = []
      missingRows = []
      for (const row of storedRows) {
        if (requestAnchorSet.has(makeAnchorLookupKey(row.anchorKey, row.occurrenceIdx))) {
          presentRows.push(row)
        } else {
          missingRows.push(row)
        }
      }
      if (wire.isRetainedTailContinuation && presentRows.length > 0 && missingRows.length > 0) {
        // Head compaction renumbers surviving duplicate-prompt occurrenceIdx from 0;
        // drop ambiguous duplicate keys rather than replaying an earlier occurrence's memory.
        const missingKeys = new Set(missingRows.map(r => r.anchorKey))
        const safePresent: StoredInjectionRow[] = []
        for (const row of presentRows) {
          if (missingKeys.has(row.anchorKey)) {
            missingRows.push(row)
          } else {
            safePresent.push(row)
          }
        }
        presentRows = safePresent
      }
    }

    const hasMissingStoredAnchors = missingRows.length > 0
    // Gemini's marker stays in the prefix for the entire compacted epoch.
    // Surviving scoped anchors identify a rewind within that same prefix.
    const explicitPostCompaction = Boolean(wire.isPostCompaction)
      && (wire.provider !== 'google' || presentRows.length === 0)

    // Bump for explicit post-compaction header ONLY when stored anchors are actually missing
    // (never during tool-loop or follow-up turns whose anchors are still intact).
    const shouldBumpForExplicitPostCompaction =
      explicitPostCompaction && hasMissingStoredAnchors

    let allAnchorsLost = false
    let progressDropped = false

    if (!wire.isDeltaMode) {
      if (storedRows.length > 0) {
        if (!explicitPostCompaction && missingRows.length > 0 && presentRows.length > 0) {
          // Partial anchor loss (user rewind / edit): prune ONLY the missing anchors
          // and keep replaying all remaining intact anchors without bumping epoch!
          const presentKeys = new Set(presentRows.map(r => r.anchorKey))
          const solelyMissingKeys = Array.from(
            new Set(
              missingRows
                .map(r => r.anchorKey)
                .filter(key => !presentKeys.has(key))
            )
          )
          const collidingMissing = missingRows
            .filter(r => presentKeys.has(r.anchorKey))
            .map(r => ({ anchorKey: r.anchorKey, occurrenceIdx: r.occurrenceIdx }))

          if (solelyMissingKeys.length > 0) {
            prunedAnchorCount += this.repo.pruneInjectionsByKeys(
              params.db,
              sessionId,
              params.provider,
              compactionEpoch,
              solelyMissingKeys
            )
          }
          if (collidingMissing.length > 0) {
            prunedAnchorCount += this.repo.pruneInjectionsByAnchors(
              params.db,
              sessionId,
              params.provider,
              compactionEpoch,
              collidingMissing
            )
          }
          storedRows = presentRows
        } else if (missingRows.length > 0 && presentRows.length === 0) {
          // ALL stored anchors disappeared -> full compaction!
          allAnchorsLost = true
        }
      } else {
        const prevBytes = epochState.lastProgressBytes ?? 0
        progressDropped =
          prevBytes >= this.minProgressBytesForDrop
          && wire.progressBytes < prevBytes * this.progressDropRatio
      }
    }

    if (shouldBumpForExplicitPostCompaction || allAnchorsLost || progressDropped) {
      const { previousEpoch, newEpoch } = this.repo.advanceCompactionEpochTx(params.db, {
        sessionId,
        provider: params.provider,
        nowMs: now,
        ...(wire.cwd ? { cwd: wire.cwd } : {}),
        ...(wire.portableProject.project ? { project: wire.portableProject.project } : {}),
        progressBytes: wire.progressBytes
      })
      compactionEvent = {
        sessionId,
        provider: params.provider,
        previousEpoch,
        newEpoch,
        reason: shouldBumpForExplicitPostCompaction || (explicitPostCompaction && progressDropped)
          ? 'explicit'
          : allAnchorsLost
            ? 'missing_anchors'
            : 'progress_drop',
        nowMs: now
      }
      compacted = true
      compactionEpoch = newEpoch
      storedRows = []
    }

    let replayedAny = false
    const replayedIdSet = new Set<string>()
    if (!wire.isDeltaMode && storedRows.length > 0) {
      const replayed = replayStoredRows(adapter, parsedBody, wire, storedRows)
      replayedAny = replayed.replayedAny
      for (const id of replayed.replayedIdSet) {
        replayedIdSet.add(id)
      }
    }

    let alreadyAnchoredCurrentTurn = false
    let dbAnchor: TurnAnchor | null = currentAnchor

    if (currentAnchor !== null) {
      if (wire.isDeltaMode) {
        const prevRespId = wire.previousResponseId ?? null
        const matchingDeltaRows = storedRows.filter(
          r => r.anchorKey === currentAnchor.anchorKey && (r.previousResponseId ?? null) === prevRespId
        )
        if (matchingDeltaRows.length > 0) {
          const matchedRow =
            matchingDeltaRows[currentAnchor.occurrenceIdx]
            ?? matchingDeltaRows[matchingDeltaRows.length - 1]!
          const edit = adapter.stageAnchor(
            parsedBody,
            {
              anchorKey: matchedRow.anchorKey,
              occurrenceIdx: currentAnchor.occurrenceIdx
            },
            matchedRow.injectedText,
            wire.anchorTargets
          )
          if (edit) {
            edit()
            replayedAny = true
            for (const id of matchedRow.memoryIds) {
              replayedIdSet.add(id)
            }
          }
          alreadyAnchoredCurrentTurn = true
          dbAnchor = {
            ...currentAnchor,
            occurrenceIdx: matchedRow.occurrenceIdx
          }
        } else {
          const maxExistingOcc = storedRows
            .filter(r => r.anchorKey === currentAnchor.anchorKey)
            .reduce((max, r) => Math.max(max, r.occurrenceIdx), -1)
          dbAnchor = {
            ...currentAnchor,
            occurrenceIdx: maxExistingOcc + 1 + currentAnchor.occurrenceIdx
          }
        }
      } else {
        alreadyAnchoredCurrentTurn = storedRows.some(
          r =>
            r.anchorKey === currentAnchor.anchorKey
            && r.occurrenceIdx === currentAnchor.occurrenceIdx
        )
      }
    }

    const effectiveKind: TurnKind = alreadyAnchoredCurrentTurn ? 'replay' : wire.kind
    const replayedIds = Array.from(replayedIdSet)
    const epochInjectedIds = Array.from(new Set(storedRows.flatMap(r => r.memoryIds)))

    return {
      provider: params.provider,
      path: params.path,
      mode: 'full',
      sessionId,
      nowMs: now,
      kind: effectiveKind,
      compactionEpoch,
      compacted,
      ...(compactionEvent ? { compactionEvent } : {}),
      isDeltaMode: wire.isDeltaMode,
      ...(wire.previousResponseId ? { previousResponseId: wire.previousResponseId } : {}),
      eligible: true,
      invalidJson: false,
      ...(wire.cwd ? { cwd: wire.cwd } : {}),
      portableProject: wire.portableProject,
      ...(wire.prompt ? { prompt: wire.prompt } : {}),
      ...(wire.failure ? { failure: wire.failure } : {}),
      currentAnchor,
      dbAnchor,
      alreadyAnchoredCurrentTurn,
      replayedIds,
      replayedCount: replayedIds.length,
      replayedAny,
      epochInjectedIds,
      prunedAnchorCount,
      progressBytes: wire.progressBytes,
      itemCount: wire.itemCount,
      parsedBody,
      stringify: parsedResult.stringify,
      wire,
      adapter
    }
  }

  commitInjection(params: CommitInjectionParams): PrepareResult {
    const { db, ctx, memoryIds, kind, suppression, signal } = params
    const now = params.nowMs ?? ctx.nowMs ?? this.clock.now()

    if (signal?.aborted) {
      return {
        modified: false,
        injectedCount: 0,
        injectedIds: [],
        kind: ctx.kind,
        ...(ctx.compacted ? { compacted: true } : {})
      }
    }

    if (
      !ctx.eligible
      || ctx.invalidJson
      || !ctx.parsedBody
      || !ctx.stringify
      || !ctx.adapter
      || !ctx.currentAnchor
      || !params.injectedText.trim()
      || memoryIds.length === 0
    ) {
      return this.recordNoopOrReplay({
        db,
        ctx,
        nowMs: now
      })
    }

    const injectedText = redactSecrets(params.injectedText)
    const anchorTargets = ctx.wire?.anchorTargets
    const edit = ctx.adapter.stageAnchor(
      ctx.parsedBody,
      ctx.currentAnchor,
      injectedText,
      anchorTargets
    )
    if (!edit) {
      return this.recordNoopOrReplay({
        db,
        ctx,
        nowMs: now
      })
    }

    const normalizedEntries =
      params.injectedMemories && params.injectedMemories.length > 0
        ? params.injectedMemories.map(entry => ({
            id: entry.id,
            type: entry.type ?? 'discovery',
            snippet: entry.snippet,
            injectedAt: entry.injectedAt,
            ...(entry.prompt !== undefined ? { prompt: entry.prompt } : {})
          }))
        : memoryIds.map(id => ({
            id,
            type: kind === 'failure' ? 'error' : 'discovery',
            snippet: injectedText,
            injectedAt: now,
            ...(ctx.prompt?.cleanText ? { prompt: ctx.prompt.cleanText } : {})
          }))

    const anchorForDb = ctx.dbAnchor ?? ctx.currentAnchor
    const commit = this.repo.commitInjectionTx(db, {
      sessionId: ctx.sessionId,
      provider: ctx.provider,
      ...(params.userId ? { userId: params.userId } : {}),
      epoch: ctx.compactionEpoch,
      anchorKey: anchorForDb.anchorKey,
      anchorKind: kind,
      occurrenceIdx: anchorForDb.occurrenceIdx,
      injectedText,
      memoryIds,
      injectedMemories: normalizedEntries,
      ...(ctx.cwd !== undefined ? { cwd: ctx.cwd } : {}),
      ...(ctx.portableProject.project ? { project: ctx.portableProject.project } : {}),
      ...(ctx.isDeltaMode ? {} : { progressBytes: ctx.progressBytes }),
      ...(ctx.previousResponseId !== undefined ? { previousResponseId: ctx.previousResponseId } : {}),
      ...(suppression ? { suppression } : {}),
      nowMs: now
    })

    let responseIds = memoryIds
    if (commit.inserted) {
      edit()
    } else {
      const existing = commit.existing
      const winningEdit = existing && ctx.adapter.stageAnchor(
        ctx.parsedBody,
        ctx.currentAnchor,
        existing.injectedText,
        anchorTargets
      )
      if (!existing || !winningEdit) return this.recordNoopOrReplay({ db, ctx, nowMs: now })
      winningEdit()
      responseIds = existing.memoryIds
    }
    return {
      modified: true,
      body: ctx.stringify(ctx.parsedBody),
      injectedCount: responseIds.length,
      injectedIds: [...responseIds],
      kind: commit.inserted ? kind : 'replay',
      ...(ctx.compacted ? { compacted: true } : {})
    }
  }

  recordNoopOrReplay(params: RecordNoopOrReplayParams): PrepareResult {
    const { db, ctx } = params
    const now = params.nowMs ?? ctx.nowMs ?? this.clock.now()

    // Pure replay turns, compaction, noop, and replay_only turns skip synchronous
    // SQLite writes to avoid contending with background observer/maintenance writers.
    if (
      ctx.eligible
      && !ctx.invalidJson
      && ctx.kind !== 'compaction'
      && ctx.kind !== 'noop'
      && ctx.kind !== 'replay'
    ) {
      this.repo.touchActiveSessionProgress(db, {
        sessionId: ctx.sessionId,
        provider: ctx.provider,
        ...(ctx.cwd !== undefined ? { cwd: ctx.cwd } : {}),
        ...(ctx.portableProject.project ? { project: ctx.portableProject.project } : {}),
        ...(ctx.isDeltaMode ? {} : { progressBytes: ctx.progressBytes }),
        ...(ctx.compactionEpoch > 0 ? { epoch: ctx.compactionEpoch } : {}),
        nowMs: now
      })
    }

    if (ctx.replayedAny && ctx.parsedBody && ctx.stringify) {
      const body = ctx.stringify(ctx.parsedBody)
      return {
        modified: true,
        body,
        injectedCount: 0,
        injectedIds: [],
        kind: ctx.kind === 'noop' ? 'replay' : ctx.kind,
        ...(ctx.compacted ? { compacted: true } : {})
      }
    }

    return {
      modified: false,
      injectedCount: 0,
      injectedIds: [],
      kind: ctx.kind,
      ...(ctx.compacted ? { compacted: true } : {})
    }
  }
}
