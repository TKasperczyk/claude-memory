import type { EmbeddingClient } from './embeddings.js'
import { markDeprecatedCore } from './maintenance/operations.js'
import {
  systemClock,
  type Clock,
  type LlmTransport,
  type MemoryIngestStore,
  type TokenUsageRecorder
} from './ports.js'
import { normalizeScope } from './parsing.js'
import {
  buildEmbeddingInput,
  coerceCompactionEpoch,
  getRecordCreatedTimestamp,
  getRecordEvidenceTimestamp,
  resolveProject
} from './records.js'
import { offsetSimilarityThreshold } from './settings-schema.js'
import { addTokenUsage, emptyTokenUsage } from './token-usage.js'
import type { ExtractionRecordOutcome, MemoryRecord, TokenUsage } from './types.js'
import {
  reconcileIncomingRecordCore,
  type NeighborCandidate
} from './write-reconciliation.js'

export interface PostSessionRecordOutcome {
  id: string
  outcome: ExtractionRecordOutcome
  storedRecordId?: string
  dedupSimilarity?: number
  storeError?: string
}

export interface IngestExtractedRecordsSettings {
  enableWriteReconciliation?: boolean
  writeReconciliationThreshold?: number
  extractionDedupThreshold: number
  maintenanceModel?: string
}

export interface IngestExtractedRecordsInput {
  records: MemoryRecord[]
  sessionId?: string
  runId?: string
  /**
   * Projects the records were observed in: the session's open repo plus repos its tool calls
   * touched. Empty or omitted for a catch-all session that touched no repo.
   */
  observedProjects?: string[]
  settings: IngestExtractedRecordsSettings
  initialTokenUsage?: TokenUsage
}

export interface IngestExtractedRecordsDeps {
  store: MemoryIngestStore
  embedder: EmbeddingClient
  llm?: LlmTransport
  clock?: Clock
  tokenUsage?: TokenUsageRecorder
  shouldSkipRecord?: (record: MemoryRecord) => boolean
}

export interface IngestExtractedRecordsResult {
  inserted: number
  updated: number
  skipped: number
  failed: number
  supersedesMissing: number
  recordOutcomes: PostSessionRecordOutcome[]
  insertedIds: string[]
  updatedIds: string[]
  tokenUsage: TokenUsage
  embedMs: number
  storeMs: number
  embedTargetCount?: number
  embedError?: string
}

export function sanitizeStoreError(error: unknown): string {
  const message = error instanceof Error ? error.message : String(error)
  return message.split('\n')[0].slice(0, 200)
}

export function isEmbeddingOutageError(message: string): boolean {
  return /timed out|ECONNREFUSED|ECONNRESET|ETIMEDOUT|ENOTFOUND|fetch failed|\b50[234]\b/i.test(message)
}

function roundSimilarity(similarity: number): number {
  return Number(similarity.toFixed(3))
}

function sameStringList(a: string[] | undefined, b: string[] | undefined): boolean {
  const left = a ?? []
  const right = b ?? []
  return left.length === right.length && left.every((item, idx) => item === right[idx])
}

export function hasIdenticalCoreStatement(existing: MemoryRecord, incoming: MemoryRecord): boolean {
  if (existing.type !== incoming.type) return false
  switch (existing.type) {
    case 'discovery': {
      const inc = incoming as typeof existing
      return existing.what === inc.what
        && existing.where === inc.where
        && (!inc.evidence || existing.evidence === inc.evidence)
    }
    case 'command': {
      const inc = incoming as typeof existing
      return existing.command === inc.command
        && existing.outcome === inc.outcome
        && (!inc.resolution || existing.resolution === inc.resolution)
    }
    case 'error': {
      const inc = incoming as typeof existing
      return existing.errorText === inc.errorText
        && existing.resolution === inc.resolution
        && (!inc.cause || existing.cause === inc.cause)
    }
    case 'procedure': {
      const inc = incoming as typeof existing
      return existing.name === inc.name
        && sameStringList(existing.steps, inc.steps)
        && (!inc.prerequisites?.length || sameStringList(existing.prerequisites, inc.prerequisites))
        && (!inc.verification || existing.verification === inc.verification)
    }
    case 'warning': {
      const inc = incoming as typeof existing
      return existing.avoid === inc.avoid
        && existing.useInstead === inc.useInstead
        && existing.severity === inc.severity
        && (!inc.reason || existing.reason === inc.reason)
    }
  }
}

/** Deterministic dedup shortcuts may only fold records that share both scope and project. */
export function isSameScopeAndProject(a: MemoryRecord, b: MemoryRecord): boolean {
  return normalizeScope(a.scope) === normalizeScope(b.scope)
    && (resolveProject(a) ?? '') === (resolveProject(b) ?? '')
}

/**
 * Returns the shared scope a project-scoped target should widen to when an environment/global
 * fact matches it, or null to leave it alone. Widening needs evidence from outside the target's
 * repo: the session must have observed at least one project and none of them may be the target's
 * (a session that touched the target repo, or a catch-all session that touched nothing, proves
 * nothing). Project-scoped incoming never narrows a shared target.
 */
export function shouldWidenTargetToSharedScope(
  incoming: MemoryRecord,
  target: MemoryRecord,
  observedProjects: readonly string[] = []
): 'environment' | 'global' | null {
  const incomingScope = normalizeScope(incoming.scope)
  if ((incomingScope !== 'environment' && incomingScope !== 'global') || normalizeScope(target.scope) !== 'project') {
    return null
  }
  const targetProject = resolveProject(target)
  if (!targetProject || observedProjects.length === 0 || observedProjects.includes(targetProject)) return null
  return incomingScope
}

function supportsRetainedRecord(existing: MemoryRecord, incoming: MemoryRecord, hasLlmMergedUpdates = false): boolean {
  if (hasLlmMergedUpdates) return true
  if (existing.type === 'command' && incoming.type === 'command') {
    return incoming.outcome === existing.outcome
  }
  return true
}

function withIngestProvenance(
  existing: MemoryRecord,
  updates: Partial<MemoryRecord>,
  nowMs: number,
  options: { advancesEvidence: boolean; touchLastUsed?: boolean }
): Partial<MemoryRecord> {
  const preservedCreatedAt = getRecordCreatedTimestamp(existing)
  const preservedObservedAt = options.advancesEvidence ? nowMs : getRecordEvidenceTimestamp(existing)
  return {
    ...updates,
    ...(preservedCreatedAt !== undefined ? { createdAt: preservedCreatedAt } : {}),
    ...(preservedObservedAt !== undefined ? { observedAt: preservedObservedAt } : {}),
    ...(options.touchLastUsed ? { lastUsed: nowMs } : {})
  } as Partial<MemoryRecord>
}

export function buildRecordOutcome(
  record: MemoryRecord,
  outcome: ExtractionRecordOutcome,
  options: {
    storedRecordId?: string
    dedupSimilarity?: number
    storeError?: string
  } = {}
): PostSessionRecordOutcome {
  return {
    id: record.id,
    outcome,
    ...(options.storedRecordId ? { storedRecordId: options.storedRecordId } : {}),
    ...(typeof options.dedupSimilarity === 'number' ? { dedupSimilarity: roundSimilarity(options.dedupSimilarity) } : {}),
    ...(options.storeError ? { storeError: options.storeError } : {})
  }
}

export function deriveUsageDelta(record: MemoryRecord): { successDelta: number; failureDelta: number } {
  if (record.type === 'command') {
    if (record.outcome === 'success') return { successDelta: 1, failureDelta: 0 }
    if (record.outcome === 'failure') return { successDelta: 0, failureDelta: 1 }
    return { successDelta: 0, failureDelta: 1 }
  }

  if (record.type === 'error') {
    return { successDelta: 0, failureDelta: 1 }
  }

  return { successDelta: 0, failureDelta: 0 }
}

export function applyUsageCounters(record: MemoryRecord, nowMs: number = Date.now()): MemoryRecord {
  const { successDelta, failureDelta } = deriveUsageDelta(record)
  const createdAt = record.createdAt ?? record.timestamp ?? nowMs
  const observedAt = record.observedAt ?? record.timestamp ?? nowMs
  return {
    ...record,
    createdAt,
    observedAt,
    successCount: (record.successCount ?? 0) + successDelta,
    failureCount: (record.failureCount ?? 0) + failureDelta,
    lastUsed: nowMs
  }
}

export function buildUpdates(
  existing: MemoryRecord,
  incoming: MemoryRecord,
  nowMs: number = Date.now()
): Partial<MemoryRecord> {
  const updates: Partial<MemoryRecord> = {}

  const { successDelta, failureDelta } = deriveUsageDelta(incoming)
  if (successDelta !== 0) {
    updates.successCount = (existing.successCount ?? 0) + successDelta
  }
  if (failureDelta !== 0) {
    updates.failureCount = (existing.failureCount ?? 0) + failureDelta
  }

  const isSharedScope = existing.scope === 'environment' || existing.scope === 'global'
  if (!isSharedScope && !existing.project && incoming.project) updates.project = incoming.project
  if (!existing.sourceSessionId && incoming.sourceSessionId) updates.sourceSessionId = incoming.sourceSessionId
  const incomingEpoch = coerceCompactionEpoch(incoming.sourceCompactionEpoch)
  if (
    incomingEpoch !== undefined
    && incoming.sourceSessionId
    && (!existing.sourceSessionId || existing.sourceSessionId === incoming.sourceSessionId)
    && (existing.sourceCompactionEpoch === undefined || incomingEpoch > existing.sourceCompactionEpoch)
  ) {
    updates.sourceCompactionEpoch = incomingEpoch
  }
  if (!existing.sourceExcerpt && incoming.sourceExcerpt) updates.sourceExcerpt = incoming.sourceExcerpt
  if (incoming.supersedes && incoming.supersedes !== existing.id && existing.supersedes !== incoming.supersedes) {
    updates.supersedes = incoming.supersedes
  }

  if (existing.type === 'command' && incoming.type === 'command') {
    const commandUpdates = updates as Partial<typeof existing>
    const contextUpdates: Partial<typeof existing.context> = {}
    if (!isSharedScope && incoming.context.project) contextUpdates.project = incoming.context.project
    if (incoming.context.cwd) contextUpdates.cwd = incoming.context.cwd
    if (incoming.context.intent) contextUpdates.intent = incoming.context.intent
    if (Object.keys(contextUpdates).length > 0) {
      commandUpdates.context = { ...existing.context, ...contextUpdates }
    }
    if (!existing.truncatedOutput && incoming.truncatedOutput) commandUpdates.truncatedOutput = incoming.truncatedOutput
    if (!existing.resolution && incoming.resolution) commandUpdates.resolution = incoming.resolution
  }

  if (existing.type === 'error' && incoming.type === 'error') {
    const errorUpdates = updates as Partial<typeof existing>
    const contextUpdates: Partial<typeof existing.context> = {}
    if (incoming.context.file) contextUpdates.file = incoming.context.file
    if (incoming.context.tool) contextUpdates.tool = incoming.context.tool
    if (Object.keys(contextUpdates).length > 0) {
      errorUpdates.context = { ...existing.context, ...contextUpdates }
    }
    if (!existing.cause && incoming.cause) errorUpdates.cause = incoming.cause
  }

  if (existing.type === 'procedure' && incoming.type === 'procedure') {
    const procedureUpdates = updates as Partial<typeof existing>
    const contextUpdates: Partial<typeof existing.context> = {}
    if (!isSharedScope && incoming.context.project) contextUpdates.project = incoming.context.project
    if (Object.keys(contextUpdates).length > 0) {
      procedureUpdates.context = { ...existing.context, ...contextUpdates }
    }
    if (!existing.verification && incoming.verification) procedureUpdates.verification = incoming.verification
    if (!existing.prerequisites && incoming.prerequisites) procedureUpdates.prerequisites = incoming.prerequisites
  }

  if (existing.type === 'discovery' && incoming.type === 'discovery') {
    const discoveryUpdates = updates as Partial<typeof existing>
    if (!existing.where && incoming.where) discoveryUpdates.where = incoming.where
    if (!existing.evidence && incoming.evidence) discoveryUpdates.evidence = incoming.evidence
  }

  const hasSubstantiveUpdate = Object.keys(updates).some(key => key !== 'failureCount')
  if (hasSubstantiveUpdate) {
    updates.lastUsed = nowMs
  }

  return updates
}

export async function precomputeEmbeddings(
  records: MemoryRecord[],
  embedder: EmbeddingClient
): Promise<{ targetCount: number; error?: string }> {
  const inputs: string[] = []
  const targets: MemoryRecord[] = []

  for (const record of records) {
    if (record.embedding && record.embedding.length > 0) continue
    inputs.push(buildEmbeddingInput(record))
    targets.push(record)
  }

  if (inputs.length === 0) return { targetCount: 0 }

  try {
    const embeddings = await embedder.embed(inputs)
    if (embeddings.length !== targets.length) {
      throw new Error(`Embedding batch size mismatch: expected ${targets.length}, got ${embeddings.length}`)
    }
    embeddings.forEach((embedding, index) => {
      targets[index].embedding = Array.from(embedding)
    })
    return { targetCount: targets.length }
  } catch (error) {
    console.error('[claude-memory] Failed to precompute embeddings:', error)
    return { targetCount: targets.length, error: sanitizeStoreError(error) }
  }
}

export async function applySupersedesDeprecation(
  record: MemoryRecord,
  storedId: string,
  markDeprecatedFn: (id: string, options: { supersedingRecordId?: string; reason?: string }) => Promise<boolean>
): Promise<number> {
  if (!record.supersedes || record.supersedes === storedId) return 0

  const applied = await markDeprecatedFn(record.supersedes, {
    supersedingRecordId: storedId,
    reason: `extraction:superseded-by:${storedId}`
  })
  if (applied) return 0

  console.error(`[claude-memory] supersedes target missing: ${record.supersedes}`)
  return 1
}

export async function ingestExtractedRecords(
  input: IngestExtractedRecordsInput,
  deps: IngestExtractedRecordsDeps
): Promise<IngestExtractedRecordsResult> {
  const clock = deps.clock ?? systemClock
  const records = input.records
  const settings = input.settings

  const embedStart = clock.now()
  const embeddingResult = await precomputeEmbeddings(records, deps.embedder)
  const embedMs = clock.now() - embedStart
  let skipUnembeddedRecords = Boolean(
    embeddingResult.error && embeddingResult.targetCount > 0 && isEmbeddingOutageError(embeddingResult.error)
  )
  let unembeddedFailureCause = embeddingResult.error

  const markDeprecatedFn = (
    id: string,
    options: { supersedingRecordId?: string; reason?: string }
  ) => markDeprecatedCore(id, deps.store, options, clock)

  const findSimilarFn = (
    record: MemoryRecord,
    threshold: number,
    limit: number,
    options?: { excludeId?: string; crossType?: boolean; includeSharedScopes?: boolean }
  ): Promise<NeighborCandidate[]> =>
    deps.store.findSimilarToRecord(record, threshold, limit, options)

  const reconcileFn = deps.llm
    ? async (incoming: MemoryRecord, neighbors: NeighborCandidate[]) =>
        reconcileIncomingRecordCore(incoming, neighbors, {
          llm: deps.llm!,
          model: settings.maintenanceModel ?? 'claude-sonnet-5-5',
          clock,
          tokenUsage: deps.tokenUsage,
          sessionId: input.sessionId,
          runId: input.runId,
          observedProjects: input.observedProjects
        })
    : async () => null

  const insertFn = (record: MemoryRecord) => deps.store.insert(record)
  const updateFn = (id: string, updates: Partial<MemoryRecord>) => deps.store.update(id, updates)
  const widenScopeFn = async (id: string, scope: 'environment' | 'global'): Promise<boolean> =>
    (await deps.store.patchMany([id], { scope, project: '' })) > 0

  const applySupersedesWithOutcome = async (
    outcome: PostSessionRecordOutcome,
    record: MemoryRecord,
    storedId: string,
    addMissing: (count: number) => void,
    incFailed: () => void
  ): Promise<void> => {
    try {
      addMissing(await applySupersedesDeprecation(record, storedId, markDeprecatedFn))
    } catch (error) {
      incFailed()
      outcome.storeError = sanitizeStoreError(error)
      console.error(`[claude-memory] Failed to store record ${record.id ?? record.type}:`, error)
    }
  }

  let inserted = 0
  let updated = 0
  let skipped = 0
  let failed = 0
  let supersedesMissing = 0
  const recordOutcomes: PostSessionRecordOutcome[] = []
  const insertedIds: string[] = []
  const updatedIds: string[] = []

  const storeStart = clock.now()
  let totalTokenUsage = input.initialTokenUsage ?? emptyTokenUsage()
  const useWriteReconciliation = settings.enableWriteReconciliation !== false
  const reconcileThreshold = settings.writeReconciliationThreshold ?? 0.70
  const crossScopeReconcileThreshold = offsetSimilarityThreshold(reconcileThreshold, 0.10)

  for (const record of records) {
    if (skipUnembeddedRecords && (!record.embedding || record.embedding.length === 0)) {
      failed += 1
      recordOutcomes.push(buildRecordOutcome(record, 'failed', {
        storeError: unembeddedFailureCause ?? 'embedding service unavailable'
      }))
      continue
    }

    try {
      if (deps.shouldSkipRecord?.(record)) {
        skipped += 1
        recordOutcomes.push(buildRecordOutcome(record, 'skipped'))
        continue
      }

      const searchThreshold = useWriteReconciliation
        ? Math.min(reconcileThreshold, settings.extractionDedupThreshold)
        : settings.extractionDedupThreshold
      const searchLimit = useWriteReconciliation ? 5 : 1
      const matches = await findSimilarFn(
        record,
        searchThreshold,
        searchLimit,
        {
          excludeId: record.supersedes,
          ...(useWriteReconciliation
            ? { crossType: true, includeSharedScopes: true, crossScopeThreshold: crossScopeReconcileThreshold }
            : {})
        }
      )

      if (matches.length > 0) {
        // Cross-scope neighbors are for the reconcile LLM only; deterministic skip/fold
        // shortcuts never cross a scope or project boundary.
        const scopedMatches = matches.filter(m => isSameScopeAndProject(m.record, record))
        const topScopedMatch = scopedMatches[0]
        const sameTypeMatch = scopedMatches.find(m => m.record.type === record.type)
        const deterministicUpdates = sameTypeMatch ? buildUpdates(sameTypeMatch.record, record, clock.now()) : null

        const coreIdentical = Boolean(sameTypeMatch && hasIdenticalCoreStatement(sameTypeMatch.record, record))
        if (
          sameTypeMatch
          && coreIdentical
          && deterministicUpdates
          && Object.keys(deterministicUpdates).length === 0
          && sameTypeMatch.similarity >= searchThreshold
        ) {
          skipped += 1
          const outcome = buildRecordOutcome(record, 'skipped', {
            storedRecordId: sameTypeMatch.record.id,
            dedupSimilarity: sameTypeMatch.similarity
          })
          recordOutcomes.push(outcome)
          await applySupersedesWithOutcome(outcome, record, sameTypeMatch.record.id, c => { supersedesMissing += c }, () => { failed += 1 })
          continue
        }

        const isPureEnrichment = Boolean(
          sameTypeMatch
          && coreIdentical
          && sameTypeMatch.similarity >= settings.extractionDedupThreshold
          && deterministicUpdates
          && Object.keys(deterministicUpdates).length > 0
        )

        if (!isPureEnrichment && useWriteReconciliation) {
          const decision = await reconcileFn(record, matches)

          if (decision) {
            if (decision.tokenUsage) {
              totalTokenUsage = addTokenUsage(totalTokenUsage, decision.tokenUsage)
            }

            // NOOP carries no content edits, so it either skips or only widens the target's scope.
            if ((decision.action === 'UPDATE' || decision.action === 'NOOP') && decision.targetRecord) {
              const target = decision.targetRecord
              const widenTo = shouldWidenTargetToSharedScope(record, target, input.observedProjects)
              // Deterministic field copies (project, context.cwd/intent, ...) only make sense within
              // one scope; a cross-scope UPDATE applies just the LLM's merged text.
              const baseUpdates = decision.action === 'UPDATE'
                && target.type === record.type
                && isSameScopeAndProject(target, record)
                ? buildUpdates(target, record, clock.now())
                : {}
              const substantiveUpdates = {
                ...baseUpdates,
                ...(decision.mergedUpdates ?? {})
              } as Partial<MemoryRecord>
              const hasContentUpdates = Object.keys(substantiveUpdates).length > 0
              if (!hasContentUpdates && !widenTo) {
                skipped += 1
                const outcome = buildRecordOutcome(record, 'skipped', {
                  storedRecordId: target.id,
                  dedupSimilarity: decision.targetSimilarity
                })
                recordOutcomes.push(outcome)
                await applySupersedesWithOutcome(outcome, record, target.id, c => { supersedesMissing += c }, () => { failed += 1 })
                continue
              }
              if (hasContentUpdates) {
                const nowMs = clock.now()
                const hasMergedContent = Boolean(decision.mergedUpdates && Object.keys(decision.mergedUpdates).length > 0)
                const stored = await updateFn(
                  target.id,
                  withIngestProvenance(target, substantiveUpdates, nowMs, {
                    advancesEvidence: supportsRetainedRecord(target, record, hasMergedContent),
                    touchLastUsed: true
                  })
                )
                if (!stored) {
                  failed += 1
                  recordOutcomes.push({ id: record.id, outcome: 'failed', storeError: 'record disappeared during update' })
                  continue
                }
              }
              if (widenTo && !(await widenScopeFn(target.id, widenTo))) {
                failed += 1
                recordOutcomes.push({ id: record.id, outcome: 'failed', storeError: 'record disappeared during scope widening' })
                continue
              }
              updated += 1
              updatedIds.push(target.id)
              const outcome = buildRecordOutcome(record, 'updated', {
                storedRecordId: target.id,
                dedupSimilarity: decision.targetSimilarity
              })
              recordOutcomes.push(outcome)
              await applySupersedesWithOutcome(outcome, record, target.id, c => { supersedesMissing += c }, () => { failed += 1 })
              continue
            }

            if (decision.action === 'SUPERSEDE' && decision.targetRecord) {
              const prepared = applyUsageCounters({
                ...record,
                supersedes: record.supersedes ?? decision.targetRecord.id
              }, clock.now())
              await insertFn(prepared)
              inserted += 1
              insertedIds.push(prepared.id)
              const outcome = buildRecordOutcome(prepared, 'inserted', {
                storedRecordId: prepared.id,
                dedupSimilarity: decision.targetSimilarity
              })
              recordOutcomes.push(outcome)
              await applySupersedesWithOutcome(outcome, prepared, prepared.id, c => { supersedesMissing += c }, () => { failed += 1 })
              if (record.supersedes && record.supersedes !== decision.targetRecord.id) {
                try {
                  const deprecatedNeighbor = await markDeprecatedFn(decision.targetRecord.id, {
                    supersedingRecordId: prepared.id,
                    reason: `write-reconcile:superseded-by:${prepared.id}`
                  })
                  if (!deprecatedNeighbor) {
                    supersedesMissing += 1
                  }
                } catch (deprecateError) {
                  console.error(`[claude-memory] Failed to deprecate reconciled neighbor ${decision.targetRecord.id}:`, deprecateError)
                }
              }
              continue
            }
          } else if (sameTypeMatch && sameTypeMatch.similarity >= settings.extractionDedupThreshold) {
            const existing = sameTypeMatch.record
            const updates = buildUpdates(existing, record, clock.now())
            if (Object.keys(updates).length > 0) {
              const nowMs = clock.now()
              const stored = await updateFn(
                existing.id,
                withIngestProvenance(existing, updates, nowMs, {
                  advancesEvidence: supportsRetainedRecord(existing, record)
                })
              )
              if (!stored) {
                failed += 1
                recordOutcomes.push({ id: record.id, outcome: 'failed', storeError: 'record disappeared during update' })
                continue
              }
              updated += 1
              updatedIds.push(existing.id)
              const outcome = buildRecordOutcome(record, 'updated', {
                storedRecordId: existing.id,
                dedupSimilarity: sameTypeMatch.similarity
              })
              recordOutcomes.push(outcome)
              await applySupersedesWithOutcome(outcome, record, existing.id, c => { supersedesMissing += c }, () => { failed += 1 })
              continue
            }
            skipped += 1
            const outcome = buildRecordOutcome(record, 'skipped', {
              storedRecordId: existing.id,
              dedupSimilarity: sameTypeMatch.similarity
            })
            recordOutcomes.push(outcome)
            await applySupersedesWithOutcome(outcome, record, existing.id, c => { supersedesMissing += c }, () => { failed += 1 })
            continue
          }
        } else if (sameTypeMatch && (isPureEnrichment || !useWriteReconciliation)) {
          const existing = sameTypeMatch.record
          const updates = buildUpdates(existing, record, clock.now())
          if (Object.keys(updates).length > 0) {
            const nowMs = clock.now()
            const stored = await updateFn(
              existing.id,
              withIngestProvenance(existing, updates, nowMs, {
                advancesEvidence: supportsRetainedRecord(existing, record)
              })
            )
            if (!stored) {
              failed += 1
              recordOutcomes.push({
                id: record.id,
                outcome: 'failed',
                storeError: 'record disappeared during update'
              })
              console.error(`[claude-memory] Failed to store record ${record.id ?? record.type}: record disappeared during update`)
              continue
            }
            updated += 1
            updatedIds.push(existing.id)
            const outcome = buildRecordOutcome(record, 'updated', {
              storedRecordId: existing.id,
              dedupSimilarity: sameTypeMatch.similarity
            })
            recordOutcomes.push(outcome)
            await applySupersedesWithOutcome(outcome, record, existing.id, c => { supersedesMissing += c }, () => { failed += 1 })
          } else {
            skipped += 1
            const outcome = buildRecordOutcome(record, 'skipped', {
              storedRecordId: existing.id,
              dedupSimilarity: sameTypeMatch.similarity
            })
            recordOutcomes.push(outcome)
            await applySupersedesWithOutcome(outcome, record, existing.id, c => { supersedesMissing += c }, () => { failed += 1 })
          }
          continue
        }

        if (
          !useWriteReconciliation
          && topScopedMatch
          && topScopedMatch.similarity >= settings.extractionDedupThreshold
        ) {
          skipped += 1
          recordOutcomes.push(buildRecordOutcome(record, 'skipped', {
            storedRecordId: topScopedMatch.record.id,
            dedupSimilarity: topScopedMatch.similarity
          }))
          continue
        }
      }

      const prepared = applyUsageCounters(record, clock.now())
      await insertFn(prepared)
      inserted += 1
      insertedIds.push(prepared.id)
      const outcome = buildRecordOutcome(prepared, 'inserted', { storedRecordId: prepared.id })
      recordOutcomes.push(outcome)
      await applySupersedesWithOutcome(outcome, prepared, prepared.id, c => { supersedesMissing += c }, () => { failed += 1 })
    } catch (error) {
      const storeError = sanitizeStoreError(error)
      failed += 1
      recordOutcomes.push(buildRecordOutcome(record, 'failed', {
        storeError
      }))
      console.error(`[claude-memory] Failed to store record ${record.id ?? record.type}:`, error)
      if (
        embeddingResult.error
        && (!record.embedding || record.embedding.length === 0)
        && isEmbeddingOutageError(storeError)
      ) {
        skipUnembeddedRecords = true
        unembeddedFailureCause = storeError
      }
    }
  }

  return {
    inserted,
    updated,
    skipped,
    failed,
    supersedesMissing,
    recordOutcomes,
    insertedIds,
    updatedIds,
    tokenUsage: totalTokenUsage,
    embedMs,
    storeMs: clock.now() - storeStart,
    ...(embeddingResult.targetCount > 0 ? { embedTargetCount: embeddingResult.targetCount } : {}),
    ...(embeddingResult.error ? { embedError: embeddingResult.error } : {})
  }
}
