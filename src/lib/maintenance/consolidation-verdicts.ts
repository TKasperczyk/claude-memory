import { createHash } from 'crypto'
import {
  CONSOLIDATION_VERIFIER_POLICY_VERSION,
  buildConsolidationDurableContentHash as buildDurableHashCore,
  buildConsolidationVerdictKey as buildVerdictKeyCore,
  buildConsolidationVerdictKeyFromMemberIds,
  coerceConsolidationNoMergeVerdict,
  isValidConsolidationNoMergeVerdict,
  normalizeVerdictMemberIds,
  type ConsolidationNoMergeVerdict,
  type ConsolidationVerdictMode,
  type MemoryRecord
} from '@claude-memory/core'
import { JsonStore } from '../file-store.js'

export {
  CONSOLIDATION_VERIFIER_POLICY_VERSION,
  type ConsolidationNoMergeVerdict,
  type ConsolidationVerdictMode
}

type VerdictStoreOptions = {
  collection?: string
  baseDir?: string
  now?: number
  backoffDays: number
  deleteInvalid?: boolean
}

function sha256(input: string): string {
  return createHash('sha256').update(input).digest('hex')
}

function getVerdictStore(baseDir?: string): JsonStore {
  return new JsonStore('consolidation-verdicts', baseDir ? { baseDir } : {})
}

export function buildConsolidationVerdictKey(
  mode: ConsolidationVerdictMode,
  records: MemoryRecord[]
): string {
  return buildVerdictKeyCore(mode, records, sha256)
}

export function buildConsolidationDurableContentHash(records: MemoryRecord[]): string {
  return buildDurableHashCore(records, sha256)
}

export function loadConsolidationNoMergeVerdict(
  mode: ConsolidationVerdictMode,
  records: MemoryRecord[],
  options: VerdictStoreOptions
): ConsolidationNoMergeVerdict | null {
  const memberIds = normalizeVerdictMemberIds(records)
  if (memberIds.length < 2) return null

  const key = buildConsolidationVerdictKey(mode, records)
  const store = getVerdictStore(options.baseDir)
  const verdict = store.read<ConsolidationNoMergeVerdict>(key, {
    collection: options.collection,
    errorMessage: '[claude-memory] Failed to read consolidation verdict:',
    coerce: coerceConsolidationNoMergeVerdict,
    fallback: null
  })
  if (!isValidConsolidationNoMergeVerdict(verdict, mode, records, options.backoffDays, options.now ?? Date.now(), sha256)) {
    if (options.deleteInvalid) deleteVerdict(store, key, options.collection)
    return null
  }
  return verdict
}

export function cleanupConsolidationNoMergeVerdicts(
  options: Omit<VerdictStoreOptions, 'deleteInvalid'>
): number {
  const store = getVerdictStore(options.baseDir)
  const now = options.now ?? Date.now()
  const backoffMs = Math.max(1, options.backoffDays) * 24 * 60 * 60 * 1000
  let deleted = 0

  for (const key of store.list({ collection: options.collection })) {
    const verdict = store.read<ConsolidationNoMergeVerdict>(key, {
      collection: options.collection,
      errorMessage: '[claude-memory] Failed to read consolidation verdict during cleanup:',
      coerce: coerceConsolidationNoMergeVerdict,
      fallback: null
    })
    const validKey = verdict
      ? buildConsolidationVerdictKeyFromMemberIds(verdict.mode, verdict.memberIds, sha256) === key
      : false
    const shouldDelete = !verdict
      || verdict.policyVersion !== CONSOLIDATION_VERIFIER_POLICY_VERSION
      || !validKey
      || verdict.checkedAt + backoffMs <= now
    if (shouldDelete && deleteVerdict(store, key, options.collection)) deleted += 1
  }

  return deleted
}

export function saveConsolidationNoMergeVerdict(
  mode: ConsolidationVerdictMode,
  records: MemoryRecord[],
  reason: string,
  model: string,
  options: Omit<VerdictStoreOptions, 'backoffDays' | 'deleteInvalid'>
): ConsolidationNoMergeVerdict | null {
  const memberIds = normalizeVerdictMemberIds(records)
  const normalizedReason = reason.trim()
  const normalizedModel = model.trim()
  if (memberIds.length < 2 || !normalizedReason || !normalizedModel) return null

  const verdict: ConsolidationNoMergeVerdict = {
    mode,
    memberIds,
    durableContentHash: buildConsolidationDurableContentHash(records),
    reason: normalizedReason,
    checkedAt: options.now ?? Date.now(),
    model: normalizedModel,
    policyVersion: CONSOLIDATION_VERIFIER_POLICY_VERSION
  }
  const key = buildConsolidationVerdictKey(mode, records)
  let failed = false
  getVerdictStore(options.baseDir).write(key, verdict, {
    collection: options.collection,
    ensureDir: true,
    pretty: 2,
    onError: error => {
      failed = true
      console.error('[claude-memory] Failed to write consolidation verdict:', error)
    }
  })
  return failed ? null : verdict
}

function deleteVerdict(store: JsonStore, key: string, collection?: string): boolean {
  return store.delete(key, {
    collection,
    continueOnError: true,
    onError: error => console.error('[claude-memory] Failed to delete consolidation verdict:', error)
  })
}
