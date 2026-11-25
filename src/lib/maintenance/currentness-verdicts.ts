import { createHash } from 'crypto'
import {
  CURRENTNESS_VERIFIER_POLICY_VERSION,
  buildCurrentnessDurableContentHash as buildDurableHashCore,
  buildCurrentnessVerdictKey as buildVerdictKeyCore,
  buildCurrentnessVerdictKeyFromMemberIds,
  coerceCurrentnessNoChangeVerdict,
  isValidCurrentnessNoChangeVerdict,
  normalizeVerdictMemberIds,
  type CurrentnessNoChangeVerdict,
  type DiscoveryRecord
} from '@claude-memory/core'
import { JsonStore } from '../file-store.js'

export {
  CURRENTNESS_VERIFIER_POLICY_VERSION,
  type CurrentnessNoChangeVerdict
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
  return new JsonStore('currentness-verdicts', baseDir ? { baseDir } : {})
}

export function buildCurrentnessVerdictKey(records: DiscoveryRecord[]): string {
  return buildVerdictKeyCore(records, sha256)
}

export function buildCurrentnessDurableContentHash(records: DiscoveryRecord[]): string {
  return buildDurableHashCore(records, sha256)
}

export function loadCurrentnessNoChangeVerdict(
  records: DiscoveryRecord[],
  options: VerdictStoreOptions
): CurrentnessNoChangeVerdict | null {
  const memberIds = normalizeVerdictMemberIds(records)
  if (memberIds.length < 2) return null

  const key = buildCurrentnessVerdictKey(records)
  const store = getVerdictStore(options.baseDir)
  const verdict = store.read<CurrentnessNoChangeVerdict>(key, {
    collection: options.collection,
    errorMessage: '[claude-memory] Failed to read currentness verdict:',
    coerce: coerceCurrentnessNoChangeVerdict,
    fallback: null
  })
  if (!isValidCurrentnessNoChangeVerdict(verdict, records, options.backoffDays, options.now ?? Date.now(), sha256)) {
    if (options.deleteInvalid) deleteVerdict(store, key, options.collection)
    return null
  }
  return verdict
}

export function saveCurrentnessNoChangeVerdict(
  records: DiscoveryRecord[],
  model: string,
  options: Omit<VerdictStoreOptions, 'backoffDays' | 'deleteInvalid'>
): CurrentnessNoChangeVerdict | null {
  const memberIds = normalizeVerdictMemberIds(records)
  const normalizedModel = model.trim()
  if (memberIds.length < 2 || !normalizedModel) return null

  const verdict: CurrentnessNoChangeVerdict = {
    memberIds,
    durableContentHash: buildCurrentnessDurableContentHash(records),
    checkedAt: options.now ?? Date.now(),
    model: normalizedModel,
    policyVersion: CURRENTNESS_VERIFIER_POLICY_VERSION
  }
  const key = buildCurrentnessVerdictKey(records)
  let failed = false
  getVerdictStore(options.baseDir).write(key, verdict, {
    collection: options.collection,
    ensureDir: true,
    pretty: 2,
    onError: error => {
      failed = true
      console.error('[claude-memory] Failed to write currentness verdict:', error)
    }
  })
  return failed ? null : verdict
}

export function cleanupCurrentnessNoChangeVerdicts(
  options: Omit<VerdictStoreOptions, 'deleteInvalid'>
): number {
  const store = getVerdictStore(options.baseDir)
  const now = options.now ?? Date.now()
  const backoffMs = Math.max(1, options.backoffDays) * 24 * 60 * 60 * 1000
  let deleted = 0

  for (const key of store.list({ collection: options.collection })) {
    const verdict = store.read<CurrentnessNoChangeVerdict>(key, {
      collection: options.collection,
      errorMessage: '[claude-memory] Failed to read currentness verdict during cleanup:',
      coerce: coerceCurrentnessNoChangeVerdict,
      fallback: null
    })
    const validKey = verdict
      ? buildCurrentnessVerdictKeyFromMemberIds(verdict.memberIds, sha256) === key
      : false
    const shouldDelete = !verdict
      || verdict.policyVersion !== CURRENTNESS_VERIFIER_POLICY_VERSION
      || !validKey
      || verdict.checkedAt + backoffMs <= now
    if (shouldDelete && deleteVerdict(store, key, options.collection)) deleted += 1
  }

  return deleted
}

function deleteVerdict(store: JsonStore, key: string, collection?: string): boolean {
  return store.delete(key, {
    collection,
    continueOnError: true,
    onError: error => console.error('[claude-memory] Failed to delete currentness verdict:', error)
  })
}
