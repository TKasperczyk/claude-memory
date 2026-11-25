import { asInteger, asStringArray, asTrimmedString, isPlainObject } from '../parsing.js'
import type { DiscoveryRecord, MemoryRecord } from '../types.js'
import { buildGeneralizationInput } from './prompts.js'

const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
])

/**
 * Pure TypeScript SHA-256 (UTF-8 input -> lowercase hex digest).
 * Avoids any `node:crypto` dependency inside `@claude-memory/core`.
 */
export function sha256Hex(input: string): string {
  const bytes = new TextEncoder().encode(input)
  const bitLen = bytes.length * 8
  const paddedLen = Math.ceil((bytes.length + 9) / 64) * 64
  const padded = new Uint8Array(paddedLen)
  padded.set(bytes)
  padded[bytes.length] = 0x80

  const view = new DataView(padded.buffer)
  const hi = Math.floor(bitLen / 0x100000000)
  const lo = bitLen >>> 0
  view.setUint32(paddedLen - 8, hi, false)
  view.setUint32(paddedLen - 4, lo, false)

  let h0 = 0x6a09e667
  let h1 = 0xbb67ae85
  let h2 = 0x3c6ef372
  let h3 = 0xa54ff53a
  let h4 = 0x510e527f
  let h5 = 0x9b05688c
  let h6 = 0x1f83d9ab
  let h7 = 0x5be0cd19

  const w = new Uint32Array(64)
  for (let offset = 0; offset < paddedLen; offset += 64) {
    for (let i = 0; i < 16; i += 1) {
      w[i] = view.getUint32(offset + i * 4, false)
    }
    for (let i = 16; i < 64; i += 1) {
      const s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >>> 3)
      const s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >>> 10)
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0
    }

    let a = h0
    let b = h1
    let c = h2
    let d = h3
    let e = h4
    let f = h5
    let g = h6
    let h = h7

    for (let i = 0; i < 64; i += 1) {
      const S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)
      const ch = (e & f) ^ (~e & g)
      const temp1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0
      const S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)
      const maj = (a & b) ^ (a & c) ^ (b & c)
      const temp2 = (S0 + maj) >>> 0

      h = g
      g = f
      f = e
      e = (d + temp1) >>> 0
      d = c
      c = b
      b = a
      a = (temp1 + temp2) >>> 0
    }

    h0 = (h0 + a) >>> 0
    h1 = (h1 + b) >>> 0
    h2 = (h2 + c) >>> 0
    h3 = (h3 + d) >>> 0
    h4 = (h4 + e) >>> 0
    h5 = (h5 + f) >>> 0
    h6 = (h6 + g) >>> 0
    h7 = (h7 + h) >>> 0
  }

  return [h0, h1, h2, h3, h4, h5, h6, h7]
    .map(word => word.toString(16).padStart(8, '0'))
    .join('')
}

function rotr(value: number, bits: number): number {
  return (value >>> bits) | (value << (32 - bits))
}

export type ConsolidationVerdictMode = 'same-type' | 'cross-type'

export interface ConsolidationNoMergeVerdict {
  mode: ConsolidationVerdictMode
  memberIds: string[]
  durableContentHash: string
  reason: string
  checkedAt: number
  model: string
  policyVersion: string
}

export interface CurrentnessNoChangeVerdict {
  memberIds: string[]
  durableContentHash: string
  checkedAt: number
  model: string
  policyVersion: string
}

export const CONSOLIDATION_VERIFIER_POLICY_VERSION = 'consolidation-verifier-v1'
export const CURRENTNESS_VERIFIER_POLICY_VERSION = 'currentness-verifier-v1'

const ORDER_INSENSITIVE_ID_ARRAY_KEYS = new Set(['sourceRecordIds'])

export function normalizeVerdictMemberIds(records: Array<{ id: string }>): string[] {
  return [...new Set(records.map(record => record.id).filter(Boolean))].sort()
}

export function buildConsolidationVerdictKeyFromMemberIds(
  mode: ConsolidationVerdictMode,
  memberIds: string[],
  hashFn: (input: string) => string = sha256Hex
): string {
  const payload = [
    CONSOLIDATION_VERIFIER_POLICY_VERSION,
    mode,
    ...memberIds
  ].join('|')
  return hashFn(payload)
}

export function buildConsolidationVerdictKey(
  mode: ConsolidationVerdictMode,
  records: MemoryRecord[],
  hashFn: (input: string) => string = sha256Hex
): string {
  return buildConsolidationVerdictKeyFromMemberIds(mode, normalizeVerdictMemberIds(records), hashFn)
}

export function buildConsolidationDurableContentHash(
  records: MemoryRecord[],
  hashFn: (input: string) => string = sha256Hex
): string {
  const durableRecords = [...records]
    .sort((a, b) => a.id.localeCompare(b.id))
    .map(record => ({
      id: record.id,
      record: buildGeneralizationInput(record)
    }))
  return hashFn(stableSerialize(durableRecords, ORDER_INSENSITIVE_ID_ARRAY_KEYS))
}

export function coerceConsolidationNoMergeVerdict(value: unknown): ConsolidationNoMergeVerdict | null {
  if (!isPlainObject(value)) return null
  const mode = value.mode === 'same-type' || value.mode === 'cross-type' ? value.mode : null
  const memberIds = asStringArray(value.memberIds, { trim: true, filterEmpty: true, unique: true }).sort()
  const durableContentHash = asTrimmedString(value.durableContentHash)
  const reason = asTrimmedString(value.reason)
  const checkedAt = asInteger(value.checkedAt)
  const model = asTrimmedString(value.model)
  const policyVersion = asTrimmedString(value.policyVersion)
  if (!mode || memberIds.length < 2 || !durableContentHash || !reason || checkedAt === null || !model || !policyVersion) {
    return null
  }
  return { mode, memberIds, durableContentHash, reason, checkedAt, model, policyVersion }
}

export function isValidConsolidationNoMergeVerdict(
  verdict: ConsolidationNoMergeVerdict | null,
  mode: ConsolidationVerdictMode,
  records: MemoryRecord[],
  backoffDays: number,
  nowMs: number = Date.now(),
  hashFn: (input: string) => string = sha256Hex
): verdict is ConsolidationNoMergeVerdict {
  if (!verdict) return false
  const memberIds = normalizeVerdictMemberIds(records)
  if (memberIds.length < 2) return false
  if (verdict.policyVersion !== CONSOLIDATION_VERIFIER_POLICY_VERSION) return false
  if (verdict.mode !== mode) return false
  if (!sameStrings(verdict.memberIds, memberIds)) return false
  if (verdict.durableContentHash !== buildConsolidationDurableContentHash(records, hashFn)) return false
  const backoffMs = Math.max(1, backoffDays) * 24 * 60 * 60 * 1000
  return verdict.checkedAt + backoffMs > nowMs
}

export function buildCurrentnessVerdictKeyFromMemberIds(
  memberIds: string[],
  hashFn: (input: string) => string = sha256Hex
): string {
  const payload = [CURRENTNESS_VERIFIER_POLICY_VERSION, ...memberIds].join('|')
  return hashFn(payload)
}

export function buildCurrentnessVerdictKey(
  records: DiscoveryRecord[],
  hashFn: (input: string) => string = sha256Hex
): string {
  return buildCurrentnessVerdictKeyFromMemberIds(normalizeVerdictMemberIds(records), hashFn)
}

export function buildCurrentnessDurableContentHash(
  records: DiscoveryRecord[],
  hashFn: (input: string) => string = sha256Hex
): string {
  const durableRecords = [...records]
    .sort((a, b) => a.id.localeCompare(b.id))
    .map(record => ({
      id: record.id,
      timestamp: record.timestamp ?? 0,
      record: buildGeneralizationInput(record)
    }))
  return hashFn(stableSerialize(durableRecords))
}

export function coerceCurrentnessNoChangeVerdict(value: unknown): CurrentnessNoChangeVerdict | null {
  if (!isPlainObject(value)) return null
  const memberIds = asStringArray(value.memberIds, { trim: true, filterEmpty: true, unique: true }).sort()
  const durableContentHash = asTrimmedString(value.durableContentHash)
  const checkedAt = asInteger(value.checkedAt)
  const model = asTrimmedString(value.model)
  const policyVersion = asTrimmedString(value.policyVersion)
  if (memberIds.length < 2 || !durableContentHash || checkedAt === null || !model || !policyVersion) {
    return null
  }
  return { memberIds, durableContentHash, checkedAt, model, policyVersion }
}

export function isValidCurrentnessNoChangeVerdict(
  verdict: CurrentnessNoChangeVerdict | null,
  records: DiscoveryRecord[],
  backoffDays: number,
  nowMs: number = Date.now(),
  hashFn: (input: string) => string = sha256Hex
): verdict is CurrentnessNoChangeVerdict {
  if (!verdict) return false
  const memberIds = normalizeVerdictMemberIds(records)
  if (memberIds.length < 2) return false
  if (verdict.policyVersion !== CURRENTNESS_VERIFIER_POLICY_VERSION) return false
  if (!sameStrings(verdict.memberIds, memberIds)) return false
  if (verdict.durableContentHash !== buildCurrentnessDurableContentHash(records, hashFn)) return false
  const backoffMs = Math.max(1, backoffDays) * 24 * 60 * 60 * 1000
  return verdict.checkedAt + backoffMs > nowMs
}

export function sameStrings(a: string[], b: string[]): boolean {
  return a.length === b.length && a.every((value, index) => value === b[index])
}

export function stableSerialize(
  value: unknown,
  orderInsensitiveKeys: ReadonlySet<string> = new Set()
): string {
  return JSON.stringify(canonicalize(value, undefined, orderInsensitiveKeys)) ?? 'null'
}

export function canonicalize(
  value: unknown,
  parentKey?: string,
  orderInsensitiveKeys: ReadonlySet<string> = new Set()
): unknown {
  if (Array.isArray(value)) {
    const entries = value.map(entry => canonicalize(entry, undefined, orderInsensitiveKeys))
    if (parentKey && orderInsensitiveKeys.has(parentKey) && entries.every(entry => typeof entry === 'string')) {
      return [...entries].sort((a, b) => String(a).localeCompare(String(b)))
    }
    return entries
  }
  if (!isPlainObject(value)) return value

  const normalized: Record<string, unknown> = {}
  for (const key of Object.keys(value).sort()) {
    const entry = value[key]
    if (entry !== undefined) normalized[key] = canonicalize(entry, key, orderInsensitiveKeys)
  }
  return normalized
}
