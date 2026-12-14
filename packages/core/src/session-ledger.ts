import { DEFAULT_LOCAL_EMBEDDING_DIM } from './embeddings.js'
import {
  asBoolean,
  asInjectionStatus,
  asInteger,
  asNumber,
  asRecordType,
  asString,
  asStringArray,
  isPlainObject
} from './parsing.js'
import type {
  InjectedMemoryEntry,
  InjectionPromptEntry,
  InjectionSessionRecord,
  RecordType
} from './types.js'

const SNIPPET_TYPE_REGEX = /^(command|error|discovery|procedure|warning):/i

export function appendRecentlyInjectedIds(
  existingIds: string[],
  injectedIds: string[],
  maxIds: number
): string[] {
  const limit = Math.max(0, Math.trunc(maxIds))
  if (limit <= 0) return []

  const nextIds = injectedIds
    .map(id => id.trim())
    .filter(id => id.length > 0)
  if (nextIds.length === 0) {
    return existingIds
      .map(id => id.trim())
      .filter(id => id.length > 0)
      .slice(-limit)
  }

  const refreshed = new Set(nextIds)
  const retained = existingIds
    .map(id => id.trim())
    .filter(id => id.length > 0 && !refreshed.has(id))

  return [...retained, ...Array.from(refreshed)].slice(-limit)
}

export function dedupeInjectedMemories(memories: InjectedMemoryEntry[]): InjectedMemoryEntry[] {
  const byId = new Map<string, InjectedMemoryEntry>()

  for (const entry of memories) {
    if (!entry.id) continue
    const existing = byId.get(entry.id)
    const refusalExcluded = Boolean(existing?.refusalExcluded || entry.refusalExcluded)
    if (!existing || entry.injectedAt >= existing.injectedAt) {
      byId.set(entry.id, refusalExcluded ? { ...entry, refusalExcluded: true } : entry)
    } else if (refusalExcluded && !existing.refusalExcluded) {
      byId.set(entry.id, { ...existing, refusalExcluded: true })
    }
  }

  return Array.from(byId.values())
}

export function coerceSessionRecord(
  value: unknown,
  sessionId: string,
  options: { embeddingDim?: number; nowMs?: number } = {}
): InjectionSessionRecord | null {
  if (!isPlainObject(value)) return null

  const embeddingDim = options.embeddingDim ?? DEFAULT_LOCAL_EMBEDDING_DIM
  const record = value
  const memories = coerceMemoryEntries(record.memories)
  const prompts = coercePromptEntries(record.prompts)
  const recentlyInjectedIds = asStringArray(record.recentlyInjectedIds, {
    trim: true,
    filterEmpty: true,
    unique: true
  })
  const previousPromptEmbedding = coerceEmbedding(record.previousPromptEmbedding, embeddingDim)
  const now = options.nowMs ?? Date.now()
  const createdAt = asInteger(record.createdAt) ?? now

  const hasReview = asBoolean(record.hasReview)
  const retrievalCounted = asBoolean(record.retrievalCounted)
  const countedMemoryCount = asInteger(record.countedMemoryCount)
  const ratedMemoryCount = asInteger(record.ratedMemoryCount)
  const ratedMemoryIds = asStringArray(record.ratedMemoryIds, {
    trim: true,
    filterEmpty: true,
    unique: true
  })

  return {
    sessionId: asString(record.sessionId) ?? sessionId,
    createdAt,
    lastActivity: asInteger(record.lastActivity) ?? createdAt,
    cwd: asString(record.cwd),
    memories,
    prompts,
    promptCount: asInteger(record.promptCount) ?? undefined,
    injectionCount: asInteger(record.injectionCount) ?? undefined,
    lastStatus: asInjectionStatus(record.lastStatus),
    hasReview: hasReview ?? undefined,
    recentlyInjectedIds,
    previousPromptEmbedding,
    lastPromptAt: asString(record.lastPromptAt),
    retrievalStateVersion: asInteger(record.retrievalStateVersion) ?? 0,
    ...(retrievalCounted ? { retrievalCounted: true } : {}),
    ...(countedMemoryCount !== null ? { countedMemoryCount } : {}),
    ...(ratedMemoryCount !== null ? { ratedMemoryCount } : {}),
    ...(ratedMemoryIds.length > 0 ? { ratedMemoryIds } : {})
  }
}

export function coerceEmbedding(
  value: unknown,
  expectedDim: number = DEFAULT_LOCAL_EMBEDDING_DIM
): number[] | null {
  if (value === null || value === undefined) return null
  if (!Array.isArray(value)) return null

  const embedding: number[] = []
  for (const item of value) {
    const parsed = asNumber(item)
    if (parsed === null) return null
    embedding.push(parsed)
  }
  return embedding.length === expectedDim ? embedding : null
}

export function coerceMemoryEntries(value: unknown): InjectedMemoryEntry[] {
  if (!Array.isArray(value)) return []

  const entries: InjectedMemoryEntry[] = []
  for (const item of value) {
    if (!isPlainObject(item)) continue
    const record = item
    const id = asString(record.id)
    const snippet = asString(record.snippet)
    const injectedAt = asInteger(record.injectedAt)
    if (!id || !snippet || injectedAt === null) continue
    const prompt = asString(record.prompt)
    const type = asRecordType(record.type) ?? parseSnippetType(snippet)

    const entry: InjectedMemoryEntry = { id, snippet, injectedAt }
    if (prompt) entry.prompt = prompt
    if (type) entry.type = type

    const similarity = asNumber(record.similarity)
    const keywordMatch = asBoolean(record.keywordMatch)
    const score = asNumber(record.score)
    if (similarity !== null) entry.similarity = similarity
    if (keywordMatch !== null) entry.keywordMatch = keywordMatch
    if (score !== null) entry.score = score
    if (record.refusalExcluded === true) entry.refusalExcluded = true

    entries.push(entry)
  }

  return entries
}

export function coercePromptEntries(value: unknown): InjectionPromptEntry[] | undefined {
  if (!Array.isArray(value)) return undefined

  const entries: InjectionPromptEntry[] = []
  for (const item of value) {
    if (!isPlainObject(item)) continue
    const record = item
    const text = asString(record.text)
    const timestamp = asInteger(record.timestamp)
    const status = asInjectionStatus(record.status)
    const memoryCount = asInteger(record.memoryCount)
    if (text === undefined || timestamp === null || !status || memoryCount === null) continue

    entries.push({ text, timestamp, status, memoryCount })
  }

  return entries
}

export function parseSnippetType(snippet: string): RecordType | null {
  const match = snippet.match(SNIPPET_TYPE_REGEX)
  if (!match) return null
  const type = match[1].toLowerCase()
  return asRecordType(type) ?? null
}

export function countPromptInjections(prompts: InjectionPromptEntry[] | undefined): number {
  if (!prompts) return 0
  return prompts.filter(prompt => prompt.status === 'injected' && prompt.memoryCount > 0).length
}
