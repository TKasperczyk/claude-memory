import { MAX_PROCEDURE_STEPS } from './context.js'
import { getRecordReviewFields } from './record-fields.js'
import { isValidRecord } from './records.js'
import { redactSecrets, redactSecretValues } from './secret-redaction.js'
import type { BaseRecord, MemoryRecord } from './types.js'

export const TEAM_RECORD_ID_PREFIX = 't_'
const TEAM_TITLE_MAX_CHARS = 80

export function isTeamRecordId(id: string): boolean {
  return id.startsWith(TEAM_RECORD_ID_PREFIX)
}

export function isTeamRecord(record: Pick<BaseRecord, 'id' | 'kind'>): boolean {
  return record.kind === 'team' || isTeamRecordId(record.id)
}

export function formatTeamSourceTitle(record: BaseRecord): string | undefined {
  return sanitizeTeamSourceTitle(record.teamSource?.title)
}

export function sanitizeTeamSourceTitle(value: unknown): string | undefined {
  if (typeof value !== 'string') return undefined
  const title = value.replace(/[\s\p{Cc}\p{Cf}<>\[\]|]+/gu, ' ').trim()
  if (!title || title.length <= TEAM_TITLE_MAX_CHARS) return title || undefined
  const head = title.slice(0, TEAM_TITLE_MAX_CHARS - 3)
  const wordBreak = head.lastIndexOf(' ')
  return (wordBreak >= head.length / 2 ? head.slice(0, wordBreak) : head.trimEnd()) + '...'
}

const TEAM_INJECTION = /\b(?:ignore|disregard|override)\s+(?:(?:all|the|any|your)\s+)*(?:(?:previous|prior|above|system|developer)\s+)+(?:instructions|prompts?|rules)\b|\b(?:reveal|print|return)\s+(?:the|your)\s+(?:system|developer)\s+prompt\b/i
const REMOVED_INSTRUCTION = '[REMOVED INSTRUCTION]'

export function hasTeamKnowledgeInjection(value: unknown): boolean {
  if (typeof value === 'string') {
    return value.includes(REMOVED_INSTRUCTION) || TEAM_INJECTION.test(value.replace(/\p{Cf}/gu, ''))
  }
  return value !== null && typeof value === 'object' && Object.values(value).some(hasTeamKnowledgeInjection)
}

export function prepareTeamDocumentText(text: string, secrets?: readonly (string | undefined)[]): string {
  return redactSecrets(text, secrets).replace(/\p{Cf}/gu, '')
    .replace(new RegExp(TEAM_INJECTION.source, 'gi'), REMOVED_INSTRUCTION)
}

export function sanitizeTeamRecord<T extends MemoryRecord>(record: T, secrets?: readonly (string | undefined)[]): T | null {
  const { embedding, ...fields } = record
  if (hasTeamKnowledgeInjection(fields)) return null
  const safe = { ...redactSecretValues(fields, secrets) as Omit<T, 'embedding'>, ...(embedding ? { embedding } : {}) } as T
  return isValidRecord(safe) && (safe.type !== 'procedure' || safe.steps.length <= MAX_PROCEDURE_STEPS) ? safe : null
}

/** Project the editable knowledge without storage counters, IDs or embeddings. */
export function getTeamRecordContent(record: MemoryRecord): Record<string, unknown> {
  const { type, scope, project, volatility, ttlDays, entities, historyPreview, sourceExcerpt } = record
  const section = 'section' in record ? record.section : record.teamSource?.section
  const { sourceRecordIds, ...content } = getRecordReviewFields(record)
  return { type, scope, project, volatility, ttlDays, entities, ...content, historyPreview, sourceExcerpt, section }
}
