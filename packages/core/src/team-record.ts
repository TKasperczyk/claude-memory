import type { BaseRecord } from './types.js'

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
