import type { Database } from 'bun:sqlite'
import { DAY_MS } from '@claude-memory/core'
import type { WireProvider } from './wire-types.js'

const NOTICE_TTL_MS = 7 * DAY_MS
const NOTICE_RETENTION_MS = 30 * DAY_MS
export const CONFLICTED_NOTICE_USER_ID = '__conflict__'

export interface PendingHelpfulNotice {
  id: number
  summary: string
}

export function normalizeNoticeUserId(raw: string | null | undefined): string | undefined {
  const userId = raw?.trim()
  return userId && userId !== 'anonymous' && userId !== CONFLICTED_NOTICE_USER_ID ? userId : undefined
}

export function mergeSessionNoticeUserId(
  existing: string | null | undefined,
  incoming: string | null | undefined
): string | null {
  if (existing === CONFLICTED_NOTICE_USER_ID) return CONFLICTED_NOTICE_USER_ID
  const next = normalizeNoticeUserId(incoming)
  const prev = normalizeNoticeUserId(existing)
  if (prev && next && prev !== next) return CONFLICTED_NOTICE_USER_ID
  return next ?? prev ?? null
}

export function enqueueHelpfulNotice(db: Database, params: {
  userId: string
  sessionId: string
  provider: WireProvider
  summary: string
  helpfulIds: ReadonlySet<string>
  nowMs: number
}): void {
  const { userId, sessionId, provider, summary, helpfulIds, nowMs } = params
  db.transaction(() => {
    db.run(
      'UPDATE pending_helpful_notices SET delivered_at = -1 WHERE user_id = ? AND delivered_at IS NULL',
      userId
    )
    db.run(
      `INSERT INTO pending_helpful_notices (
        user_id, session_id, provider, summary, helpful_memory_ids_json, created_at
      ) VALUES (?, ?, ?, ?, ?, ?)`,
      userId, sessionId, provider, summary, JSON.stringify([...helpfulIds]), nowMs
    )
    // At 30 days every row is either expired or already delivered.
    db.run('DELETE FROM pending_helpful_notices WHERE created_at < ?', nowMs - NOTICE_RETENTION_MS)
  }).immediate()
}

export function peekPendingHelpfulNotice(db: Database, userId: string, nowMs: number): PendingHelpfulNotice | null {
  return db.query<PendingHelpfulNotice, [string, number]>(
    `SELECT id, summary FROM pending_helpful_notices
     WHERE user_id = ? AND delivered_at IS NULL AND created_at >= ?
     ORDER BY created_at DESC, id DESC LIMIT 1`
  ).get(userId, nowMs - NOTICE_TTL_MS)
}

export function ackHelpfulNotice(db: Database, userId: string, noticeId: number, nowMs: number): void {
  db.run(
    'UPDATE pending_helpful_notices SET delivered_at = ? WHERE id = ? AND user_id = ? AND delivered_at IS NULL',
    nowMs, noticeId, userId
  )
}
