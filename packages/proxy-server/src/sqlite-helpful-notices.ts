import type { Database } from 'bun:sqlite'
import { DAY_MS, type HelpfulSummaryStyle } from '@claude-memory/core'
import type { WireProvider } from './wire-types.js'

const NOTICE_TTL_MS = DAY_MS
const NOTICE_RETENTION_MS = 30 * DAY_MS
export const CONFLICTED_NOTICE_USER_ID = '__conflict__'
export const HELPFUL_NOTICE_ONBOARDING_LIMIT = 10

export interface PendingHelpfulNotice {
  id: number
  summary: string
}

interface HelpfulNoticeScope {
  userId: string
  sessionId: string
  provider: WireProvider
}

export function normalizeNoticeUserId(raw: string | null | undefined): string | undefined {
  const userId = raw?.trim()
  return userId && userId !== 'anonymous' && userId !== CONFLICTED_NOTICE_USER_ID ? userId : undefined
}

function readDeliveredHelpfulNoticeCount(db: Database, userId?: string | null): number | undefined {
  const normalized = normalizeNoticeUserId(userId)
  if (!normalized) return undefined
  return db.query<{ delivered_count: number }, [string]>(
    'SELECT delivered_count FROM helpful_notice_delivery_counts WHERE user_id = ?'
  ).get(normalized)?.delivered_count ?? 0
}

export function getDeliveredHelpfulNoticeCount(db: Database, userId?: string | null): number {
  return readDeliveredHelpfulNoticeCount(db, userId) ?? 0
}

export function helpfulSummaryStyleForUser(db: Database, userId?: string | null): HelpfulSummaryStyle {
  const deliveredCount = readDeliveredHelpfulNoticeCount(db, userId)
  return deliveredCount !== undefined && deliveredCount < HELPFUL_NOTICE_ONBOARDING_LIMIT
    ? 'onboarding'
    : 'terse'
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

export function readSessionNoticeUserId(db: Database, sessionId: string, provider: WireProvider): string | null {
  return db.query<{ user_id: string | null }, [string, string]>(
    'SELECT user_id FROM active_sessions WHERE session_id = ? AND provider = ?'
  ).get(sessionId, provider)?.user_id ?? null
}

export function enqueueHelpfulNotice(db: Database, params: HelpfulNoticeScope & {
  summary: string
  helpfulIds: ReadonlySet<string>
  nowMs: number
}): void {
  const { userId, sessionId, provider, summary, helpfulIds, nowMs } = params
  db.transaction(() => {
    db.run(
      `UPDATE pending_helpful_notices SET delivered_at = -1
       WHERE user_id = ? AND session_id = ? AND provider = ? AND delivered_at IS NULL`,
      userId, sessionId, provider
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

export function peekPendingHelpfulNotice(
  db: Database,
  { userId, sessionId, provider }: HelpfulNoticeScope,
  nowMs: number
): PendingHelpfulNotice | null {
  return db.query<PendingHelpfulNotice, [string, string, string, number]>(
    `SELECT n.id, n.summary
     FROM pending_helpful_notices n
     JOIN active_sessions s
       ON s.session_id = n.session_id
      AND s.provider = n.provider
      AND s.user_id = n.user_id
     WHERE n.user_id = ?
       AND n.session_id = ?
       AND n.provider = ?
       AND n.delivered_at IS NULL
       AND n.created_at >= ?
     ORDER BY n.created_at DESC, n.id DESC LIMIT 1`
  ).get(userId, sessionId, provider, nowMs - NOTICE_TTL_MS)
}

export function retireSessionHelpfulNotices(db: Database, sessionId: string, provider: string): void {
  db.run(
    `UPDATE pending_helpful_notices SET delivered_at = -1
     WHERE session_id = ? AND provider = ? AND delivered_at IS NULL`,
    sessionId, provider
  )
}

export function retireHelpfulNoticesForMemory(
  db: Database, sessionId: string, provider: WireProvider, memoryId: string
): void {
  db.run(
    `UPDATE pending_helpful_notices SET delivered_at = -1
     WHERE session_id = ? AND provider = ? AND delivered_at IS NULL
       AND EXISTS (SELECT 1 FROM json_each(helpful_memory_ids_json) WHERE value = ?)`,
    sessionId, provider, memoryId
  )
}

export function ackHelpfulNotice(db: Database, userId: string, noticeId: number, nowMs: number): void {
  db.transaction(() => {
    const { changes } = db.run(
      'UPDATE pending_helpful_notices SET delivered_at = ? WHERE id = ? AND user_id = ? AND delivered_at IS NULL',
      nowMs, noticeId, userId
    )
    if (changes === 1) {
      db.run(
        `INSERT INTO helpful_notice_delivery_counts (user_id, delivered_count) VALUES (?, 1)
         ON CONFLICT(user_id) DO UPDATE SET delivered_count = delivered_count + 1`,
        userId
      )
    }
  }).immediate()
}
