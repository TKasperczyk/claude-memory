import type { Database } from 'bun:sqlite'
import { isPlainObject } from '@claude-memory/core'
import { extractHumanPromptPreview } from '../analytics/helpers.js'

/**
 * Schema v4 -> v5 data migration (runs inside caller's `tx.immediate()`):
 * - Permanently rewrites existing `session_history.first_prompt` through
 *   `extractHumanPromptPreview(..., 240)` (`NULL` when pure boilerplate) so live DBs
 *   never match invisible boilerplate in `?q=` searches and subsequent human turns
 *   can populate `first_prompt`.
 * - Recovers `first_prompt` from `active_sessions` user turns / injected prompts for
 *   any row whose `first_prompt` is NULL (including rows cleared above).
 * - Rewrites `extraction_runs.payload_json` `firstPrompt` and prompt
 *   `session_injection_events.trigger_preview` through `extractHumanPromptPreview`.
 */
export function migrateV4ToV5Data(db: Database): void {
  // 1. Clean existing session_history.first_prompt values in-place
  const histRows = db
    .query<{ session_id: string; provider: string; first_prompt: string }, []>(
      `SELECT session_id, provider, first_prompt
       FROM session_history
       WHERE first_prompt IS NOT NULL`
    )
    .all()

  const updateHistPrompt = db.prepare(
    `UPDATE session_history SET first_prompt = ? WHERE session_id = ? AND provider = ?`
  )
  for (const row of histRows) {
    const cleaned = extractHumanPromptPreview(row.first_prompt, 240) || null
    if (cleaned !== row.first_prompt) {
      updateHistPrompt.run(cleaned, row.session_id, row.provider)
    }
  }

  // 2. Recover first_prompt from active_sessions for session_history rows currently NULL
  const recoverable = db
    .query<
      {
        session_id: string
        provider: string
        events_json: string
        injected_memories_json: string
      },
      []
    >(
      `SELECT h.session_id, h.provider, a.events_json, a.injected_memories_json
       FROM session_history h
       JOIN active_sessions a
         ON a.session_id = h.session_id AND a.provider = h.provider
       WHERE h.first_prompt IS NULL`
    )
    .all()

  for (const row of recoverable) {
    let recovered: string | null = null
    try {
      const parsed = JSON.parse(row.events_json) as unknown
      if (Array.isArray(parsed)) {
        for (const ev of parsed) {
          if (!ev || typeof ev !== 'object' || Array.isArray(ev)) continue
          const obj = ev as Record<string, unknown>
          if (obj.type === 'user' && typeof obj.text === 'string' && obj.text.trim()) {
            const clean = extractHumanPromptPreview(obj.text, 240)
            if (clean) {
              recovered = clean
              break
            }
          }
        }
      }
    } catch {
      // ignore malformed events_json
    }

    if (!recovered) {
      try {
        const parsed = JSON.parse(row.injected_memories_json) as unknown
        if (Array.isArray(parsed)) {
          for (const item of parsed) {
            if (!item || typeof item !== 'object' || Array.isArray(item)) continue
            const entry = item as Record<string, unknown>
            if (typeof entry.prompt === 'string' && entry.prompt.trim()) {
              const clean = extractHumanPromptPreview(entry.prompt, 240)
              if (clean) {
                recovered = clean
                break
              }
            }
          }
        }
      } catch {
        // ignore malformed injected_memories_json
      }
    }

    if (recovered) {
      updateHistPrompt.run(recovered, row.session_id, row.provider)
    }
  }

  // 3. Clean extraction_runs.payload_json firstPrompt
  const runRows = db
    .query<{ run_id: string; payload_json: string }, []>(
      `SELECT run_id, payload_json
       FROM extraction_runs
       WHERE payload_json LIKE '%"firstPrompt"%'`
    )
    .all()

  const updateRunPayload = db.prepare(
    `UPDATE extraction_runs SET payload_json = ? WHERE run_id = ?`
  )
  for (const row of runRows) {
    let parsed: unknown
    try {
      parsed = JSON.parse(row.payload_json)
    } catch {
      continue
    }
    if (!isPlainObject(parsed) || typeof parsed.firstPrompt !== 'string') continue
    const cleaned = extractHumanPromptPreview(parsed.firstPrompt, 240)
    if (cleaned === parsed.firstPrompt) continue
    if (cleaned) {
      parsed.firstPrompt = cleaned
    } else {
      delete parsed.firstPrompt
    }
    updateRunPayload.run(JSON.stringify(parsed), row.run_id)
  }

  // 4. Clean stored prompt trigger_preview values in session_injection_events
  const eventRows = db
    .query<{ id: number; trigger_preview: string }, []>(
      `SELECT id, trigger_preview
       FROM session_injection_events
       WHERE kind = 'prompt' AND trigger_preview != ''`
    )
    .all()

  const updateEventPreview = db.prepare(
    `UPDATE session_injection_events SET trigger_preview = ? WHERE id = ?`
  )
  for (const row of eventRows) {
    const cleaned = extractHumanPromptPreview(row.trigger_preview, 300)
    if (cleaned !== row.trigger_preview) {
      updateEventPreview.run(cleaned, row.id)
    }
  }
}
