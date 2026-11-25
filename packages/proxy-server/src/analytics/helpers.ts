import {
  getRunStatus,
  stripRecordEmbedding,
  type ExtractionRun,
  type ExtractionRunStatus,
  type InjectionStatus,
  type MemoryRecord,
  type RecordScope,
  type RecordType
} from '@claude-memory/core'
import { clampSafeNonNegativeInt } from '../sqlite-bm25.js'
import { stripInjectedAndMachineText } from '../text-sanitize.js'
import type { WireProvider } from '../wire-types.js'
import type { ClientKind, MeRecordPayload, MemoryVerdict } from './types.js'

export function normalizeProvider(raw: string | null | undefined): WireProvider {
  return raw === 'openai' ? 'openai' : 'anthropic'
}

export function normalizeNullableProvider(raw: string | null | undefined): WireProvider | null {
  if (raw === 'anthropic' || raw === 'openai') return raw
  return null
}

export function providerToClient(provider: string | null | undefined): ClientKind | null {
  if (provider === 'anthropic') return 'claude-code'
  if (provider === 'openai') return 'codex'
  return null
}

export function clientToProvider(client: string | null | undefined): WireProvider | null {
  if (client === 'claude-code' || client === 'anthropic') return 'anthropic'
  if (client === 'codex' || client === 'openai') return 'openai'
  return null
}

export function normalizeNullableText(raw: string | null | undefined): string | null {
  if (typeof raw !== 'string') return null
  const trimmed = raw.trim()
  return trimmed.length > 0 ? trimmed : null
}

export function sanitizePreviewText(raw: string | null | undefined, maxChars: number): string {
  if (typeof raw !== 'string' || raw.length === 0 || maxChars <= 0) return ''
  const stripped = stripInjectedAndMachineText(raw)
  const collapsed = stripped.replace(/\s+/g, ' ').trim()
  if (!collapsed) return ''
  return collapsed.length <= maxChars ? collapsed : collapsed.slice(0, maxChars)
}

export function formatFailureTriggerPreview(
  toolName: string,
  command: string,
  errorText: string
): string {
  const cleanTool = sanitizePreviewText(toolName, 40) || 'Bash'
  const cleanCmd = sanitizePreviewText(command, 120)
  const cleanErr = sanitizePreviewText(errorText, 180)
  const body = cleanCmd && cleanErr
    ? `${cleanTool}: ${cleanCmd} — ${cleanErr}`
    : cleanCmd
      ? `${cleanTool}: ${cleanCmd}`
      : cleanErr
        ? `${cleanTool}: ${cleanErr}`
        : cleanTool
  return body.length <= 300 ? body : body.slice(0, 300)
}

export function formatMeRecordPayload(record: MemoryRecord): MeRecordPayload {
  const clean = stripRecordEmbedding(record)
  return {
    ...clean,
    createdAt: clean.timestamp ?? 0,
    updatedAt: clean.timestamp ?? 0
  } as MeRecordPayload
}

export function normalizeRecordType(raw: string | null | undefined): RecordType {
  switch (raw) {
    case 'command':
    case 'error':
    case 'discovery':
    case 'procedure':
    case 'warning':
      return raw
    default:
      return 'discovery'
  }
}

export function normalizeNullableScope(raw: string | null | undefined): RecordScope | null {
  switch (raw) {
    case 'project':
    case 'environment':
    case 'global':
      return raw
    default:
      return null
  }
}

export function normalizeNullableVerdict(raw: string | null | undefined): MemoryVerdict | null {
  if (raw === 'helpful' || raw === 'unhelpful') return raw
  return null
}

export function computeEffectiveVerdict(
  autoVerdict: MemoryVerdict | null,
  userVerdict: MemoryVerdict | null
): MemoryVerdict | null {
  return userVerdict ?? autoVerdict ?? null
}

export function normalizeInjectionStatus(raw: string | null | undefined): InjectionStatus {
  switch (raw) {
    case 'injected':
    case 'no_matches':
    case 'empty_prompt':
    case 'trivial_prompt':
    case 'timeout':
    case 'error':
      return raw
    default:
      return 'no_matches'
  }
}

export function finiteOrNull(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

export interface ExtractionRunDenormColumns {
  status: ExtractionRunStatus
  createdCount: number
  updatedCount: number
  skippedCount: number
  totalTokens: number
}

/**
 * Computes denormalized query/aggregate columns for `extraction_runs` so listing,
 * status filtering, KPI aggregation, and pagination run strictly in SQL.
 * `totalTokens` is strictly `inputTokens + outputTokens` (never adding cache subsets).
 */
export function computeExtractionRunDenormColumns(
  run: Partial<ExtractionRun>,
  fallback: { recordCount?: number } = {}
): ExtractionRunDenormColumns {
  const recordCount = Number.isFinite(run.recordCount)
    ? clampSafeNonNegativeInt(run.recordCount as number, 0)
    : clampSafeNonNegativeInt(fallback.recordCount ?? 0, 0)
  const createdCount = Array.isArray(run.extractedRecordIds)
    ? run.extractedRecordIds.filter((v): v is string => typeof v === 'string' && v.length > 0).length
    : 0
  const updatedCount = Array.isArray(run.updatedRecordIds)
    ? run.updatedRecordIds.filter((v): v is string => typeof v === 'string' && v.length > 0).length
    : 0
  const skippedCount = clampSafeNonNegativeInt(run.skippedRecordCount ?? 0, 0)
  const status = getRunStatus({
    error: run.error,
    recordCount,
    failedRecordCount: run.failedRecordCount,
    skipReason: run.skipReason
  })
  const totalTokens = run.tokenUsage
    ? clampSafeNonNegativeInt(run.tokenUsage.inputTokens, 0)
      + clampSafeNonNegativeInt(run.tokenUsage.outputTokens, 0)
    : 0

  return {
    status,
    createdCount,
    updatedCount,
    skippedCount,
    totalTokens
  }
}
