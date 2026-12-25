import {
  formatRecordSnippet,
  getRecordCreatedTimestamp,
  getRecordSummary,
  getRunStatus,
  isTeamRecord,
  redactSecrets,
  stripRecordEmbedding,
  stripVardeWrappersForPreview,
  type ExtractionRun,
  type ExtractionRunStatus,
  type InjectionStatus,
  type MemoryRecord,
  type RecordScope,
  type RecordType
} from '@claude-memory/core'
import { clampSafeNonNegativeInt } from '../sqlite-bm25.js'
import {
  CODEX_WRAPPER_TAGS,
  MAX_PROMPT_PREVIEW_SCAN_CHARS,
  stripGeminiPromptBoilerplate,
  stripInjectedAndMachineText,
  stripTagBlocksLinear
} from '../text-sanitize.js'
import { isWireProvider, type WireProvider } from '../wire-types.js'
import type { ClientKind, MeRecordPayload, MemoryVerdict } from './types.js'

const LEADING_AGENTS_MD_HEADER_RE =
  /^(?:\s*(?:#+\s*AGENTS\.md\s+instructions[^\r\n]*|AGENTS\.md\s+instructions\s+for\b[^\r\n]*)(?:\r?\n|$))+/i
const LEADING_TYPE_PREFIX_RE = /^(?:command|error|discovery|procedure|warning)\s*:\s*/i

export interface ReadableMemoryContent {
  title: string
  details: string | null
  summary: string
}

export function normalizeProvider(raw: string | null | undefined): WireProvider {
  return normalizeNullableProvider(raw) ?? 'anthropic'
}

export function normalizeNullableProvider(raw: string | null | undefined): WireProvider | null {
  return isWireProvider(raw) ? raw : null
}

export function providerToClient(provider: string | null | undefined): ClientKind | null {
  if (provider === 'anthropic') return 'claude-code'
  if (provider === 'openai') return 'codex'
  if (provider === 'google') return 'antigravity'
  return null
}

export function clientToProvider(client: string | null | undefined): WireProvider | null {
  if (client === 'claude-code' || client === 'anthropic') return 'anthropic'
  if (client === 'codex' || client === 'openai') return 'openai'
  if (client === 'antigravity' || client === 'google') return 'google'
  return null
}

export function normalizeNullableText(raw: string | null | undefined): string | null {
  if (typeof raw !== 'string') return null
  const trimmed = raw.trim()
  return trimmed.length > 0 ? trimmed : null
}

/**
 * Extracts a clean human-readable project basename from any stored project
 * identifier (`repo:varde`, `/mnt/Programming/varde`, `github.com/org/ai-proxy`,
 * `C:\Users\dev\app`). Returns `''` when empty or path-less.
 */
export function extractProjectDisplayName(raw: string | null | undefined): string {
  if (typeof raw !== 'string') return ''
  let s = raw.trim().replace(/^repo:/i, '').trim()
  if (!s) return ''
  s = s.replace(/[\\/]+$/, '').trim()
  if (!s) return ''
  if (s.includes('/') || s.includes('\\')) {
    const parts = s.split(/[\\/]+/).filter(Boolean)
    return parts.length > 0 ? parts[parts.length - 1]!.trim() : ''
  }
  return s
}

export function sanitizePreviewText(raw: string | null | undefined, maxChars: number): string {
  if (typeof raw !== 'string' || raw.length === 0 || maxChars <= 0) return ''
  const stripped = stripInjectedAndMachineText(stripGeminiPromptBoilerplate(raw))
  const collapsed = redactSecrets(stripped).replace(/\s+/g, ' ').trim()
  if (!collapsed) return ''
  return collapsed.length <= maxChars ? collapsed : collapsed.slice(0, maxChars)
}

export function stripTypePrefix(text: string): string {
  if (!text) return ''
  return text.trim().replace(LEADING_TYPE_PREFIX_RE, '').trim()
}

function safeSliceUtf16(text: string, maxUnits: number): string {
  if (maxUnits <= 0) return ''
  if (text.length <= maxUnits) return text
  let end = maxUnits
  const lastCode = text.charCodeAt(end - 1)
  if (lastCode >= 0xd800 && lastCode <= 0xdbff) {
    end -= 1
  }
  return text.slice(0, end)
}

export function truncateAtWord(text: string, maxChars: number): string {
  if (!text || maxChars <= 0) return ''
  const normalized = text.replace(/\s+/g, ' ').trim()
  if (!normalized) return ''
  if (normalized.length <= maxChars) return normalized
  if (maxChars === 1) return '…'

  const budget = maxChars - 1
  const minWordBoundary = Math.floor(budget * 0.5)
  let candidate: string
  if (/\s/.test(normalized[budget]!)) {
    candidate = safeSliceUtf16(normalized, budget).trimEnd()
  } else {
    const slice = safeSliceUtf16(normalized, budget)
    const lastSpace = slice.lastIndexOf(' ')
    // Back up to a word boundary unless doing so would discard >50% of the budget
    // (e.g. "fix <300-char URL>" shouldn't collapse to "fix…").
    candidate = lastSpace >= minWordBoundary && lastSpace > 0
      ? slice.slice(0, lastSpace).trimEnd()
      : slice.trimEnd()
  }
  const cleaned = candidate.replace(/[,;:|]+$/, '').trimEnd()
  return `${cleaned || candidate}…`
}

/**
 * Strips Codex and CLI instruction wrapper boilerplate (`<INSTRUCTIONS>`,
 * `<environment_context>`, `<user_instructions>`, `<permissions instructions>`,
 * `<collaboration_mode>`, and leading `AGENTS.md instructions` headers) before
 * sanitizing and truncating cleanly at a word boundary.
 * Bounds scan size to `MAX_PROMPT_PREVIEW_SCAN_CHARS` (64 KiB) and uses an O(n)
 * linear `indexOf` tag scanner so adversarial inputs cannot cause quadratic scans.
 * Returns `''` when the input consisted solely of boilerplate.
 */
export function extractHumanPromptPreview(
  raw: string | null | undefined,
  maxChars = 240,
  options?: { clipped?: boolean }
): string {
  if (typeof raw !== 'string' || raw.length === 0 || maxChars <= 0) return ''
  const redacted = redactSecrets(raw)
  const wasClipped = options?.clipped === true || redacted.length > MAX_PROMPT_PREVIEW_SCAN_CHARS
  const bounded = redacted.length > MAX_PROMPT_PREVIEW_SCAN_CHARS
    ? safeSliceUtf16(redacted, MAX_PROMPT_PREVIEW_SCAN_CHARS)
    : redacted
  let cleaned = stripTagBlocksLinear(bounded, {
    exactTags: CODEX_WRAPPER_TAGS,
    stripUnclosed: true,
    replacement: '\n'
  })
  cleaned = stripInjectedAndMachineText(stripGeminiPromptBoilerplate(cleaned))
  cleaned = cleaned.replace(LEADING_AGENTS_MD_HEADER_RE, '')
  cleaned = stripVardeWrappersForPreview(cleaned, { clipped: wasClipped })
  const collapsed = cleaned.replace(/\s+/g, ' ').trim()
  if (!collapsed) return ''
  return truncateAtWord(collapsed, maxChars)
}

/**
 * Shared read-time cleaner for already-persisted human prompt previews
 * (`session_history.first_prompt`, `extraction_runs.first_prompt`,
 * `session_injection_events.trigger_preview`). Enables clipped Varde cleanup
 * ONLY when the stored string actually shows truncation (trailing `…` or
 * reaching the stored length cap) so short intact literal quotations survive.
 */
export function readStoredHumanPromptPreview(
  raw: string | null | undefined,
  maxChars = 240
): string {
  if (typeof raw !== 'string' || raw.length === 0 || maxChars <= 0) return ''
  const trimmed = raw.trim()
  if (!trimmed) return ''
  const clipped = trimmed.endsWith('…') || trimmed.length >= maxChars
  return extractHumanPromptPreview(raw, maxChars, { clipped })
}

function normalizeInline(raw: string | null | undefined): string {
  if (typeof raw !== 'string' || raw.length === 0) return ''
  return raw.replace(/\s+/g, ' ').trim()
}

function joinDetails(parts: Array<string | null | undefined>): string | null {
  const clean = parts.filter((part): part is string => typeof part === 'string' && part.length > 0)
  return clean.length > 0 ? clean.join(' · ') : null
}

function formatWarningHeadline(rawAvoid: string): string {
  const cleaned = stripTypePrefix(normalizeInline(rawAvoid))
  if (!cleaned) return ''
  if (/^(?:avoid|don['’]t|do not|never)\b/i.test(cleaned)) {
    return cleaned
  }
  return `Avoid: ${cleaned}`
}

/**
 * Formats any MemoryRecord into clean, full, human-readable `title`, `details`,
 * and `summary` without repeating leading type prefixes (`discovery:`, etc.) or
 * chopping mid-word.
 */
export function formatReadableMemory(record: MemoryRecord): ReadableMemoryContent {
  let title = ''
  let details: string | null = null

  switch (record.type) {
    case 'discovery': {
      title = stripTypePrefix(normalizeInline(record.what))
      const evidence = normalizeInline(record.evidence)
      const where = normalizeInline(record.where)
      const parts: string[] = []
      if (evidence && evidence !== title) parts.push(evidence)
      if (where && where !== title && !evidence.includes(where)) {
        parts.push(`Where: ${where}`)
      }
      details = joinDetails(parts)
      if (!title && where) title = stripTypePrefix(where)
      break
    }
    case 'error': {
      title = normalizeInline(record.errorText)
      const resolution = normalizeInline(record.resolution)
      const cause = normalizeInline(record.cause)
      const parts: string[] = []
      if (resolution) parts.push(`Fix: ${resolution}`)
      if (cause && cause !== resolution) parts.push(`Cause: ${cause}`)
      details = joinDetails(parts)
      break
    }
    case 'warning': {
      title = formatWarningHeadline(record.avoid)
      const useInstead = normalizeInline(record.useInstead)
      const reason = normalizeInline(record.reason)
      const parts: string[] = []
      if (useInstead) parts.push(`Use instead: ${useInstead}`)
      if (reason && reason !== useInstead) parts.push(`Why: ${reason}`)
      details = joinDetails(parts)
      if (!title && useInstead) title = `Use ${stripTypePrefix(useInstead)}`
      break
    }
    case 'procedure': {
      title = stripTypePrefix(normalizeInline(record.name))
      const prereqs = Array.isArray(record.prerequisites)
        ? record.prerequisites.map(p => normalizeInline(p)).filter(Boolean)
        : []
      const steps = Array.isArray(record.steps)
        ? record.steps.map(s => normalizeInline(s)).filter(Boolean)
        : []
      const verification = normalizeInline(record.verification)
      const parts: string[] = []
      if (prereqs.length > 0) parts.push(`Requires: ${prereqs.join(', ')}`)
      if (steps.length > 0) {
        parts.push(
          steps.length === 1
            ? steps[0]!
            : steps.map((step, i) => `${i + 1}. ${step}`).join(' ')
        )
      }
      if (verification) parts.push(`Verify: ${verification}`)
      details = joinDetails(parts)
      break
    }
    case 'command': {
      title = stripTypePrefix(normalizeInline(record.command))
      const intent = normalizeInline(record.context?.intent)
      const resolution = normalizeInline(record.resolution)
      const parts: string[] = []
      if (intent && intent !== title) parts.push(intent)
      if (resolution && resolution !== title && resolution !== intent) parts.push(resolution)
      details = joinDetails(parts)
      break
    }
  }

  if (!title) {
    title = stripTypePrefix(
      normalizeInline(getRecordSummary(record) || formatRecordSnippet(record) || '')
    ) || record.id
  }

  const summary = details ? `${title} — ${details}` : title
  return { title, details, summary }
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
  const readable = formatReadableMemory(record)
  return {
    ...clean,
    ...(isTeamRecord(record) ? { kind: 'team' } : {}),
    title: readable.title,
    details: readable.details,
    createdAt: getRecordCreatedTimestamp(clean) ?? 0,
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
