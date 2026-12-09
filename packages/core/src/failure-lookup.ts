import { extractErrorSignals, formatRecordSnippet, stripNoiseWords } from './context.js'
import { isPlainObject } from './parsing.js'
import { systemClock, type Clock, type MemoryBm25Store } from './ports.js'
import { truncateText } from './shared.js'
import type { HybridSearchResult, MemoryRecord } from './types.js'

export interface FailureEventPayload {
  tool_name?: string
  tool_input?: unknown
  error?: string
  tool_response?: unknown
  tool_use_id?: string
  is_interrupt?: boolean
}

export const MAX_FAILURE_MATCHES = 2
export const MIN_EXACT_RECURRENCE_CHARS = 20
const MAX_RAW_DIAGNOSTIC_CHARS = 16_384
const HIGH_SIGNAL_CODE_REGEX = /\b(?:SQLITE_[A-Z_]+|ERR_[A-Z0-9_]+|ORA-\d{5}|HTTP\s*[45]\d{2}|TS\d{4,5}|ENOENT|EACCES|EADDRINUSE|ECONNREFUSED|ECONNRESET|ETIMEDOUT|ENOMEM|EPIPE|EROFS|SIGSEGV|SIGKILL|OOM)\b/
const SOURCE_LOCATION_PREFIX_RE = /^\s*(?:[a-zA-Z]:)?[^\s:()]+(?::\d+(?::\d+)?\s*(?:-|–|:)\s+|\(\d+,\d+\)\s*:\s+)/
const MULTILINE_ERROR_HEADER_RE = /^(?:error:\s*expect\(|assertionerror\b|the following filters did not match)|[{[]\s*$/i
const HTTP_STATUS_PLACEHOLDER_PREFIX = '\u0000httpstatus'

const GENERIC_FAILURE_TOKENS = new Set([
  'about', 'after', 'all', 'also', 'and', 'any', 'are', 'because', 'been', 'before',
  'being', 'between', 'both', 'but', 'can', 'could', 'did', 'does', 'doing', 'done',
  'down', 'during', 'each', 'else', 'even', 'every', 'first', 'for', 'from', 'get',
  'getting', 'had', 'has', 'have', 'having', 'here', 'how', 'into', 'its', 'just',
  'keep', 'last', 'like', 'make', 'many', 'may', 'more', 'most', 'must', 'need',
  'needs', 'new', 'next', 'now', 'off', 'old', 'one', 'only', 'onto', 'other',
  'our', 'out', 'over', 'own', 'same', 'see', 'set', 'setting', 'should', 'show',
  'since', 'some', 'still', 'such', 'take', 'than', 'that', 'the', 'their', 'them',
  'then', 'there', 'these', 'they', 'this', 'those', 'through', 'too', 'two',
  'under', 'until', 'use', 'used', 'using', 'very', 'want', 'was', 'way', 'were',
  'what', 'when', 'where', 'which', 'while', 'who', 'why', 'will', 'with', 'without',
  'work', 'working', 'would', 'your',
  'add', 'app', 'arg', 'args', 'array', 'async', 'await', 'awk', 'bash', 'bin',
  'bool', 'boolean', 'build', 'call', 'cannot', 'cat', 'change', 'check', 'class',
  'client', 'close', 'cmd', 'code', 'command', 'config', 'const', 'create', 'creating',
  'current', 'data', 'date', 'debug', 'default', 'delete', 'denied', 'dev', 'dev/null',
  'dir', 'directory', 'echo', 'empty', 'enable', 'end', 'entry', 'env', 'err',
  'error', 'etc', 'eval', 'exec', 'exit', 'exited', 'expected', 'export', 'fail',
  'failed', 'failure', 'false', 'fetch', 'field', 'file', 'files', 'find', 'fix',
  'flag', 'format', 'found', 'func', 'function', 'global', 'grep', 'head', 'help',
  'home', 'host', 'http', 'https', 'import', 'index', 'info', 'init', 'input',
  'install', 'instead', 'int', 'invalid', 'item', 'items', 'json', 'key', 'keys',
  'kill', 'len', 'length', 'let', 'line', 'lines', 'list', 'load', 'local', 'log',
  'logs', 'main', 'match', 'message', 'method', 'missing', 'mnt', 'mode', 'module',
  'move', 'name', 'node', 'none', 'not', 'null', 'num', 'number', 'obj', 'object',
  'open', 'opt', 'option', 'options', 'output', 'package', 'param', 'params', 'parse',
  'pass', 'path', 'paths', 'permission', 'port', 'print', 'proc', 'process', 'project',
  'read', 'reading', 'remove', 'req', 'request', 'res', 'response', 'result', 'return',
  'returned', 'root', 'run', 'running', 'save', 'script', 'sed', 'send', 'server',
  'service', 'shell', 'size', 'sleep', 'sort', 'src', 'start', 'state', 'status',
  'stderr', 'stdin', 'stdout', 'step', 'stop', 'str', 'string', 'sudo', 'sync',
  'sys', 'system', 'tail', 'target', 'task', 'temp', 'test', 'tests', 'text', 'time',
  'timeout', 'tmp', 'token', 'tokens', 'tool', 'traceback', 'true', 'try', 'type',
  'types', 'unable', 'undefined', 'uniq', 'unknown', 'update', 'url', 'user', 'usr',
  'val', 'value', 'values', 'var', 'version', 'wait', 'warn', 'warning', 'which',
  'write', 'writing', 'xargs', 'zero'
])

const NON_TECHNICAL_DENIAL_REGEX = /permission for this command was denied|user doesn't want to proceed|tool_use_error|hook rejected|interrupted by user|elided a [\d,]+-char tool result|tool call did not complete|the turn was ended/i
const BENIGN_NO_MATCH_COMMAND_REGEX = /^\s*(?:cd\s+[^;&|]+&&\s*|cd\s+[^;&|]+;\s*)?(?:git\s+grep|grep|egrep|fgrep|rg|diff|cmp|test|\[|ls|sed|head|tail|cat)\b/
const DIAGNOSTIC_FAILURE_HINT_REGEX = /\b(?:error|exception|failed|fatal|traceback|panic|refused|timed?\s*out|not found|no such file|no matches found|no space left|assertion failed|address already in use|broken pipe|connection closed|connection reset|cannot|permission denied|syntaxerror|typeerror|referenceerror|module not found|command not found|segfault|killed|oom|conflict|locked)\b/i
const LEADING_EXIT_CODE_REGEX = /^\s*Exit code \d+\s*(?:\r?\n|$)/i

export interface FailureSignature {
  command: string
  errorText: string
  /** Bounded diagnostic output text normalized during exact-recurrence verification. */
  rawDiagnostic?: string
  query: string
  distinctiveTokens: Set<string>
  errorTokens: Set<string>
  errorCodes: Set<string>
}

export interface FailureLookupResult {
  matches: HybridSearchResult[]
  records: MemoryRecord[]
  context: string | null
  durationMs: number
  signature: FailureSignature | null
}

export function extractTextFromUnknown(value: unknown): string {
  if (typeof value === 'string') return value
  if (!value || typeof value !== 'object') return ''
  if (Array.isArray(value)) {
    return value.map(extractTextFromUnknown).filter(Boolean).join('\n')
  }
  const obj = value as Record<string, unknown>
  const parts: string[] = []
  for (const key of ['error', 'stderr', 'message', 'content', 'output', 'stdout', 'text']) {
    if (typeof obj[key] === 'string' && obj[key].trim()) {
      parts.push(obj[key] as string)
    }
  }
  return parts.join('\n')
}

export function tokenizeDistinctive(text: string): Set<string> {
  const raw = text
    .toLowerCase()
    .match(/[a-z0-9_]{3,}/g) ?? []
  const result = new Set<string>()
  for (const token of raw) {
    const cleaned = token.replace(/^_+|_+$/g, '')
    if (cleaned.length < 3) continue
    if (/^\d+$/.test(cleaned)) continue
    if (GENERIC_FAILURE_TOKENS.has(cleaned)) continue
    result.add(cleaned)
  }
  return result
}

export function extractErrorCodes(text: string): Set<string> {
  const matches = text.match(new RegExp(HIGH_SIGNAL_CODE_REGEX.source, 'g')) ?? []
  return new Set(matches.map(m => m.toLowerCase()))
}

export function buildRecordProblemText(record: MemoryRecord): string {
  const entities = record.entities?.join(' ') ?? ''
  switch (record.type) {
    case 'error':
      return [record.errorText, record.errorType, record.cause ?? '', entities].filter(Boolean).join(' ')
    case 'warning':
      return [record.avoid, entities].filter(Boolean).join(' ')
    case 'command':
      return [record.command, record.context?.intent ?? '', entities].filter(Boolean).join(' ')
    case 'discovery':
      return [record.what, record.where, entities].filter(Boolean).join(' ')
    case 'procedure':
      return [record.name, entities].filter(Boolean).join(' ')
  }
}

/**
 * Canonicalizes failure lines and live stderr/stdout for exact-recurrence matching:
 * strips leading `path:line:col - ` / `path(line,col): ` locations per line, lowercases,
 * masks UUIDs, hex addresses/hashes, random `/tmp/...` suffixes, and digit runs, and
 * collapses whitespace.
 */
export function normalizeFailureText(text: string): string {
  if (!text) return ''
  const strippedLines = text
    .split(/\r?\n/)
    .map(line => line.replace(SOURCE_LOCATION_PREFIX_RE, '').trim())
    .filter(Boolean)
  if (strippedLines.length === 0) return ''
  const httpStatuses: string[] = []
  return strippedLines
    .join(' ')
    .toLowerCase()
    .replace(/\bhttp\s+([1-5]\d\d)\b/g, (_match, code: string) => {
      const idx = httpStatuses.length
      httpStatuses.push(code)
      return `http ${HTTP_STATUS_PLACEHOLDER_PREFIX}_${idx}_`
    })
    .replace(/\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b/g, '#')
    .replace(/\b0x[0-9a-f]+\b/g, '#')
    .replace(/(\/tmp\/[a-z0-9._-]*-)[a-z0-9]{5,}\b/g, '$1#')
    .replace(/\b(?:[0-9a-f]{16,}|(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{8,})\b/g, '#')
    .replace(/\d+/g, '#')
    .replace(new RegExp(`${HTTP_STATUS_PLACEHOLDER_PREFIX}_#_(?=\\b|\\W|$)`, 'g'), () => httpStatuses.shift() ?? '#')
    .replace(/\s+/g, ' ')
    .trim()
}

/**
 * Extracts the normalized error-signature needle from an `error` record.
 * Uses the first non-empty line of `errorText`, or up to 5 non-empty lines when
 * line 1 is a generic test assertion header or opens a multiline JSON error envelope
 * (so concrete expected/received or inner error code fields must match).
 */
export function extractRecordFailureNeedle(record: MemoryRecord): string {
  if (record.type !== 'error' || typeof record.errorText !== 'string') return ''
  const lines = record.errorText
    .split(/\r?\n/)
    .map(line => line.trim())
    .filter(Boolean)
  if (lines.length === 0) return ''
  const sample = MULTILINE_ERROR_HEADER_RE.test(lines[0]!) && lines.length > 1
    ? lines.slice(0, 5).join('\n')
    : lines[0]!
  return normalizeFailureText(sample)
}

export function extractFailureSignature(
  payload: FailureEventPayload | Record<string, unknown>
): FailureSignature | null {
  if (!isPlainObject(payload)) return null
  if (payload.is_interrupt === true) return null

  const toolInput = isPlainObject(payload.tool_input) ? payload.tool_input : {}
  const command = typeof toolInput.command === 'string' ? toolInput.command.trim() : ''
  const rawError = [
    typeof payload.error === 'string' ? payload.error : '',
    extractTextFromUnknown(payload.tool_response)
  ].filter(Boolean).join('\n').trim()

  if (!rawError && !command) return null
  if (NON_TECHNICAL_DENIAL_REGEX.test(rawError)) return null

  let diagnosticBody = rawError.replace(LEADING_EXIT_CODE_REGEX, '').trim()
  if (!diagnosticBody) return null

  // Unwrap JSON error envelopes (e.g. Codex custom_tool_call_output) so escaped quotes
  // do not break exact-recurrence substring matching.
  if (diagnosticBody.startsWith('{') && diagnosticBody.endsWith('}') && diagnosticBody.length <= MAX_RAW_DIAGNOSTIC_CHARS) {
    try {
      const parsed = JSON.parse(diagnosticBody) as unknown
      const unwrapped = extractTextFromUnknown(parsed).trim()
      if (unwrapped) diagnosticBody = unwrapped
    } catch {
      // Keep raw diagnosticBody when not valid JSON.
    }
  }

  const errorSignals = extractErrorSignals(stripNoiseWords(diagnosticBody))
  const errorCodes = extractErrorCodes(diagnosticBody.slice(0, 1500))
  if (
    errorSignals.length === 0
    && errorCodes.size === 0
    && (
      BENIGN_NO_MATCH_COMMAND_REGEX.test(command)
      || !DIAGNOSTIC_FAILURE_HINT_REGEX.test(diagnosticBody)
    )
  ) {
    return null
  }

  const focusedError = errorSignals.length > 0
    ? errorSignals.slice(0, 2).join(' ')
    : truncateText(diagnosticBody.split(/\r?\n/).slice(-4).join(' '), 220)

  const commandHead = command ? truncateText(command.split(/\r?\n/)[0], 120) : ''
  const query = truncateText([focusedError, commandHead].filter(Boolean).join(' ').trim(), 320)
  if (!query) return null

  const errorTokens = tokenizeDistinctive(focusedError)
  const distinctiveTokens = errorTokens
  if (distinctiveTokens.size === 0 && errorCodes.size === 0) return null

  return {
    command: commandHead,
    errorText: focusedError,
    rawDiagnostic: diagnosticBody.length > MAX_RAW_DIAGNOSTIC_CHARS
      ? `${diagnosticBody.slice(0, MAX_RAW_DIAGNOSTIC_CHARS / 2)}\n${diagnosticBody.slice(-MAX_RAW_DIAGNOSTIC_CHARS / 2)}`
      : diagnosticBody,
    query,
    distinctiveTokens,
    errorTokens,
    errorCodes
  }
}

export function scoreAndVerifyFailureHits(
  rawHits: HybridSearchResult[],
  signature: FailureSignature,
  options: {
    projectSet: ReadonlySet<string>
    suppressedIds?: ReadonlySet<string>
    currentSessionId?: string
    minBm25Score?: number
    maxMatches?: number
    normalizeProject?: (project: string) => string
  }
): HybridSearchResult[] {
  const maxMatches = options.maxMatches ?? MAX_FAILURE_MATCHES
  const suppressedIds = options.suppressedIds ?? new Set<string>()
  const currentSessionId = options.currentSessionId?.trim() || undefined
  const normalizeProject = options.normalizeProject ?? ((p: string) => p)

  const normalizedLiveOutput = normalizeFailureText(signature.rawDiagnostic ?? signature.errorText)
  if (normalizedLiveOutput.length < MIN_EXACT_RECURRENCE_CHARS) return []

  const verified: Array<{ hit: HybridSearchResult; isProject: boolean; bm25: number }> = []
  for (const hit of rawHits) {
    if (hit.record.type !== 'error') continue
    if (suppressedIds.has(hit.record.id)) continue
    if (currentSessionId && hit.record.sourceSessionId === currentSessionId) continue

    const needle = extractRecordFailureNeedle(hit.record)
    if (needle.length < MIN_EXACT_RECURRENCE_CHARS) continue
    if (!normalizedLiveOutput.includes(needle)) continue

    const isProject = Boolean(
      hit.record.scope === 'project'
      && hit.record.project
      && options.projectSet.has(normalizeProject(hit.record.project))
    )
    const bm25 = hit.bm25Score ?? hit.score ?? 0
    verified.push({
      hit: {
        ...hit,
        score: bm25
      },
      isProject,
      bm25
    })
  }

  verified.sort((a, b) => {
    if (a.isProject !== b.isProject) return a.isProject ? -1 : 1
    return b.bm25 - a.bm25
  })
  return verified.slice(0, maxMatches).map(item => item.hit)
}

export function formatFailureMatchesContext(records: MemoryRecord[]): string | null {
  if (records.length === 0) return null
  const lines = [
    '<known-failure-matches>',
    'Known fixes/warnings from memory matching this command failure (verify against current state):',
    ...records.map(record => `- ${formatRecordSnippet(record) ?? record.id}`),
    '</known-failure-matches>'
  ]
  return lines.join('\n')
}

export interface LookupFailureMemoriesInput {
  payload: FailureEventPayload | Record<string, unknown>
  project?: string
  ancestorProjects?: string[]
  linkedWorkspaces?: string[]
  onlySharedScopes?: boolean
  suppressedIds?: ReadonlySet<string>
  currentSessionId?: string
  minBm25Score?: number
  maxMatches?: number
  maxTimestamp?: number
  signal?: AbortSignal
  normalizeProject?: (project: string) => string
}

export async function lookupFailureMemoriesCore(
  input: LookupFailureMemoriesInput,
  store: MemoryBm25Store,
  clock: Clock = systemClock
): Promise<FailureLookupResult> {
  const startedAt = clock.now()
  if (input.signal?.aborted) {
    return { matches: [], records: [], context: null, durationMs: clock.now() - startedAt, signature: null }
  }
  const signature = extractFailureSignature(input.payload)
  if (!signature) {
    return { matches: [], records: [], context: null, durationMs: clock.now() - startedAt, signature: null }
  }

  const normalizeProject = input.normalizeProject ?? ((p: string) => p)
  const projectSet = new Set([
    ...(input.project ? [normalizeProject(input.project)] : []),
    ...(input.ancestorProjects ?? []).map(normalizeProject),
    ...(input.linkedWorkspaces ?? []).map(normalizeProject)
  ])

  const rawHits = await store.bm25Search({
    query: signature.query,
    limit: 12,
    project: input.project,
    ancestorProjects: input.ancestorProjects,
    linkedWorkspaces: input.linkedWorkspaces,
    includeGlobal: true,
    onlySharedScopes: input.onlySharedScopes,
    types: ['error'],
    excludeDeprecated: true,
    maxTimestamp: input.maxTimestamp,
    includeEmbeddings: false,
    signal: input.signal
  })

  const selected = scoreAndVerifyFailureHits(rawHits, signature, {
    projectSet,
    suppressedIds: input.suppressedIds,
    currentSessionId: input.currentSessionId,
    minBm25Score: input.minBm25Score,
    maxMatches: input.maxMatches,
    normalizeProject
  })
  const records = selected.map(item => item.record)
  const context = formatFailureMatchesContext(records)

  return {
    matches: selected,
    records,
    context,
    durationMs: clock.now() - startedAt,
    signature
  }
}
