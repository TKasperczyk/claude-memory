import { extractErrorSignals, formatProvenanceBracket, formatRecordSnippet, stripNoiseWords } from './context.js'
import { isPlainObject } from './parsing.js'
import { systemClock, type Clock, type MemoryBm25Store } from './ports.js'
import { truncateText } from './shared.js'
import { isTeamRecord } from './team-record.js'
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
const MAX_RAW_COMMAND_CHARS = 4_096
const HIGH_SIGNAL_CODE_REGEX = /\b(?:SQLITE_[A-Z_]+|ERR_[A-Z0-9_]+|ORA-\d{5}|HTTP(?:\/\d(?:\.\d)?|\s+(?:ERROR|STATUS))?\s*[:=]?\s*[45]\d{2}|TS\d{4,5}|ENOENT|EACCES|EADDRINUSE|ECONNREFUSED|ECONNRESET|ETIMEDOUT|ENOMEM|EPIPE|EROFS|SIGSEGV|SIGKILL|OOM)\b/i
const SOURCE_LOCATION_PREFIX_RE = /^\s*(?:[a-zA-Z]:)?([^\s:()]+)(?::\d+(?::\d+)?\s*(?:-|–|:)\s+|\(\d+,\d+\)\s*:\s+)/
const MULTILINE_ERROR_HEADER_RE = /^(?:error:\s*expect\(|assertionerror\b|the following filters did not match)|[{[]\s*$/i
const STACK_TRACE_HEADER_RE = /^(?:traceback \(most recent call last\):|stack trace:?|unhandled exception:?|exception in thread\s+"[^"]+":?)$/i
const STACK_FRAME_LINE_RE = /^(?:file\s+"?.+",\s*line\s+\d+|at\s+\S|\^+~*$|during handling of the above exception|the above exception was the direct cause)/i
const CONCRETE_EXCEPTION_TYPE_RE = /^[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Warning|Interrupt|Exit|Panic)\b/
const IPV4_HOST_ONLY_RE = /^(?:\d{1,3}\.){3}\d{1,3}$/
const BRACKETED_IPV6_HOST_ONLY_RE = /^\[[0-9a-f:]*:[0-9a-f:]+\]$/i
const IPV4_ENDPOINT_SRC = String.raw`\b(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?\b`
const IPV6_ENDPOINT_SRC = String.raw`(?:\[[0-9a-f:]*:[0-9a-f:]+\](?::\d{1,5})?|(?<![0-9a-f:])(?:[0-9a-f]{1,4})?::(?:[0-9a-f]{1,4}(?::[0-9a-f]{1,4})*)?(?::\d{1,5})?)`
const HTTP_STATUS_LITERAL_SRC = String.raw`\bhttp(?:\/\d(?:\.\d)?|\s+(?:error|status))?\s*[:=]?\s*[1-5]\d\d\b`
const PRESERVED_DIAGNOSTIC_LITERAL_RE = new RegExp(
  `${HTTP_STATUS_LITERAL_SRC}|${IPV6_ENDPOINT_SRC}|${IPV4_ENDPOINT_SRC}`,
  'g'
)
const ENDPOINT_IN_NEEDLE_RE = new RegExp(`${IPV6_ENDPOINT_SRC}|${IPV4_ENDPOINT_SRC}`)
const URL_HOST_RE = /\bhttps?:\/\/([a-z0-9.-]+(?:\.[a-z0-9-]+)+)(?::\d+)?(?:[/?#\s]|$)/i
const SPECIFIC_PATH_IN_NEEDLE_RE = /(?:^|[\s'"`(])\/[a-z0-9._-]+\/[a-z0-9._/-]+/i
const ALNUM_CHAR_RE = /[a-z0-9]/
const HOST_BOUNDARY_CHAR_RE = /[a-z0-9._-]/
const TOOL_BOUNDARY_CHAR_RE = /[a-z0-9_-]/
const LITERAL_PLACEHOLDER_PREFIX = '\u0000lit'
const GENERIC_RUNTIME_TOOLS = new Set([
  'python', 'python3', 'py', 'node', 'nodejs', 'bun', 'deno', 'bash', 'sh', 'zsh', 'fish',
  'curl', 'wget', 'http', 'ssh', 'scp', 'rsync', 'git', 'npm', 'npx', 'pnpm', 'yarn',
  'pip', 'pip3', 'uv', 'uvx', 'tsx', 'ts-node', 'tsc', 'vitest', 'jest', 'pytest', 'mocha',
  'cargo', 'rustc', 'go', 'make', 'cmake', 'gcc', 'clang', 'java', 'javac', 'mvn', 'gradle',
  'dotnet', 'ruby', 'bundle', 'php', 'composer', 'docker', 'sudo', 'env', 'timeout', 'nice',
  'time', 'xargs', 'find', 'grep', 'rg', 'awk', 'sed'
])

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
  /** Bounded multiline command text used for contextual corroboration (preserves heredocs/args). */
  rawCommand?: string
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
  const matches = text.match(new RegExp(HIGH_SIGNAL_CODE_REGEX.source, 'gi')) ?? []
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

function stripSourceLocationPrefix(line: string): string {
  const match = SOURCE_LOCATION_PREFIX_RE.exec(line)
  if (!match) return line.trim()
  const prefixTarget = match[1] ?? ''
  if (IPV4_HOST_ONLY_RE.test(prefixTarget) || BRACKETED_IPV6_HOST_ONLY_RE.test(prefixTarget)) {
    return line.trim()
  }
  return line.slice(match[0].length).trim()
}

/**
 * Canonicalizes failure lines and live stderr/stdout for exact-recurrence matching:
 * strips leading `path:line:col - ` / `path(line,col): ` locations per line (without
 * stripping leading IPv4/IPv6 host:port prefixes), lowercases, preserves HTTP status
 * codes and IP endpoints in one pass, masks UUIDs, hex addresses/hashes, random
 * `/tmp/...` suffixes, and digit runs, and collapses whitespace.
 */
export function normalizeFailureText(text: string): string {
  if (!text) return ''
  const strippedLines = text
    .split(/\r?\n/)
    .map(stripSourceLocationPrefix)
    .filter(Boolean)
  if (strippedLines.length === 0) return ''
  const preservedLiterals: string[] = []
  const stashLiteral = (match: string): string => {
    const idx = preservedLiterals.length
    preservedLiterals.push(match)
    return `${LITERAL_PLACEHOLDER_PREFIX}_${idx}_`
  }
  return strippedLines
    .join(' ')
    .toLowerCase()
    .replace(PRESERVED_DIAGNOSTIC_LITERAL_RE, stashLiteral)
    .replace(/\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b/g, '#')
    .replace(/\b0x[0-9a-f]+\b/g, '#')
    .replace(/(\/tmp\/[a-z0-9._-]*-)[a-z0-9]{5,}\b/g, '$1#')
    .replace(/\b(?:[0-9a-f]{16,}|(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{8,})\b/g, '#')
    .replace(/\d+/g, '#')
    .replace(new RegExp(`${LITERAL_PLACEHOLDER_PREFIX}_#_(?=\\b|\\W|$)`, 'g'), () => preservedLiterals.shift() ?? '#')
    .replace(/\s+/g, ' ')
    .trim()
}

function isConcreteDiagnosticLine(trimmed: string): boolean {
  return (
    CONCRETE_EXCEPTION_TYPE_RE.test(trimmed)
    || DIAGNOSTIC_FAILURE_HINT_REGEX.test(trimmed)
    || HIGH_SIGNAL_CODE_REGEX.test(trimmed)
  )
}

function selectConcreteTracebackLine(rawLines: string[]): string | null {
  for (let i = rawLines.length - 1; i >= 0; i -= 1) {
    const raw = rawLines[i]!
    const trimmed = raw.trim()
    if (!trimmed) continue
    if (STACK_TRACE_HEADER_RE.test(trimmed)) continue
    if (STACK_FRAME_LINE_RE.test(trimmed)) continue
    if (/^\s+/.test(raw)) continue
    if (!isConcreteDiagnosticLine(trimmed)) continue
    return trimmed
  }
  return null
}

/**
 * Extracts the normalized error-signature needle from an `error` record.
 * Uses the first non-empty line of `errorText`, skips generic stack-trace headers
 * and stack-frame lines (selecting the trailing concrete diagnostic line instead of
 * matching on `Traceback (most recent call last):` or arbitrary trailing stdout), or
 * includes up to 5 non-empty lines when line 1 is a generic test assertion header or
 * opens a multiline JSON error envelope.
 */
export function extractRecordFailureNeedle(record: MemoryRecord): string {
  if (record.type !== 'error' || typeof record.errorText !== 'string') return ''
  const rawLines = record.errorText
    .split(/\r?\n/)
    .filter(line => line.trim().length > 0)
  if (rawLines.length === 0) return ''
  const firstTrimmed = rawLines[0]!.trim()
  if (STACK_TRACE_HEADER_RE.test(firstTrimmed) || STACK_FRAME_LINE_RE.test(firstTrimmed)) {
    const concrete = selectConcreteTracebackLine(rawLines)
    return concrete ? normalizeFailureText(concrete) : ''
  }
  const lines = rawLines.map(line => line.trim())
  const sample = MULTILINE_ERROR_HEADER_RE.test(firstTrimmed) && lines.length > 1
    ? lines.slice(0, 5).join('\n')
    : firstTrimmed
  return normalizeFailureText(sample)
}

function containsBoundedToken(haystack: string, token: string, boundaryCharRe: RegExp): boolean {
  if (!token || !haystack) return false
  let pos = 0
  while (pos <= haystack.length - token.length) {
    const idx = haystack.indexOf(token, pos)
    if (idx === -1) return false
    const beforeOk = idx === 0 || !boundaryCharRe.test(haystack[idx - 1]!)
    const afterIdx = idx + token.length
    const afterOk = afterIdx === haystack.length || !boundaryCharRe.test(haystack[afterIdx]!)
    if (beforeOk && afterOk) return true
    pos = idx + 1
  }
  return false
}

function containsBoundedNeedle(haystack: string, needle: string): boolean {
  if (!needle || !haystack) return false
  const checkLeading = ALNUM_CHAR_RE.test(needle[0]!)
  const checkTrailing = ALNUM_CHAR_RE.test(needle[needle.length - 1]!)
  let pos = 0
  while (pos <= haystack.length - needle.length) {
    const idx = haystack.indexOf(needle, pos)
    if (idx === -1) return false
    const beforeOk = !checkLeading || idx === 0 || !ALNUM_CHAR_RE.test(haystack[idx - 1]!)
    const afterIdx = idx + needle.length
    const afterOk = !checkTrailing || afterIdx === haystack.length || !ALNUM_CHAR_RE.test(haystack[afterIdx]!)
    if (beforeOk && afterOk) return true
    pos = idx + 1
  }
  return false
}

function extractUrlHostFromContext(fileOrUrl?: string): string | null {
  if (!fileOrUrl) return null
  const match = URL_HOST_RE.exec(fileOrUrl)
  if (!match?.[1]) return null
  const host = match[1].toLowerCase().replace(/\.+$/, '')
  return host.length >= 3 ? host : null
}

function extractSpecificToolAnchor(tool?: string): string | null {
  if (!tool) return null
  const firstToken = tool.trim().split(/\s+/)[0]
  if (!firstToken) return null
  const base = firstToken.split('/').pop()?.toLowerCase().replace(/^[^a-z0-9]+|[^a-z0-9._-]+$/g, '') ?? ''
  if (base.length < 3) return null
  if (GENERIC_RUNTIME_TOOLS.has(base)) return null
  return base
}

function hasSelfIdentifyingEntityInNeedle(
  record: Extract<MemoryRecord, { type: 'error' }>,
  needle: string
): boolean {
  if (!record.entities || record.entities.length === 0) return false
  for (const rawEntity of record.entities) {
    const entity = rawEntity.trim().toLowerCase()
    if (entity.length < 3) continue
    if (GENERIC_FAILURE_TOKENS.has(entity) || GENERIC_RUNTIME_TOOLS.has(entity)) continue
    if (containsBoundedToken(needle, entity, TOOL_BOUNDARY_CHAR_RE)) return true
  }
  return false
}

function hasSharedErrorCorroboration(
  record: Extract<MemoryRecord, { type: 'error' }>,
  needle: string,
  liveContextLower: string
): boolean {
  // 1. Explicit URL/host in context.file absent from errorText requires bounded live host corroboration.
  const contextHost = extractUrlHostFromContext(record.context?.file)
  if (
    contextHost
    && !containsBoundedToken(needle, contextHost, HOST_BOUNDARY_CHAR_RE)
    && !containsBoundedToken(liveContextLower, contextHost, HOST_BOUNDARY_CHAR_RE)
  ) {
    return false
  }

  // 2. Non-generic CLI/tool anchor in context.tool absent from a non-self-identifying errorText
  //    requires bounded live corroboration so a generic exception tied to one CLI doesn't fire globally.
  const toolAnchor = extractSpecificToolAnchor(record.context?.tool)
  const needleSelfIdentifies =
    SPECIFIC_PATH_IN_NEEDLE_RE.test(needle)
    || ENDPOINT_IN_NEEDLE_RE.test(needle)
    || hasSelfIdentifyingEntityInNeedle(record, needle)
  if (
    toolAnchor
    && !needleSelfIdentifies
    && !containsBoundedToken(needle, toolAnchor, TOOL_BOUNDARY_CHAR_RE)
    && !containsBoundedToken(liveContextLower, toolAnchor, TOOL_BOUNDARY_CHAR_RE)
  ) {
    return false
  }

  return true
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

  const nonHeaderSignals = errorSignals.filter(sig => !STACK_TRACE_HEADER_RE.test(sig.trim()))
  const rawDiagnosticLines = diagnosticBody
    .split(/\r?\n/)
    .filter(line => line.trim().length > 0)
  const trailingConcreteLine = rawDiagnosticLines.length > 0 && STACK_TRACE_HEADER_RE.test(rawDiagnosticLines[0]!.trim())
    ? selectConcreteTracebackLine(rawDiagnosticLines)
    : null
  const focusedParts: string[] = []
  if (trailingConcreteLine) focusedParts.push(trailingConcreteLine)
  for (const sig of nonHeaderSignals.slice(0, 2)) {
    if (!focusedParts.includes(sig)) focusedParts.push(sig)
  }
  const focusedError = focusedParts.length > 0
    ? truncateText(focusedParts.slice(0, 2).join(' '), 260)
    : truncateText(rawDiagnosticLines.map(l => l.trim()).slice(-4).join(' '), 220)

  const commandHead = command ? truncateText(command.split(/\r?\n/)[0], 120) : ''
  const rawCommand = command
    ? command.length > MAX_RAW_COMMAND_CHARS
      ? `${command.slice(0, MAX_RAW_COMMAND_CHARS / 2)}\n${command.slice(-MAX_RAW_COMMAND_CHARS / 2)}`
      : command
    : undefined
  const query = truncateText([focusedError, commandHead].filter(Boolean).join(' ').trim(), 320)
  if (!query) return null

  const errorTokens = tokenizeDistinctive(focusedError)
  const distinctiveTokens = errorTokens
  if (distinctiveTokens.size === 0 && errorCodes.size === 0) return null

  return {
    command: commandHead,
    ...(rawCommand ? { rawCommand } : {}),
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
  const liveContextLower = `${signature.rawCommand ?? signature.command}\n${signature.rawDiagnostic ?? signature.errorText}`.toLowerCase()

  const verified: Array<{ hit: HybridSearchResult; isProject: boolean; bm25: number }> = []
  for (const hit of rawHits) {
    if (hit.record.type !== 'error') continue
    if (suppressedIds.has(hit.record.id)) continue
    if (currentSessionId && hit.record.sourceSessionId === currentSessionId) continue

    const needle = extractRecordFailureNeedle(hit.record)
    if (needle.length < MIN_EXACT_RECURRENCE_CHARS) continue
    if (!containsBoundedNeedle(normalizedLiveOutput, needle)) continue

    const isProject = Boolean(
      hit.record.scope === 'project'
      && hit.record.project
      && options.projectSet.has(normalizeProject(hit.record.project))
    )
    if (!isProject && !hasSharedErrorCorroboration(hit.record, needle, liveContextLower)) {
      continue
    }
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
    if (a.hit.bm25Rank !== undefined && b.hit.bm25Rank !== undefined) {
      return a.hit.bm25Rank - b.hit.bm25Rank
    }
    return b.bm25 - a.bm25
  })
  return verified.slice(0, maxMatches).map(item => item.hit)
}

export function formatFailureMatchesContext(records: MemoryRecord[], nowMs = Date.now()): string | null {
  if (records.length === 0) return null
  const lines = [
    '<known-failure-matches>',
    'Known fixes/warnings from memory matching this command failure (verify against current state):',
    ...records.map(record => {
      const provenance = isTeamRecord(record) ? formatProvenanceBracket(record, nowMs) + ' ' : ''
      return `- ${provenance}${formatRecordSnippet(record) ?? record.id}`
    }),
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
  const context = formatFailureMatchesContext(records, clock.now())

  return {
    matches: selected,
    records,
    context,
    durationMs: clock.now() - startedAt,
    signature
  }
}
