import { CONTEXT_PREAMBLE, LEGACY_CONTEXT_PREAMBLES, SERVER_CONTEXT_PREAMBLE } from '@claude-memory/core'

export { SERVER_CONTEXT_PREAMBLE }

/** Upper bound on prompt text scanned for preview/wrapper stripping (64 KiB). */
export const MAX_PROMPT_PREVIEW_SCAN_CHARS = 65_536

/** Codex / CLI instruction wrapper tags stripped from human prompt previews. */
export const CODEX_WRAPPER_TAGS: ReadonlySet<string> = new Set([
  'instructions',
  'environment_context',
  'user_instructions',
  'permissions instructions',
  'collaboration_mode'
])

/** Memory-injected XML block tags stripped from sanitized text and trailing response suffixes. */
export const INJECTED_BLOCK_TAGS = [
  'known-failure-matches',
  'prior-knowledge',
  'known-pitfalls'
] as const

/** Machine-generated and memory-injected tags stripped from sanitized text. */
const MACHINE_AND_INJECTED_TAGS: ReadonlySet<string> = new Set([
  'environment_context',
  'turn_aborted',
  'system-reminder',
  'task-notification',
  'command-name',
  'command-message',
  'command-args',
  'bash-input',
  'bash-stdout',
  'bash-stderr',
  'bash-exit-code',
  ...INJECTED_BLOCK_TAGS
])

const LOCAL_COMMAND_TAG_PREFIX = 'local-command-'
const GEMINI_MACHINE_TAGS: ReadonlySet<string> = new Set([
  'additional_metadata',
  'user_settings_change',
  'system_message',
  'context_summary'
])
const GEMINI_SYSTEM_MESSAGE_INTRO_RE = /\bThe following is a\s+(?=<SYSTEM_MESSAGE[\s>])/gi
const GEMINI_REQUEST_TAG_RE = /<\/?USER_REQUEST>/gi
const GEMINI_REQUEST_START_RE = /^\s*<USER_REQUEST>/i
const GEMINI_COMPACTION_PROMPT_RE =
  /^You have been working on the task described above but have not yet completed\s+it\.\s+Write a continuation summary\b/
const GT_CODE = 62 // '>'

function isAsciiSpace(code: number): boolean {
  return code === 32 || code === 9 || code === 10 || code === 13 || code === 12
}

function isTagIdentChar(code: number): boolean {
  return (
    (code >= 97 && code <= 122) // a-z
    || (code >= 48 && code <= 57) // 0-9
    || code === 45 // -
    || code === 95 // _
  )
}

function matchTagNameAt(
  lower: string,
  start: number,
  exactTags: ReadonlySet<string>,
  allowLocalCommandPrefix: boolean
): { tagName: string; nameEnd: number } | null {
  const len = lower.length
  if (start >= len) return null

  if (exactTags.has('permissions instructions') && lower.startsWith('permissions', start)) {
    let idx = start + 'permissions'.length
    if (idx < len && isAsciiSpace(lower.charCodeAt(idx))) {
      while (idx < len && isAsciiSpace(lower.charCodeAt(idx))) idx += 1
      if (lower.startsWith('instructions', idx)) {
        const end = idx + 'instructions'.length
        if (end < len && (lower.charCodeAt(end) === GT_CODE || isAsciiSpace(lower.charCodeAt(end)))) {
          return { tagName: lower.slice(start, end), nameEnd: end }
        }
      }
    }
  }

  let end = start
  while (end < len && isTagIdentChar(lower.charCodeAt(end))) {
    end += 1
  }
  if (end === start || end >= len) return null

  // Exact tag-name boundary: next char MUST be '>' or ASCII whitespace
  // (so `<instructions-foo>` never matches `instructions`).
  const nextCode = lower.charCodeAt(end)
  if (nextCode !== GT_CODE && !isAsciiSpace(nextCode)) return null

  const tagName = lower.slice(start, end)
  if (exactTags.has(tagName)) {
    return { tagName, nameEnd: end }
  }
  if (
    allowLocalCommandPrefix
    && tagName.length > LOCAL_COMMAND_TAG_PREFIX.length
    && tagName.startsWith(LOCAL_COMMAND_TAG_PREFIX)
  ) {
    return { tagName, nameEnd: end }
  }
  return null
}

function findClosingTagEnd(lower: string, tagName: string, fromIdx: number): number {
  const needle = `</${tagName}`
  const len = lower.length
  let pos = fromIdx
  while (pos < len) {
    const idx = lower.indexOf(needle, pos)
    if (idx === -1) return -1
    let after = idx + needle.length
    while (after < len && isAsciiSpace(lower.charCodeAt(after))) {
      after += 1
    }
    if (after < len && lower.charCodeAt(after) === GT_CODE) {
      return after + 1
    }
    pos = idx + needle.length
  }
  return -1
}

export interface StripTagBlocksOptions {
  exactTags: ReadonlySet<string>
  allowLocalCommandPrefix?: boolean
  stripUnclosed?: boolean
  replacement?: string
}

/**
 * Single-pass O(n) linear `indexOf`-based tag-block stripper.
 * Matches exact tag names only, caches missing close tags and `>` positions so
 * repeated unclosed tags cannot degrade into quadratic scans, and optionally
 * strips unclosed trailing wrapper tags.
 */
export function stripTagBlocksLinear(
  raw: string,
  options: StripTagBlocksOptions
): string {
  if (!raw || raw.indexOf('<') === -1) return raw
  const {
    exactTags,
    allowLocalCommandPrefix = false,
    stripUnclosed = false,
    replacement = ''
  } = options

  const lower = raw.toLowerCase()
  const len = raw.length
  const parts: string[] = []
  const missingCloseTags = new Set<string>()
  let modified = false
  let cursor = 0
  let searchFrom = 0
  let cachedGt = -1

  while (searchFrom < len) {
    const lt = lower.indexOf('<', searchFrom)
    if (lt === -1) break

    const matched = matchTagNameAt(lower, lt + 1, exactTags, allowLocalCommandPrefix)
    if (!matched) {
      searchFrom = lt + 1
      continue
    }

    if (cachedGt < matched.nameEnd) {
      cachedGt = lower.indexOf('>', matched.nameEnd)
      if (cachedGt === -1) break
    }
    const nextLt = lower.indexOf('<', matched.nameEnd)
    if (nextLt !== -1 && nextLt < cachedGt) {
      searchFrom = nextLt
      continue
    }

    const gt = cachedGt
    if (!stripUnclosed && missingCloseTags.has(matched.tagName)) {
      searchFrom = gt + 1
      continue
    }

    const closeEnd = findClosingTagEnd(lower, matched.tagName, gt + 1)
    if (closeEnd === -1) {
      if (stripUnclosed) {
        if (lt > cursor) parts.push(raw.slice(cursor, lt))
        if (replacement) parts.push(replacement)
        modified = true
        cursor = len
        break
      }
      missingCloseTags.add(matched.tagName)
      searchFrom = gt + 1
      continue
    }

    if (lt > cursor) parts.push(raw.slice(cursor, lt))
    if (replacement) parts.push(replacement)
    modified = true
    cursor = closeEnd
    searchFrom = closeEnd
  }

  if (!modified) return raw
  if (cursor < len) parts.push(raw.slice(cursor))
  return parts.join('')
}

/**
 * Strip exact trailing `\n\n<injected-tag>...</injected-tag>` suffixes while
 * preserving original whitespace, empty strings, and earlier content verbatim.
 */
export function stripTrailingInjectedSuffix(raw: string): string {
  let current = raw
  while (current.endsWith('>')) {
    let stripped = false
    for (const tag of INJECTED_BLOCK_TAGS) {
      const closeTag = `</${tag}>`
      if (!current.endsWith(closeTag)) continue
      const openNeedle = `\n\n<${tag}>`
      const openIdx = current.lastIndexOf(openNeedle)
      if (openIdx === -1) continue
      const bodyStart = openIdx + openNeedle.length
      const bodyEnd = current.length - closeTag.length
      if (current.indexOf(closeTag, bodyStart) !== bodyEnd) continue
      current = current.slice(0, openIdx)
      stripped = true
      break
    }
    if (!stripped) break
  }
  return current
}

/** True iff `raw` is strictly one or more complete memory-injected tag blocks. */
export function isInjectedMemoryBlock(raw: string): boolean {
  return raw.length > 0 && stripTrailingInjectedSuffix(`\n\n${raw}`) === ''
}

export function stripInjectedAndMachineText(raw: string): string {
  if (!raw) return ''
  let cleaned = stripTagBlocksLinear(raw, {
    exactTags: MACHINE_AND_INJECTED_TAGS,
    allowLocalCommandPrefix: true,
    stripUnclosed: false
  })
  for (const preamble of [CONTEXT_PREAMBLE, SERVER_CONTEXT_PREAMBLE, ...LEGACY_CONTEXT_PREAMBLES]) {
    if (cleaned.includes(preamble)) {
      cleaned = cleaned.split(preamble).join('')
    }
  }
  return cleaned.trim()
}

export function stripGeminiPromptBoilerplate(raw: string): string {
  const cleaned = stripTagBlocksLinear(raw.replace(GEMINI_SYSTEM_MESSAGE_INTRO_RE, ''), {
    exactTags: GEMINI_MACHINE_TAGS,
    stripUnclosed: true,
    replacement: '\n'
  }).replace(GEMINI_REQUEST_TAG_RE, '')
  return GEMINI_COMPACTION_PROMPT_RE.test(cleaned.trimStart()) ? '' : cleaned
}

export function extractGeminiHumanText(raw: string): string {
  if (!GEMINI_REQUEST_START_RE.test(raw)) return ''
  return stripInjectedAndMachineText(stripGeminiPromptBoilerplate(raw))
}

export function isGeminiCompactionPrompt(raw: string): boolean {
  return GEMINI_COMPACTION_PROMPT_RE.test(raw.replace(GEMINI_REQUEST_START_RE, '').trimStart())
}
