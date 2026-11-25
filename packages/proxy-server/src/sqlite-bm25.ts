import type { Database, SQLQueryBindings } from 'bun:sqlite'

export const FTS_SMALL_CORPUS_THRESHOLD = 25
export const MAX_FTS_TOKENS = 32

export function truncateString(value: string, maxLength: number): string {
  return value.length <= maxLength ? value : value.slice(0, maxLength)
}

export function normalizeOptionalString(value: unknown): string | undefined {
  if (typeof value !== 'string') return undefined
  const trimmed = value.trim()
  return trimmed.length > 0 ? trimmed : undefined
}

export function clampSafeInt(value: unknown, fallback = 0): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return fallback
  }
  const truncated = Math.trunc(value)
  if (truncated === 0) return 0
  if (truncated > Number.MAX_SAFE_INTEGER) return Number.MAX_SAFE_INTEGER
  if (truncated < Number.MIN_SAFE_INTEGER) return Number.MIN_SAFE_INTEGER
  return truncated
}

export function clampSafeNonNegativeInt(value: unknown, fallback = 0): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return fallback
  }
  const truncated = Math.trunc(value)
  if (truncated <= 0) return 0
  if (truncated >= Number.MAX_SAFE_INTEGER) return Number.MAX_SAFE_INTEGER
  return truncated
}

export function toInt64(value: number | undefined, fallback: number): number {
  return clampSafeInt(value, clampSafeInt(fallback, 0))
}

export function escapeSqlLike(value: string): string {
  return value
    .replace(/\\/g, '\\\\')
    .replace(/%/g, '\\%')
    .replace(/_/g, '\\_')
}

/**
 * Builds a SQL WHERE clause matching a project column.
 * - Qualified filters (`repo:*`, paths containing `/` or `\`) match strictly.
 * - Clean canonical project names (`varde`, `ai-proxy`) match all equivalent
 *   stored forms (`varde`, `repo:varde`, `.../varde`, `...\varde`, with optional
 *   trailing path separators). Uses `\\\\` so SQLite's `ESCAPE '\'` requires a
 *   literal backslash rather than degrading to a suffix match.
 */
export function buildProjectFilterSql(
  columnSql: string,
  rawProject: string
): { clause: string; params: SQLQueryBindings[] } {
  const trimmed = rawProject.trim()
  if (/^repo:/i.test(trimmed) || trimmed.includes('/') || trimmed.includes('\\')) {
    return { clause: `${columnSql} = ?`, params: [trimmed] }
  }
  const escaped = escapeSqlLike(trimmed)
  const normCol = `lower(rtrim(${columnSql}, '/\\'))`
  return {
    clause: `(${normCol} = lower(?) OR ${normCol} = lower(?) OR ${normCol} LIKE lower(?) ESCAPE '\\' OR ${normCol} LIKE lower(?) ESCAPE '\\')`,
    params: [trimmed, `repo:${trimmed}`, `%/${escaped}`, `%\\\\${escaped}`]
  }
}

export function parseJsonArraySafe(raw: string | null | undefined): unknown[] {
  if (!raw) return []
  try {
    const parsed = JSON.parse(raw)
    return Array.isArray(parsed) ? parsed : []
  } catch {
    return []
  }
}

export function parseStringIdsArraySafe(raw: string | null | undefined): string[] {
  const arr = parseJsonArraySafe(raw)
  const seen = new Set<string>()
  const out: string[] = []
  for (const item of arr) {
    if (typeof item !== 'string') continue
    const trimmed = item.trim()
    if (!trimmed || seen.has(trimmed)) continue
    seen.add(trimmed)
    out.push(trimmed)
  }
  return out
}

export function normalizeTokenText(text: string): string {
  return text.normalize('NFD').replace(/[\u0300-\u036f]/g, '').normalize('NFC').toLowerCase()
}

export function tokenizeQueryTerms(text: string): string[] {
  const matches = normalizeTokenText(text).match(/[\p{L}\p{N}]+/gu) ?? []
  const seen = new Set<string>()
  const twoPlus: string[] = []
  const singleChar: string[] = []

  for (const tok of matches) {
    if (seen.has(tok)) continue
    seen.add(tok)
    if (tok.length >= 2) {
      twoPlus.push(tok)
    } else {
      singleChar.push(tok)
    }
    if (twoPlus.length >= MAX_FTS_TOKENS) break
  }

  if (twoPlus.length > 0) return twoPlus
  return singleChar.slice(0, MAX_FTS_TOKENS)
}

export function buildFtsMatchExpression(tokens: string[]): string | null {
  if (tokens.length === 0) return null
  return tokens
    .map(tok => `"${tok.replace(/"/g, '')}"`)
    .filter(tok => tok !== '""')
    .join(' OR ') || null
}

function isPorterConsonant(word: string, index: number): boolean {
  const ch = word[index]
  if (ch === 'a' || ch === 'e' || ch === 'i' || ch === 'o' || ch === 'u') return false
  if (ch === 'y') return index === 0 ? true : !isPorterConsonant(word, index - 1)
  return true
}

function porterMeasure(word: string): number {
  let m = 0
  let i = 0
  const n = word.length
  while (i < n && isPorterConsonant(word, i)) i += 1
  while (i < n) {
    while (i < n && !isPorterConsonant(word, i)) i += 1
    if (i >= n) break
    while (i < n && isPorterConsonant(word, i)) i += 1
    m += 1
  }
  return m
}

function porterHasVowel(word: string): boolean {
  for (let i = 0; i < word.length; i += 1) {
    if (!isPorterConsonant(word, i)) return true
  }
  return false
}

function porterEndsWithDoubleConsonant(word: string): boolean {
  const n = word.length
  if (n < 2) return false
  return word[n - 1] === word[n - 2] && isPorterConsonant(word, n - 1)
}

function porterEndsWithCvc(word: string): boolean {
  const n = word.length
  if (n < 3) return false
  if (!isPorterConsonant(word, n - 3) || isPorterConsonant(word, n - 2) || !isPorterConsonant(word, n - 1)) {
    return false
  }
  const last = word[n - 1]
  return last !== 'w' && last !== 'x' && last !== 'y'
}

const PORTER_STEP2_RULES: ReadonlyArray<readonly [string, string]> = [
  ['ational', 'ate'],
  ['tional', 'tion'],
  ['enci', 'ence'],
  ['anci', 'ance'],
  ['izer', 'ize'],
  ['abli', 'able'],
  ['alli', 'al'],
  ['entli', 'ent'],
  ['eli', 'e'],
  ['ousli', 'ous'],
  ['ization', 'ize'],
  ['ation', 'ate'],
  ['ator', 'ate'],
  ['alism', 'al'],
  ['iveness', 'ive'],
  ['fulness', 'ful'],
  ['ousness', 'ous'],
  ['aliti', 'al'],
  ['iviti', 'ive'],
  ['biliti', 'ble'],
  ['logi', 'log']
]

const PORTER_STEP3_RULES: ReadonlyArray<readonly [string, string]> = [
  ['icate', 'ic'],
  ['ative', ''],
  ['alize', 'al'],
  ['iciti', 'ic'],
  ['ical', 'ic'],
  ['ful', ''],
  ['ness', '']
]

const PORTER_STEP4_SUFFIXES: ReadonlyArray<string> = [
  'al',
  'ance',
  'ence',
  'er',
  'ic',
  'able',
  'ible',
  'ant',
  'ement',
  'ment',
  'ent',
  'ion',
  'ou',
  'ism',
  'ate',
  'iti',
  'ous',
  'ive',
  'ize'
]

export function porterStem(token: string): string {
  if (token.length <= 2 || !/^[a-z]+$/.test(token)) return token
  let w = token

  // Step 1a
  if (w.endsWith('sses')) {
    w = w.slice(0, -2)
  } else if (w.endsWith('ies')) {
    w = w.slice(0, -2)
  } else if (!w.endsWith('ss') && w.endsWith('s')) {
    w = w.slice(0, -1)
  }

  // Step 1b
  let step1bTrimmed = false
  if (w.endsWith('eed')) {
    const stem = w.slice(0, -3)
    if (porterMeasure(stem) > 0) {
      w = `${stem}ee`
    }
  } else if (w.endsWith('ed')) {
    const stem = w.slice(0, -2)
    if (porterHasVowel(stem)) {
      w = stem
      step1bTrimmed = true
    }
  } else if (w.endsWith('ing')) {
    const stem = w.slice(0, -3)
    if (porterHasVowel(stem)) {
      w = stem
      step1bTrimmed = true
    }
  }

  if (step1bTrimmed) {
    if (w.endsWith('at') || w.endsWith('bl') || w.endsWith('iz')) {
      w = `${w}e`
    } else if (porterEndsWithDoubleConsonant(w)) {
      const last = w[w.length - 1]
      if (last !== 'l' && last !== 's' && last !== 'z') {
        w = w.slice(0, -1)
      }
    } else if (porterMeasure(w) === 1 && porterEndsWithCvc(w)) {
      w = `${w}e`
    }
  }

  // Step 1c
  if (w.endsWith('y')) {
    const stem = w.slice(0, -1)
    if (porterHasVowel(stem)) {
      w = `${stem}i`
    }
  }

  // Step 2
  for (const [suffix, replacement] of PORTER_STEP2_RULES) {
    if (w.endsWith(suffix)) {
      const stem = w.slice(0, -suffix.length)
      if (porterMeasure(stem) > 0) {
        w = `${stem}${replacement}`
      }
      break
    }
  }

  // Step 3
  for (const [suffix, replacement] of PORTER_STEP3_RULES) {
    if (w.endsWith(suffix)) {
      const stem = w.slice(0, -suffix.length)
      if (porterMeasure(stem) > 0) {
        w = `${stem}${replacement}`
      }
      break
    }
  }

  // Step 4
  for (const suffix of PORTER_STEP4_SUFFIXES) {
    if (!w.endsWith(suffix)) continue
    const stem = w.slice(0, -suffix.length)
    if (suffix === 'ion' && !stem.endsWith('s') && !stem.endsWith('t')) {
      continue
    }
    if (porterMeasure(stem) > 1) {
      w = stem
    }
    break
  }

  // Step 5a
  if (w.endsWith('e')) {
    const stem = w.slice(0, -1)
    const m = porterMeasure(stem)
    if (m > 1 || (m === 1 && !porterEndsWithCvc(stem))) {
      w = stem
    }
  }

  // Step 5b
  if (porterMeasure(w) > 1 && porterEndsWithDoubleConsonant(w) && w.endsWith('l')) {
    w = w.slice(0, -1)
  }

  return w
}

export function countDocTokenFrequencies(text: string): {
  exactCounts: Map<string, number>
  stemCounts: Map<string, number>
  docLen: number
} {
  const matches = normalizeTokenText(text).match(/[\p{L}\p{N}]+/gu) ?? []
  const exactCounts = new Map<string, number>()
  const stemCounts = new Map<string, number>()
  for (const tok of matches) {
    exactCounts.set(tok, (exactCounts.get(tok) ?? 0) + 1)
    const stemmed = porterStem(tok)
    stemCounts.set(stemmed, (stemCounts.get(stemmed) ?? 0) + 1)
  }
  return { exactCounts, stemCounts, docLen: matches.length }
}

/**
 * Bounded O(1) check returning the exact corpus count when < `FTS_SMALL_CORPUS_THRESHOLD`,
 * or `FTS_SMALL_CORPUS_THRESHOLD` when the corpus is large enough for native FTS5 bm25().
 */
export function getSmallCorpusCount(db: Database, excludeDeprecated: boolean): number {
  const sql = excludeDeprecated
    ? `SELECT COUNT(*) AS cnt FROM (SELECT 1 FROM memories WHERE deprecated = 0 LIMIT ${FTS_SMALL_CORPUS_THRESHOLD})`
    : `SELECT COUNT(*) AS cnt FROM (SELECT 1 FROM memories LIMIT ${FTS_SMALL_CORPUS_THRESHOLD})`
  return db.query<{ cnt: number }, []>(sql).get()?.cnt ?? 0
}

/**
 * Computes Lucene-style positive-IDF BM25 scores strictly for small corpora (`N < 25`),
 * where SQLite FTS5's native `bm25()` clamps IDF to ~1e-6 for terms with `df >= N/2`.
 *
 * Uses a single bounded query over the < 25 corpus rows instead of per-token FTS5 COUNT(*) queries,
 * keeping failed-Bash lookups well within the <50ms SLA.
 */
export function computeSmallCorpusLuceneBm25Scores(
  db: Database,
  rows: ReadonlyArray<{ id: string; search_text?: string; exact_text?: string }>,
  queryTokens: readonly string[],
  corpusCount: number,
  excludeDeprecated: boolean
): Map<string, number> {
  const scores = new Map<string, number>()
  if (
    rows.length === 0
    || queryTokens.length === 0
    || corpusCount <= 0
    || corpusCount >= FTS_SMALL_CORPUS_THRESHOLD
  ) {
    return scores
  }

  const normalizedQueryTerms = queryTokens.map(tok => {
    const folded = normalizeTokenText(tok)
    return { raw: tok, folded, stem: porterStem(folded) }
  })

  const corpusRows = db
    .query<{ search_text: string | null }, []>(
      excludeDeprecated
        ? `SELECT search_text FROM memories WHERE deprecated = 0 LIMIT ${FTS_SMALL_CORPUS_THRESHOLD}`
        : `SELECT search_text FROM memories LIMIT ${FTS_SMALL_CORPUS_THRESHOLD}`
    )
    .all()

  const dfByToken = new Map<string, number>()
  let totalCharLen = 0
  for (const corpusRow of corpusRows) {
    const text = corpusRow.search_text ?? ''
    totalCharLen += text.length
    const { exactCounts, stemCounts } = countDocTokenFrequencies(text)
    for (const term of normalizedQueryTerms) {
      if (exactCounts.has(term.folded) || stemCounts.has(term.stem)) {
        dfByToken.set(term.raw, (dfByToken.get(term.raw) ?? 0) + 1)
      }
    }
  }

  const effectiveCorpusCount = Math.max(corpusCount, corpusRows.length)
  const avgChars = corpusRows.length > 0 ? totalCharLen / corpusRows.length : 60
  const avgdl = Math.max(4, avgChars / 6)
  const k1 = 1.2
  const b = 0.75

  for (const row of rows) {
    const docText = `${row.search_text ?? ''} ${row.exact_text ?? ''}`
    const { exactCounts, stemCounts, docLen } = countDocTokenFrequencies(docText)
    const effectiveDocLen = Math.max(1, docLen)

    let total = 0
    for (const term of normalizedQueryTerms) {
      const tf = Math.max(exactCounts.get(term.folded) ?? 0, stemCounts.get(term.stem) ?? 0)
      if (tf <= 0) continue

      const df = Math.max(1, dfByToken.get(term.raw) ?? 1)
      const idf = Math.log(1 + (effectiveCorpusCount - df + 0.5) / (df + 0.5))
      const tfNorm = (tf * (k1 + 1)) / (tf + k1 * (1 - b + (b * effectiveDocLen) / avgdl))
      total += idf * tfNorm
    }

    scores.set(row.id, total)
  }

  return scores
}
