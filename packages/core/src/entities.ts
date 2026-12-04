/**
 * Entity anchor handling.
 */

export const ENTITY_MIN_LENGTH = 3
export const ENTITY_MAX_LENGTH = 120
export const MAX_ENTITIES_PER_RECORD = 8

export const GENERIC_ENTITY_STOPLIST = new Set([
  'git', 'npm', 'pnpm', 'node', 'npx', 'bash', 'zsh', 'shell', 'linux',
  'file', 'server', 'error', 'command', 'config', 'json', 'http', 'https'
])

export const ENTITY_TOKEN_PATTERN = /[\p{L}\p{N}](?:[\p{L}\p{N}\p{M}._:/@+-]*[\p{L}\p{N}\p{M}])?/gu

const WRAPPING_PUNCTUATION = /^["'`]+|["'`]+$/g
const TRAILING_PUNCTUATION = /[.,:;]+$/

export function normalizeEntity(raw: unknown): string | null {
  if (typeof raw !== 'string') return null
  let stripped = raw.trim()
  for (let previous = ''; previous !== stripped; ) {
    previous = stripped
    stripped = stripped
      .replace(WRAPPING_PUNCTUATION, '')
      .replace(TRAILING_PUNCTUATION, '')
      .trim()
  }
  stripped = stripped.toLowerCase()
  if (stripped.length < ENTITY_MIN_LENGTH || stripped.length > ENTITY_MAX_LENGTH) return null
  if (!/\p{L}/u.test(stripped)) return null
  if (GENERIC_ENTITY_STOPLIST.has(stripped)) return null
  return stripped
}

export function normalizeEntities(values: unknown, max = MAX_ENTITIES_PER_RECORD): string[] {
  if (!Array.isArray(values)) return []
  const seen = new Set<string>()
  const entities: string[] = []
  for (const value of values) {
    const entity = normalizeEntity(value)
    if (!entity || seen.has(entity)) continue
    seen.add(entity)
    entities.push(entity)
    if (entities.length >= max) break
  }
  return entities
}

export function computeEntityIdf(df: number, corpusSize: number): number {
  if (df <= 0 || corpusSize <= 2 || df >= corpusSize) return 0
  const idf = Math.log(corpusSize / df) / Math.log(corpusSize / 2)
  return Math.min(1, Math.max(0, idf))
}
