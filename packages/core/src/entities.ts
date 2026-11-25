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

export function extractEntityNeedles(
  cleanPrompt: string,
  maxNeedles: number,
  vocabulary?: ReadonlySet<string>
): string[] {
  if (maxNeedles <= 0) return []
  const tokens = cleanPrompt.normalize('NFC').match(ENTITY_TOKEN_PATTERN) ?? []
  const tiers: string[][] = [[], [], [], [], []]
  const seen = new Set<string>()

  for (const token of tokens) {
    const entity = normalizeEntity(token)
    if (!entity || seen.has(entity)) continue

    const tokenLength = Array.from(token).length
    const isPathish = /[/:\\]/.test(token) || /\.[A-Za-z0-9]/.test(token)
    const isAcronym = tokenLength >= 3 && /^\p{Lu}[\p{Lu}\p{N}_+-]+$/u.test(token)
    const isProperNoun = tokenLength >= 3 && /^\p{Lu}/u.test(token)
    const isCompound = /\p{L}[-_]\p{L}/u.test(token)
    const hasDigit = /\d/.test(token)

    let tier: number
    if (isPathish) tier = 0
    else if (isAcronym || isProperNoun) tier = 1
    else if (isCompound) tier = 2
    else if (hasDigit) tier = 3
    else if (vocabulary?.has(entity)) tier = 4
    else continue

    seen.add(entity)
    tiers[tier].push(entity)
  }

  return tiers.flat().slice(0, maxNeedles)
}

export function computeEntityIdf(df: number, corpusSize: number): number {
  if (df <= 0 || corpusSize <= 2 || df >= corpusSize) return 0
  const idf = Math.log(corpusSize / df) / Math.log(corpusSize / 2)
  return Math.min(1, Math.max(0, idf))
}
