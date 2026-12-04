import { isPlainObject } from '@claude-memory/core'

export interface LosslessJsonResult<T = unknown> {
  value: T
  stringify: (val: unknown) => string
}

const NUMERIC_TOKEN_RE = /-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?/y
const JSON_WHITESPACE_RE = /[\t\r\n ]*/y
const JSON_PRIMITIVE_RE = /[^\t\r\n ,}\]]+/y

function jsonStringEnd(raw: string, start: number): number {
  for (let i = start + 1; i < raw.length;) {
    const ch = raw.charCodeAt(i)
    if (ch === 34) return i + 1
    i += ch === 92 ? 2 : 1
  }
  throw new SyntaxError('Unclosed JSON string')
}

function skipJsonWhitespace(raw: string, start: number): number {
  JSON_WHITESPACE_RE.lastIndex = start
  JSON_WHITESPACE_RE.exec(raw)
  return JSON_WHITESPACE_RE.lastIndex
}

function jsonValueEnd(raw: string, start: number): number {
  if (raw[start] === '"') return jsonStringEnd(raw, start)
  if (raw[start] !== '[' && raw[start] !== '{') {
    JSON_PRIMITIVE_RE.lastIndex = start
    JSON_PRIMITIVE_RE.exec(raw)
    return JSON_PRIMITIVE_RE.lastIndex
  }
  let depth = 1
  let end = start + 1
  while (depth > 0) {
    const ch = raw[end]
    if (ch === '"') {
      end = jsonStringEnd(raw, end)
      continue
    }
    if (ch === '[' || ch === '{') depth += 1
    if (ch === ']' || ch === '}') depth -= 1
    end += 1
  }
  return end
}

/** Visit the direct children of an already validated JSON object or array. */
function visitJsonChildren(
  raw: string,
  start: number,
  visit: (key: string | number, start: number) => number | undefined
): { close: number; count: number } {
  const isArray = raw[start] === '['
  const closing = isArray ? ']' : '}'
  let index = 0
  let pos = skipJsonWhitespace(raw, start + 1)
  while (raw[pos] !== closing) {
    let key: string | number = index
    if (!isArray) {
      const end = jsonStringEnd(raw, pos)
      key = JSON.parse(raw.slice(pos, end)) as string
      pos = skipJsonWhitespace(raw, skipJsonWhitespace(raw, end) + 1)
    }
    const end = visit(key, pos) ?? jsonValueEnd(raw, pos)
    pos = skipJsonWhitespace(raw, end)
    if (raw[pos] === ',') pos = skipJsonWhitespace(raw, pos + 1)
    index += 1
  }
  return { close: pos, count: index }
}

/**
 * Gemini's adapter only appends to text fields and to part arrays. Splice those
 * suffixes into the original request so the cached prefix retains its original
 * whitespace, escapes, key order and number spellings.
 */
export function stringifyWithGeminiTextEdits(raw: string, body: unknown): string {
  if (!isPlainObject(body) || !Array.isArray(body.contents)) return raw
  const contents = body.contents
  const insertions: Array<{ at: number; text: string }> = []
  visitJsonChildren(raw, skipJsonWhitespace(raw, 0), (key, contentsStart) => {
    if (key !== 'contents' || raw[contentsStart] !== '[') return
    // JSON.parse keeps the last property of a given name.
    insertions.length = 0
    return visitJsonChildren(raw, contentsStart, (index, contentStart) => {
      const content = contents[Number(index)]
      if (!isPlainObject(content) || !Array.isArray(content.parts) || raw[contentStart] !== '{') return
      const parts = content.parts
      const beforeContent = insertions.length
      return visitJsonChildren(raw, contentStart, (field, partsStart) => {
        if (field !== 'parts' || raw[partsStart] !== '[') return
        insertions.length = beforeContent
        const { close, count } = visitJsonChildren(raw, partsStart, (partIndex, partStart) => {
          const part = parts[Number(partIndex)]
          if (!isPlainObject(part) || typeof part.text !== 'string' || raw[partStart] !== '{') return
          const updated = part.text
          const beforePart = insertions.length
          return visitJsonChildren(raw, partStart, (partField, textStart) => {
            if (partField !== 'text' || raw[textStart] !== '"') return
            insertions.length = beforePart
            const end = jsonStringEnd(raw, textStart)
            const original = JSON.parse(raw.slice(textStart, end)) as string
            if (updated.length > original.length && updated.startsWith(original)) {
              const suffix = JSON.stringify(updated.slice(original.length)).slice(1, -1)
              insertions.push({ at: end - 1, text: suffix })
            }
            return end
          }).close + 1
        })
        if (parts.length > count) {
          const suffix = parts.slice(count).map(part => JSON.stringify(part)).join(',')
          insertions.push({ at: close, text: count ? `,${suffix}` : suffix })
        }
        return close + 1
      }).close + 1
    }).close + 1
  })

  let result = ''
  let from = 0
  for (const { at, text } of insertions) {
    result += raw.slice(from, at) + text
    from = at
  }
  return result + raw.slice(from)
}

/**
 * Parse JSON without losing numeric spellings that `JSON.parse` + `JSON.stringify`
 * would rewrite (`-0`, unsafe integers, non-canonical decimals/exponents, overflow floats).
 *
 * String literals are scanned and left completely untouched. Unclosed strings and
 * unquoted numeric object keys throw `SyntaxError` before masking so invalid JSON
 * never becomes valid after masking.
 */
export function parseLosslessJson<T = unknown>(raw: string): LosslessJsonResult<T> {
  const numbers: Array<{ start: number; end: number; raw: string; value: number }> = []

  for (let index = 0; index < raw.length;) {
    const ch = raw.charCodeAt(index)
    if (ch === 34) {
      index = jsonStringEnd(raw, index)
    } else if (ch === 45 || (ch >= 48 && ch <= 57)) {
      NUMERIC_TOKEN_RE.lastIndex = index
      const match = NUMERIC_TOKEN_RE.exec(raw)
      if (!match) {
        index += 1
        continue
      }

      let next = NUMERIC_TOKEN_RE.lastIndex
      while (next < raw.length && /[\t\r\n ]/.test(raw[next]!)) {
        next += 1
      }
      if (raw[next] === ':') {
        throw new SyntaxError('Unquoted JSON key')
      }

      const token = match[0]
      const value = Number(token)
      if (
        !Number.isFinite(value)
        || (Number.isInteger(value) && !Number.isSafeInteger(value))
        || JSON.stringify(value) !== token
      ) {
        numbers.push({
          start: index,
          end: NUMERIC_TOKEN_RE.lastIndex,
          raw: token,
          value
        })
      }
      index = NUMERIC_TOKEN_RE.lastIndex
    } else {
      index += 1
    }
  }

  if (numbers.length === 0) {
    return {
      value: JSON.parse(raw) as T,
      stringify: (val: unknown) => JSON.stringify(val)
    }
  }

  let prefix: string
  do {
    prefix = `__ai_proxy_number_${crypto.randomUUID()}_`
  } while (raw.includes(prefix))

  let masked = ''
  let kept = 0
  for (let i = 0; i < numbers.length; i += 1) {
    const entry = numbers[i]!
    masked += raw.slice(kept, entry.start) + JSON.stringify(`${prefix}${i}`)
    kept = entry.end
  }
  masked += raw.slice(kept)

  // Keep the original spelling beside each parsed property so analysis and
  // snapshots see only ordinary JSON values.
  const numericProperties = new WeakMap<object, Map<string, number>>()
  const parsed = JSON.parse(masked, function (key, value: unknown) {
    if (typeof value !== 'string' || !value.startsWith(prefix)) return value
    const index = Number(value.slice(prefix.length))
    if (value !== `${prefix}${index}` || !numbers[index]) return value
    let properties = numericProperties.get(this)
    if (!properties) {
      properties = new Map()
      numericProperties.set(this, properties)
    }
    properties.set(key, index)
    return numbers[index].value
  }) as T
  const restoreRe = new RegExp(`"${prefix}(\\d+)"`, 'g')

  return {
    value: parsed,
    stringify(val: unknown) {
      if (typeof parsed === 'number' && Object.is(val, parsed)) return numbers[0]!.raw
      return JSON.stringify(val, function (key, value: unknown) {
        const index = numericProperties.get(this)?.get(key)
        return index !== undefined && Object.is(value, numbers[index]!.value)
          ? `${prefix}${index}`
          : value
      }).replace(restoreRe, (_match, idx: string) => numbers[Number(idx)]!.raw)
    }
  }
}
