export interface LosslessJsonResult<T = unknown> {
  value: T
  stringify: (val: unknown) => string
}

const NUMERIC_TOKEN_RE = /-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?/y

/**
 * Parse JSON without losing numeric spellings that `JSON.parse` + `JSON.stringify`
 * would rewrite (`-0`, unsafe integers, non-canonical decimals/exponents, overflow floats).
 *
 * String literals are scanned and left completely untouched. Unclosed strings and
 * unquoted numeric object keys throw `SyntaxError` before masking so invalid JSON
 * never becomes valid after masking.
 */
export function parseLosslessJson<T = unknown>(raw: string): LosslessJsonResult<T> {
  const numbers: Array<{ start: number; end: number; raw: string }> = []

  for (let index = 0; index < raw.length;) {
    const ch = raw.charCodeAt(index)
    if (ch === 34) {
      index += 1
      let closed = false
      while (index < raw.length) {
        const c = raw.charCodeAt(index)
        if (c === 34) {
          index += 1
          closed = true
          break
        }
        index += c === 92 ? 2 : 1
      }
      if (!closed) {
        throw new SyntaxError('Unclosed JSON string')
      }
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
          raw: token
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

  const parsed = JSON.parse(masked) as T
  const restoreRe = new RegExp(`"${prefix}(\\d+)"`, 'g')

  return {
    value: parsed,
    stringify: (val: unknown) =>
      JSON.stringify(val).replace(restoreRe, (_match, idx: string) => numbers[Number(idx)]!.raw)
  }
}
