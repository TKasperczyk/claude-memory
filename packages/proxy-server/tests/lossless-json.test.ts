import { describe, expect, it } from 'bun:test'
import { parseLosslessJson } from '../src/lossless-json.js'

describe('lossless-json.ts — parseLosslessJson', () => {
  it('preserves -0, unsafe integers, and non-canonical floats/exponents verbatim across mutations', () => {
    const raw =
      '{"negZero":-0,"bigPos":9007199254740993,"bigNeg":-9007199254740993,"huge":"placeholder","veryBig":900719925474099312345,"sciSafe":9.007199254740993e15,"oneDotZero":1.0,"twoDec":1.00,"tinyEps":1.0000000000000001,"tenth":0.10000000000000001,"expLower":1e3,"expUpper":1E+3,"expNeg":1e-7,"overflow":1e400,"overflowUpper":1E+400,"underflow":1e-400,"maxTokens":4096,"text":"original"}'

    const parsed = parseLosslessJson<Record<string, unknown>>(raw)
    expect(parsed.value.maxTokens).toBe(4096)

    parsed.value.text = 'mutated'
    const out = parsed.stringify(parsed.value)

    expect(out).toContain('"negZero":-0')
    expect(out).toContain('"bigPos":9007199254740993')
    expect(out).toContain('"bigNeg":-9007199254740993')
    expect(out).toContain('"veryBig":900719925474099312345')
    expect(out).toContain('"sciSafe":9.007199254740993e15')
    expect(out).toContain('"oneDotZero":1.0')
    expect(out).toContain('"twoDec":1.00')
    expect(out).toContain('"tinyEps":1.0000000000000001')
    expect(out).toContain('"tenth":0.10000000000000001')
    expect(out).toContain('"expLower":1e3')
    expect(out).toContain('"expUpper":1E+3')
    expect(out).toContain('"expNeg":1e-7')
    expect(out).toContain('"overflow":1e400')
    expect(out).toContain('"overflowUpper":1E+400')
    expect(out).toContain('"underflow":1e-400')
    expect(out).toContain('"maxTokens":4096')
    expect(out).toContain('"text":"mutated"')
    expect(out).not.toContain('__ai_proxy_number_')
  })

  it('leaves numeric substrings and escaped quotes inside string literals untouched', () => {
    const raw =
      '{"msg":"9007199254740993 and 1e400 and -0","escaped":"\\"9007199254740993\\"","x":1.00}'
    const parsed = parseLosslessJson<{ msg: string; escaped: string; x: unknown }>(raw)
    expect(parsed.value.msg).toBe('9007199254740993 and 1e400 and -0')
    expect(parsed.value.escaped).toBe('"9007199254740993"')

    const out = parsed.stringify(parsed.value)
    expect(out).toBe(raw)
  })

  it('uses fast path cleanly when all numbers are canonical safe JSON numbers', () => {
    const raw = '{"a":1,"b":-42,"c":0.5,"d":"ok"}'
    const parsed = parseLosslessJson<{ a: number; b: number; c: number; d: string }>(raw)
    expect(parsed.value).toEqual({ a: 1, b: -42, c: 0.5, d: 'ok' })
    expect(parsed.stringify(parsed.value)).toBe(raw)
  })

  it('throws SyntaxError on unclosed strings, unquoted numeric keys, and malformed JSON', () => {
    const invalidInputs = [
      '{"a":"unclosed',
      '{"a":"escaped\\\\',
      '{9007199254740993:1}',
      '{123 : "val"}',
      '{"number":01e400}',
      '{"number":1e400oops}',
      '{"a":',
      '{broken-inner-json'
    ]
    for (const input of invalidInputs) {
      expect(() => parseLosslessJson(input)).toThrow(SyntaxError)
    }
  })
})
