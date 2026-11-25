import { describe, expect, it } from 'vitest'
import {
  DEFAULT_LOCAL_EMBEDDING_DIM,
  DEFAULT_SERVER_EMBEDDING_DIM,
  EMBEDDING_DIM,
  ensureEmbeddingDim,
  truncateAndNormalizeMrl
} from '../src/index.js'

describe('embeddings & MRL truncation', () => {
  it('exports default local/server dimensions', () => {
    expect(DEFAULT_LOCAL_EMBEDDING_DIM).toBe(4096)
    expect(DEFAULT_SERVER_EMBEDDING_DIM).toBe(1024)
    expect(EMBEDDING_DIM).toBe(4096)
  })

  it('truncates 4096-dim vector to 1024-dim with unit L2 norm', () => {
    const full = new Float32Array(4096)
    for (let i = 0; i < 4096; i += 1) {
      full[i] = ((i % 17) - 8) * 0.25 + 0.1
    }

    const truncated = truncateAndNormalizeMrl(full, 1024)
    expect(truncated).toBeInstanceOf(Float32Array)
    expect(truncated.length).toBe(1024)

    let normSq = 0
    let prefixNormSq = 0
    for (let i = 0; i < 1024; i += 1) {
      normSq += truncated[i] * truncated[i]
      prefixNormSq += full[i] * full[i]
    }
    expect(Math.sqrt(normSq)).toBeCloseTo(1, 5)

    const prefixNorm = Math.sqrt(prefixNormSq)
    for (let i = 0; i < 1024; i += 1) {
      expect(truncated[i]).toBeCloseTo(full[i] / prefixNorm, 5)
    }
  })

  it('supports number[] input and returns Float32Array', () => {
    const out = truncateAndNormalizeMrl([3, 4, 99, 100], 2)
    expect(out.length).toBe(2)
    expect(out[0]).toBeCloseTo(0.6, 6)
    expect(out[1]).toBeCloseTo(0.8, 6)
  })

  it('rejects shorter vectors, invalid targetDim, non-finite values, and zero-norm prefixes', () => {
    expect(() => truncateAndNormalizeMrl([1, 2, 3], 4)).toThrow(/at least 4/)
    expect(() => truncateAndNormalizeMrl([1, 2, 3], 0)).toThrow(/Invalid targetDim/)
    expect(() => truncateAndNormalizeMrl([1, 2, 3], -2)).toThrow(/Invalid targetDim/)
    expect(() => truncateAndNormalizeMrl([1, 2, 3], 1.5)).toThrow(/Invalid targetDim/)
    expect(() => truncateAndNormalizeMrl([1, Number.NaN, 3], 2)).toThrow(/Non-finite/)
    expect(() => truncateAndNormalizeMrl([1, Number.POSITIVE_INFINITY, 3], 2)).toThrow(/Non-finite/)
    expect(() => truncateAndNormalizeMrl([0, 0, 5], 2)).toThrow(/zero-norm/)
  })

  it('validates parameterized dimensions with ensureEmbeddingDim', () => {
    expect(() => ensureEmbeddingDim(new Array(1024).fill(0), 1024)).not.toThrow()
    expect(() => ensureEmbeddingDim(new Float32Array(256), 256)).not.toThrow()
    expect(() => ensureEmbeddingDim(new Array(1024).fill(0))).toThrow(/expected 4096, got 1024/)
    expect(() => ensureEmbeddingDim(new Array(10).fill(0), 0)).toThrow(/Invalid expected embedding dimension/)
  })
})
