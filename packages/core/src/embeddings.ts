export const DEFAULT_LOCAL_EMBEDDING_DIM = 4096
export const DEFAULT_SERVER_EMBEDDING_DIM = 1024
export const EMBEDDING_DIM = DEFAULT_LOCAL_EMBEDDING_DIM

export type EmbeddingVector = Float32Array | number[]

export interface EmbeddingClient {
  readonly dimensions: number
  embed(
    texts: string[],
    options?: {
      apiKey?: string
      signal?: AbortSignal
      timeoutMs?: number
    }
  ): Promise<EmbeddingVector[]>
}

export function ensureEmbeddingDim(
  embedding: ArrayLike<number>,
  expectedDim: number = DEFAULT_LOCAL_EMBEDDING_DIM
): void {
  if (!Number.isInteger(expectedDim) || expectedDim <= 0) {
    throw new Error(`Invalid expected embedding dimension: ${expectedDim}`)
  }
  if (embedding.length !== expectedDim) {
    throw new Error(`Embedding dimension mismatch: expected ${expectedDim}, got ${embedding.length}`)
  }
}

export function truncateAndNormalizeMrl(
  vec: ArrayLike<number>,
  targetDim: number
): Float32Array {
  if (!Number.isInteger(targetDim) || targetDim <= 0) {
    throw new Error(`Invalid targetDim: ${targetDim}`)
  }
  if (vec.length < targetDim) {
    throw new Error(`Embedding dimension mismatch: expected at least ${targetDim}, got ${vec.length}`)
  }

  const out = new Float32Array(targetDim)
  let normSq = 0
  for (let i = 0; i < targetDim; i += 1) {
    const value = vec[i]
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      throw new Error(`Non-finite embedding value at index ${i}`)
    }
    normSq += value * value
  }

  if (normSq === 0 || !Number.isFinite(normSq)) {
    throw new Error('Cannot normalize zero-norm embedding vector')
  }

  const invNorm = 1 / Math.sqrt(normSq)
  for (let i = 0; i < targetDim; i += 1) {
    out[i] = vec[i] * invNorm
  }
  return out
}
