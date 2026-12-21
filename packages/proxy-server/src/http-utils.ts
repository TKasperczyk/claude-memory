export class BodyTooLargeError extends Error {
  readonly maxBytes: number

  constructor(maxBytes: number) {
    super(`Request body too large (max ${maxBytes} bytes)`)
    this.name = 'BodyTooLargeError'
    this.maxBytes = maxBytes
  }
}

export function noStoreJson(
  data: unknown,
  status = 200,
  extraHeaders: Record<string, string> = {}
): Response {
  return Response.json(data, {
    status,
    headers: {
      'Cache-Control': 'no-store',
      ...extraHeaders
    }
  })
}

export function errorJson(
  status: number,
  message: string,
  extraHeaders: Record<string, string> = {}
): Response {
  return noStoreJson({ error: { type: 'proxy_error', message } }, status, extraHeaders)
}

export async function readBytesWithLimit(req: Request, maxBytes: number): Promise<Uint8Array> {
  const contentLengthRaw = req.headers.get('content-length')
  if (contentLengthRaw !== null) {
    const contentLength = Number(contentLengthRaw)
    if (Number.isFinite(contentLength) && contentLength > maxBytes) {
      try {
        await req.body?.cancel()
      } catch {
        // ignore cancel errors
      }
      throw new BodyTooLargeError(maxBytes)
    }
  }

  if (!req.body) {
    const buf = new Uint8Array(await req.arrayBuffer())
    if (buf.byteLength > maxBytes) {
      throw new BodyTooLargeError(maxBytes)
    }
    return buf
  }

  const reader = req.body.getReader()
  const chunks: Uint8Array[] = []
  let totalBytes = 0
  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      if (!value) continue
      totalBytes += value.byteLength
      if (totalBytes > maxBytes) {
        try {
          await reader.cancel()
        } catch {
          // ignore cancel errors
        }
        throw new BodyTooLargeError(maxBytes)
      }
      chunks.push(value)
    }
  } finally {
    try {
      reader.releaseLock()
    } catch {
      // ignore release errors
    }
  }

  if (chunks.length === 1) {
    return chunks[0]!
  }

  const combined = new Uint8Array(totalBytes)
  let offset = 0
  for (const chunk of chunks) {
    combined.set(chunk, offset)
    offset += chunk.byteLength
  }
  return combined
}

export async function readUtf8WithLimit(req: Request, maxBytes: number): Promise<string> {
  const bytes = await readBytesWithLimit(req, maxBytes)
  return new TextDecoder().decode(bytes)
}

const SECRET_TOKEN_RE =
  /\b(?:sk-[a-zA-Z0-9_-]{8,}|Bearer\s+[^\s,;'"`]+|Basic\s+[A-Za-z0-9+/=]{12,}|(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{30,})/gi
const SECRET_HEADER_RE =
  /\b(x-api-key|x-memory-internal-secret|x-memory-openrouter-key|x-ai-proxy-internal-secret)(\s*[:=]\s*)[^\s,;'"`]+/gi
const ABS_PATH_RE = /(?:\/(?:home|opt|var|tmp|etc|srv|root|Users|run)\/[^\s"'`):,]+|[A-Za-z]:\\[^\s"'`):,]+)/g
const SQLITE_INTERNAL_RE = /\bSQLITE_[A-Z_]+\b/i

/**
 * Redacts explicit caller secrets and common credential patterns while preserving
 * multiline structure and file paths (suitable for replay captures).
 */
export function redactSecretsInText(
  text: string,
  secrets: Array<string | undefined> = []
): { text: string; redacted: boolean } {
  let out = text
  for (const secret of secrets) {
    if (!secret) continue
    const trimmed = secret.trim()
    if (!trimmed) continue
    out = out.split(trimmed).join('[REDACTED]')
  }
  out = out
    .replace(SECRET_TOKEN_RE, '[REDACTED]')
    .replace(SECRET_HEADER_RE, '$1$2[REDACTED]')
  return { text: out, redacted: out !== text }
}

export function sanitizeClientErrorMessage(
  error: unknown,
  secrets: Array<string | undefined> = [],
  fallback = 'Internal storage error'
): string {
  const raw = error instanceof Error ? error.message : String(error ?? '')
  const singleLine = raw.split(/\r?\n/, 1)[0]?.trim() ?? ''
  if (!singleLine) return fallback

  if (SQLITE_INTERNAL_RE.test(singleLine) || /\bdatabase is locked\b/i.test(singleLine)) {
    return 'Storage operation failed'
  }

  const sanitized = redactSecretsInText(singleLine, secrets).text
    .replace(ABS_PATH_RE, '[path]')
    .trim()

  if (!sanitized) return fallback
  return sanitized.length > 300 ? `${sanitized.slice(0, 297)}...` : sanitized
}

export async function runWithConcurrencyLimit<T, R>(
  items: readonly T[],
  concurrency: number,
  worker: (item: T, index: number) => Promise<R>
): Promise<R[]> {
  if (items.length === 0) return []
  const limit = Math.max(1, Math.min(items.length, Math.trunc(concurrency) || 1))
  const results = new Array<R>(items.length)
  let nextIndex = 0

  const runWorker = async (): Promise<void> => {
    while (true) {
      const idx = nextIndex
      if (idx >= items.length) return
      nextIndex += 1
      results[idx] = await worker(items[idx]!, idx)
    }
  }

  await Promise.all(Array.from({ length: limit }, () => runWorker()))
  return results
}

export class NamespaceApiKeyRegistry {
  private readonly byNamespace = new Map<string, Map<string, string>>()

  setUserKey(namespace: string, userId: string, apiKey: string): void {
    const ns = namespace.trim()
    if (!ns) return
    const uid = userId.trim() || 'anonymous'
    const trimmedKey = apiKey.trim()
    if (!trimmedKey) {
      this.clearUserKey(ns, uid)
      return
    }
    let nsMap = this.byNamespace.get(ns)
    if (!nsMap) {
      nsMap = new Map<string, string>()
      this.byNamespace.set(ns, nsMap)
    }
    nsMap.delete(uid)
    nsMap.set(uid, trimmedKey)
  }

  clearUserKey(namespace: string, userId: string): void {
    const ns = namespace.trim()
    if (!ns) return
    const uid = userId.trim() || 'anonymous'
    const nsMap = this.byNamespace.get(ns)
    if (!nsMap) return
    nsMap.delete(uid)
    if (nsMap.size === 0) {
      this.byNamespace.delete(ns)
    }
  }

  resolveForNamespace(namespace: string, defaultKey?: string): string | undefined {
    const ns = namespace.trim()
    if (ns) {
      const nsMap = this.byNamespace.get(ns)
      if (nsMap && nsMap.size > 0) {
        let latest: string | undefined
        for (const key of nsMap.values()) {
          latest = key
        }
        if (latest) return latest
      }
    }
    return defaultKey?.trim() || undefined
  }

  hasUserKey(namespace: string): boolean {
    const ns = namespace.trim()
    if (!ns) return false
    const nsMap = this.byNamespace.get(ns)
    return Boolean(nsMap && nsMap.size > 0)
  }

  clearNamespace(namespace: string): void {
    const ns = namespace.trim()
    if (!ns) return
    this.byNamespace.delete(ns)
  }
}
