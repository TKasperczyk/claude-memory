const REDACTED = '[REDACTED]'

const SECRET_FIELD_NAMES = 'internal_?secret|api_?key|access_?token|refresh_?token|client_?secret|password|private_?key|auth_?token|secret|secret_?access_?key|session_?token'
const COOKIE_HEADER_NAMES = 'cookie|set-cookie'
const SECRET_HEADER_NAMES = 'authorization|proxy-authorization|x-api-key|x-goog-api-key|x-ai-proxy-internal-secret|x-memory-internal-secret|x-memory-openrouter-key'
const SECRET_PROPERTY_NAMES = `${SECRET_FIELD_NAMES}|${SECRET_HEADER_NAMES}|${COOKIE_HEADER_NAMES}`
const SECRET_PROPERTY = new RegExp(`^(?:${SECRET_PROPERTY_NAMES})$`, 'i')
const SECRET_ENV_NAMES = 'PGPASSWORD|MYSQL_PWD|(?:[A-Z][A-Z0-9_]*_)?(?:SECRET|SECRET_KEY|TOKEN|API_KEY|PASSWORD|PASSWD|PRIVATE_KEY|ACCESS_KEY)'
const SECRET_ENV_NAME = new RegExp(`^(?:${SECRET_ENV_NAMES})$`, 'i')
const QUOTED_PROPERTY_NAMES = `${SECRET_PROPERTY_NAMES}|${SECRET_ENV_NAMES}`

const MAX_JSON_STRING_DEPTH = 4
const JSON_STRING = /(?<!\\)"(?:[^"\\\r\n]|\\[^\r\n])*("|\\?$)/g
const PARTIAL_JSON_ESCAPE = /(?<!\\)((?:\\\\)*)\\(?:u[\da-fA-F]{0,3})?$/
const QUOTED_VALUE = String.raw`"(?:[^"\\]|\\[\s\S])*"|'(?:[^'\\]|\\[\s\S])*'`
const UNCLOSED_JSON_VALUE = String.raw`"(?:[^"\\\r\n]|\\[^\r\n])*\\?$`
const ANGLE_PLACEHOLDER = String.raw`<[^<>\r\n]*>`
const NON_JSON_ESCAPE = String.raw`\\(?![rn"])`
const HEADER_VALUE = String.raw`(?:${ANGLE_PLACEHOLDER}|(?:${NON_JSON_ESCAPE}|[^\s\\"'\x60,;&|])+)`
const SECRET_ASSIGNMENT = String.raw`(?:${SECRET_ENV_NAMES}|${SECRET_FIELD_NAMES})[ \t]*=(?![=>])[ \t]*`
// An ampersand separates query parameters but can be part of an unquoted dotenv password.
const QUERY_ASSIGNMENT = new RegExp(
  String.raw`([?&]${SECRET_ASSIGNMENT})(${QUOTED_VALUE}|${ANGLE_PLACEHOLDER}|(?:${NON_JSON_ESCAPE}|[^\s\\"'\x60&#<>])+)`, 'gi'
)
const ENV_ASSIGNMENT = new RegExp(
  String.raw`(^[+-][ \t]*|^(?:[^:\r\n]+:)?\d+:[ \t]*|^|(?<![ \t])[ \t]+|&&|[\r\n.;|("'\x60])(${SECRET_ASSIGNMENT})(?!#)(` +
    String.raw`${QUOTED_VALUE}|${ANGLE_PLACEHOLDER}|(?:${NON_JSON_ESCAPE}|[^\s\\"'\x60;|])+)`, 'gim'
)
const SECRET_FIELD = new RegExp(
  String.raw`(?<![\w$."'-])((?:"(?:${QUOTED_PROPERTY_NAMES})"|'(?:${QUOTED_PROPERTY_NAMES})'|(?:${SECRET_FIELD_NAMES}))\s*:\s*)(?:(${QUOTED_VALUE})|(${UNCLOSED_JSON_VALUE}))`, 'gi'
)
const BARE_SECRET_FIELD = new RegExp(
  String.raw`^([ \t]*(?:${SECRET_FIELD_NAMES})[ \t]*:[ \t]*)(${HEADER_VALUE})(?=[ \t]*(?:#|\r?$))`, 'gim'
)
const HEADER_AUTH_SCHEMES = 'Bearer|Basic|Token'
const HEADER_AUTH_SCHEME = new RegExp(`^(?:${HEADER_AUTH_SCHEMES})[ \\t]+`, 'i')
const SECRET_HEADER = new RegExp(
  String.raw`(?<![\w$.-])((?:${SECRET_HEADER_NAMES})[ \t]*[:=][ \t]*)(` +
    String.raw`(?:${HEADER_AUTH_SCHEMES})[ \t]+${HEADER_VALUE}|${QUOTED_VALUE}|${HEADER_VALUE})`, 'gi'
)
const COOKIE_HEADER = new RegExp(
  String.raw`(?<![\w$.-])((?:${COOKIE_HEADER_NAMES})[ \t]*:[ \t]*)([!#$%&*+.\x5e_\x60|~\w-]+=(?:${NON_JSON_ESCAPE}|(?<==)"[^"\r\n]*"|[^\r\n\\"'\x60])*)`, 'gi'
)

const PRIVATE_KEY_BEGIN = '-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----'
const PRIVATE_KEY_BLOCK = new RegExp(`${PRIVATE_KEY_BEGIN}(?:(?!-----BEGIN )[\\s\\S])*?-----END [A-Z0-9 ]*PRIVATE KEY-----`, 'g')
const TRUNCATED_PRIVATE_KEY = new RegExp(
  String.raw`${PRIVATE_KEY_BEGIN}(?:(?:\r?\n|(?:\\r)?\\n)[ \t]*(?:(?:[a-zA-Z0-9+/]+={0,2}|(?:Proc-Type|DEK-Info):[^\r\n\\]*)[ \t]*)?(?=\r?\n|(?:\\r)?\\n|["'\x60]|$))*`, 'g'
)
const CREDENTIALED_URL = /(?<![\w.+-])([a-z][a-z0-9+.-]{0,31}:\/\/[^\s/?:#@<>"'`]*:)([^\s/?#<>"'`]+)(@(?=[^\s/?#@<>"'`]))/gi
const AUTH_TOKEN = /\b(Bearer|Basic)([ \t]+)([A-Za-z0-9._~+/-]+=*)(?![A-Za-z0-9._~+/=-])/gi
const API_TOKEN = /(?:(?<=^-)|(?<![\w-]))(?:ap-[a-f0-9]{48}|sk-(?:(?:ant-|proj-|or-v1-)[A-Za-z0-9_+/-]{8,}={0,2}|[A-Za-z0-9_-]{20,})|gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}|(?:AKIA|ASIA)[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{35})(?![\w-])/gm
const PLACEHOLDER = /^(?:<[^<>\r\n]*>|\.{3}|…|changeme|redacted|\[redacted\]|\$(?:[a-z_]\w*|\{[a-z_]\w*\})|(?:process|import\.meta)\.env\.\w+|true|false)$/i
const ASSIGNMENT_PLACEHOLDER = /^(?:\.{3},|x{3,}|(["']?)\{[a-z_]\w*\}\1)$/i
const BARE_TYPE = /^(?:string|number|boolean|unknown|any|null|undefined)$/
const JS_REFERENCE = /^(?!eyJ)[a-zA-Z_$][\w$]*(?:(?:\??\.[a-zA-Z_$][\w$]*)+(?:\([^()]*\))?|\([^()]*\))$/
const AUTH_SCHEME_LABEL = /^(?:token|tokens|auth|authentication|scheme)$/i

function isPlaceholder(value: string): boolean {
  const trimmed = value.trim()
  return trimmed.length === 0 || PLACEHOLDER.test(trimmed)
}

function redactValue(value: string, preserveScheme = false): string {
  const unquoted = value[0] === '"' || value[0] === "'" ? value.slice(1, -1) : value
  if (isPlaceholder(unquoted)) return value
  const scheme = preserveScheme ? HEADER_AUTH_SCHEME.exec(unquoted)?.[0] : undefined
  if (scheme && isPlaceholder(unquoted.slice(scheme.length))) return value
  const replacement = `${scheme ?? ''}${REDACTED}`
  return unquoted === value ? replacement : `${value[0]}${replacement}${value[0]}`
}

/** Redact recognizable credentials from a memory or log copy of a string. */
export function redactSecrets(text: string, secrets: readonly (string | undefined)[] = []): string {
  return redactText(text, secrets, 0)
}

function redactText(text: string, secrets: readonly (string | undefined)[], depth: number): string {
  for (const secret of secrets) {
    const literal = secret?.trim()
    if (literal && !isPlaceholder(literal)) text = text.split(literal).join(REDACTED)
  }

  if (depth < MAX_JSON_STRING_DEPTH) {
    text = text.replace(JSON_STRING, (match, closing: string) => {
      // Some tool arguments are clipped mid-string, possibly inside an escape.
      if (!match.includes('\\')) return match
      let serialized = match
      if (closing !== '"') serialized = `${match.replace(PARTIAL_JSON_ESCAPE, '$1')}"`
      try {
        const decoded = JSON.parse(serialized) as string
        const redacted = redactText(decoded, secrets, depth + 1)
        if (redacted === decoded) return match
        const encoded = JSON.stringify(redacted)
        return closing === '"' ? encoded : encoded.slice(0, -1)
      } catch {
        return match
      }
    })
  }

  if (text.includes('://')) text = text.replace(CREDENTIALED_URL, `$1${REDACTED}$3`)
  text = text.replace(PRIVATE_KEY_BLOCK, REDACTED).replace(TRUNCATED_PRIVATE_KEY, REDACTED)
  if (text.includes(':') || text.includes('=')) {
    text = text
      .replace(SECRET_FIELD, (_match, prefix, value, unclosed) =>
        prefix + (unclosed ? `"${REDACTED}` : redactValue(value, true))
      )
      .replace(BARE_SECRET_FIELD, (match, prefix, value) =>
        BARE_TYPE.test(value) || JS_REFERENCE.test(value) ? match : prefix + redactValue(value)
      )
      .replace(COOKIE_HEADER, (_match, prefix, value: string) => {
        const trimmed = value.trimEnd()
        return prefix + redactValue(trimmed) + value.slice(trimmed.length)
      })
      .replace(SECRET_HEADER, (match, prefix, value) =>
        BARE_TYPE.test(value) || JS_REFERENCE.test(value) ? match : prefix + redactValue(value, true)
      )
      .replace(QUERY_ASSIGNMENT, (match, prefix, value) =>
        /^\$\{encodeURIComponent\(\w+\)\}$/.test(value) ? match : prefix + redactValue(value)
      )
      .replace(ENV_ASSIGNMENT, (match, leading, prefix, value, offset, input) => {
        // Preserve code references without exempting dotted passwords in KEY=value or URLs.
        if (/[a-z]/.test(prefix)) {
          if (ASSIGNMENT_PLACEHOLDER.test(value)) return match
          if (/[ \t]/.test(prefix) && JS_REFERENCE.test(value)) return match
          // A quoted argument ends the bare match at the opening parenthesis.
          if (/^[\w$.?]+\($/.test(value) && /["']/.test(input.charAt(offset + match.length))) return match
        }
        return leading + prefix + redactValue(value)
      })
  }
  return text
    .replace(AUTH_TOKEN, (match, scheme: string, space, token: string) => {
      if (isPlaceholder(token) || AUTH_SCHEME_LABEL.test(token)) return match
      if (scheme.toLowerCase() === 'basic') {
        // HTTP Basic credentials decode to user:password. Ordinary prose also
        // frequently puts a base64-shaped word after "basic".
        try {
          if (!atob(token).includes(':')) return match
        } catch {
          return match
        }
      }
      return `${scheme}${space}${REDACTED}`
    })
    .replace(API_TOKEN, REDACTED)
}

/** Copy a JSON-shaped value with its text leaves and named credential fields scrubbed. */
export function redactSecretValues(value: unknown, secrets: readonly (string | undefined)[] = []): unknown {
  if (typeof value === 'string') return redactSecrets(value, secrets)
  if (Array.isArray(value)) return value.map(item => redactSecretValues(item, secrets))
  if (value === null || typeof value !== 'object') return value
  return Object.fromEntries(Object.entries(value).map(([name, entry]) => {
    const sensitive = SECRET_PROPERTY.test(name) || SECRET_ENV_NAME.test(name)
    return [name, sensitive && typeof entry === 'string'
      ? (isPlaceholder(entry) ? entry : REDACTED)
      : redactSecretValues(entry, secrets)]
  }))
}
