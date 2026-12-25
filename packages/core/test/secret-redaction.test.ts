import { describe, expect, it } from 'vitest'
import { redactSecrets, redactSecretValues } from '@claude-memory/core'

const REDACTED = '[REDACTED]'
const OPAQUE = 'fixture-value_63XY'
const DOTTED = 'abc.def'
const KEY_SUFFIX = 'AbCdEf0123456789_-AbCdEf'
const PROXY_KEY = `ap-${'a9'.repeat(24)}`

describe('redactSecrets', () => {
  it.each([
    PROXY_KEY,
    ...['sk-', 'sk-ant-', 'sk-proj-', 'sk-or-v1-'].map(prefix => `${prefix}${KEY_SUFFIX}`),
    ...[...'pousr'].map(prefix => `gh${prefix}_${KEY_SUFFIX.replace('-', '_')}`),
    `github_pat_${'a1_'.repeat(8)}`,
    ...['AKIA', 'ASIA'].map(prefix => `${prefix}${'B2'.repeat(8)}`),
    ...[...'baprs'].map(prefix => `xox${prefix}-123456-abcDEF`),
    `AIza${'bC5_-'.repeat(7)}`
  ])('redacts recognized token %s', token => {
    expect(redactSecrets(`credential: (${token})`)).toBe(`credential: (${REDACTED})`)
  })

  it.each([
    'X-Api-Key', 'x-goog-api-key', 'X-Ai-Proxy-Internal-Secret',
    'x-memory-internal-secret', 'x-memory-openrouter-key', 'Proxy-Authorization', 'Authorization'
  ])('redacts %s in text, curl arguments and JSON', header => {
    expect(redactSecrets(`${header}: ${OPAQUE}\nContent-Type: text/plain`))
      .toBe(`${header}: ${REDACTED}\nContent-Type: text/plain`)
    expect(redactSecrets(`curl -H '${header}: ${OPAQUE}' https://example.test`))
      .toBe(`curl -H '${header}: ${REDACTED}' https://example.test`)
    expect(JSON.parse(redactSecrets(JSON.stringify({ [header]: OPAQUE }))))
      .toEqual({ [header]: REDACTED })
  })

  it('redacts cookie headers in full and keeps the following header', () => {
    const raw = 'Cookie: sid=opaque1; theme=dark\r\nSet-Cookie: auth=opaque2; HttpOnly; Secure\r\nAccept: */*'
    expect(redactSecrets(raw)).toBe(`Cookie: ${REDACTED}\r\nSet-Cookie: ${REDACTED}\r\nAccept: */*`)
    expect(redactSecrets(`curl -H 'Cookie: sid="${OPAQUE}"; theme=dark'`)).toBe(`curl -H 'Cookie: ${REDACTED}'`)
  })

  it('redacts Bearer and Basic credentials and preserves their scheme', () => {
    expect(redactSecrets('Authorization: Bearer abc+def/ghi==\nproxy-authorization: Basic dTpw'))
      .toBe(`Authorization: Bearer ${REDACTED}\nproxy-authorization: Basic ${REDACTED}`)
    expect(redactSecrets('bEaReR abc.def-ghi_123 and Basic dXNlcjpwYXNz'))
      .toBe(`bEaReR ${REDACTED} and Basic ${REDACTED}`)
    expect(redactSecrets(`Authorization: Token ${OPAQUE}`)).toBe(`Authorization: Token ${REDACTED}`)
    expect(redactSecrets(`{"Authorization":"Token ${OPAQUE}"}`)).toBe(`{"Authorization":"Token ${REDACTED}"}`)
  })

  it.each([
    'MEMORY_INTERNAL_SECRET', 'FALLBACK_AUTH_TOKEN', 'GOOGLE_OAUTH_CLIENT_SECRET',
    'OPENROUTER_API_KEY', 'JEV_API_KEY', 'DB_PASSWORD', 'DB_PASSWD', 'SSH_PRIVATE_KEY',
    'S3_ACCESS_KEY', 'API_KEY', 'AUTH_TOKEN', 'CLIENT_SECRET', 'INTERNAL_SECRET',
    'HETZNER_TOKEN', 'CLOUDFLARE_API_TOKEN', 'PGPASSWORD', 'MYSQL_PWD', 'SECRET_KEY',
    'JWT_SECRET', 'AWS_SECRET_ACCESS_KEY', 'AWS_SESSION_TOKEN'
  ])('scrubs %s and preserves name, quotes, and comments', name => {
    expect(redactSecrets(`${name}=${OPAQUE}\r\nexport ${name} = "quoted \\"value" # keep`))
      .toBe(`${name}=${REDACTED}\r\nexport ${name} = "${REDACTED}" # keep`)
  })

  it.each([
    'internalSecret', 'api_key', 'apiKey', 'access_token', 'accessToken', 'refresh_token',
    'refreshToken', 'client_secret', 'clientSecret', 'password', 'private_key', 'privateKey',
    'auth_token', 'authToken', 'secret', 'GOOGLE_OAUTH_CLIENT_SECRET', 'SecretAccessKey', 'SessionToken'
  ])('redacts %s and keeps serialized JSON valid', name => {
    const raw = JSON.stringify({ [name]: `escaped "value"\nand ${OPAQUE}`, other: 'keep' }, null, 2)
    expect(redactSecrets(raw)).toBe(JSON.stringify({ [name]: REDACTED, other: 'keep' }, null, 2))
  })

  it('redacts inline assignments, quoted key-value pairs, and JSON-escaped tool output', () => {
    const shell = `export DB_PASSWORD='password with spaces'; API_KEY=comma,separated pnpm test`
    expect(redactSecrets(shell)).toBe(`export DB_PASSWORD='${REDACTED}'; API_KEY=${REDACTED} pnpm test`)
    expect(redactSecrets(`internalSecret: '${OPAQUE}'`)).toBe(`internalSecret: '${REDACTED}'`)
    expect(redactSecrets(`internalSecret: ${OPAQUE} # keep`)).toBe(`internalSecret: ${REDACTED} # keep`)
    const nested = JSON.stringify({ stdout: `JEV_API_KEY=${OPAQUE}\n{"internalSecret":"${OPAQUE}"}\nPORT=8080` })
    expect(JSON.parse(redactSecrets(nested))).toEqual({ stdout: `JEV_API_KEY=${REDACTED}\n{"internalSecret":"${REDACTED}"}\nPORT=8080` })
  })

  it.each([
    ['password=', 'FakeValueForTestOnly123', ''],
    ['spring.datasource.password=', OPAQUE, ''],
    ['api_key=', OPAQUE, ''],
    ['password="', OPAQUE, '"'],
    ["clientSecret = '", OPAQUE, "' # keep"],
    ['password=', DOTTED, ''],
    ['DB_PASSWORD = ', DOTTED, ''],
    ['password = ', 'FakeValue(', '']
  ])('scrubs %s%s%s while preserving syntax', (prefix, value, suffix) => {
    const cleaned = prefix + REDACTED + suffix
    expect(redactSecrets(prefix + value + suffix)).toBe(cleaned)
    expect(redactSecrets(cleaned)).toBe(cleaned)
  })

  it('scrubs query credentials while keeping adjacent parameters and fragments', () => {
    const url = `https://example.test/?password=${OPAQUE}&page=2&api_key=${OPAQUE}&token=${DOTTED}#section`
    const cleaned = url.replaceAll(OPAQUE, REDACTED).replace(DOTTED, REDACTED)
    expect(redactSecrets(url)).toBe(cleaned)
    expect(redactSecrets(cleaned)).toBe(cleaned)
  })

  it('redacts matches in grep and diff output and includes ampersands in unquoted dotenv values', () => {
    const raw = [`.env:4:CLIENT_SECRET=${OPAQUE}`, `12:AWS_SESSION_TOKEN=${OPAQUE}`, '-DB_PASSWORD=abc&def', `+DB_PASSWORD=${OPAQUE}`, `-${PROXY_KEY}`, `+${PROXY_KEY}`]
    expect(redactSecrets(raw.join('\n'))).toBe([
      `.env:4:CLIENT_SECRET=${REDACTED}`, `12:AWS_SESSION_TOKEN=${REDACTED}`, `-DB_PASSWORD=${REDACTED}`, `+DB_PASSWORD=${REDACTED}`, `-${REDACTED}`, `+${REDACTED}`
    ].join('\n'))
    expect(redactSecrets(`SecretAccessKey: ${OPAQUE}\nSessionToken: ${OPAQUE}`))
      .toBe(`SecretAccessKey: ${REDACTED}\nSessionToken: ${REDACTED}`)
  })

  it('scrubs an escaped Write argument clipped at 16 KiB while preserving its valid prefix', () => {
    const clipAt = 16 * 1024
    const input = JSON.stringify({ file_path: '.env', content: `PORT=1000\nDB_PASSWORD=${OPAQUE}\n# "notes"\n${'x'.repeat(clipAt)}` }).slice(0, clipAt)
    const cleaned = redactSecrets(input)
    expect(cleaned).toBe(input.replace(OPAQUE, REDACTED))
    expect(redactSecrets(cleaned)).toBe(cleaned)
    expect(JSON.parse(`${cleaned}"}`).content).toContain(`# "notes"\n`)
  })

  it.each(['\\', '\\u00'])('redacts an unclosed escaped string ending in %s', suffix => {
    const prefix = '{"content":"PORT=1000\\nSECRET_KEY='
    expect(redactSecrets(`${prefix}${OPAQUE}${suffix}`)).toBe(`${prefix}${REDACTED}`)
    expect(redactSecrets(`{"internalSecret":"${OPAQUE}`)).toBe(`{"internalSecret":"${REDACTED}`)
  })

  it('redacts an unterminated PEM up to the last key line, including in escaped text', () => {
    const pem = '-----BEGIN RSA PRIVATE KEY-----\r\nProc-Type: 4,ENCRYPTED\r\n\r\nZmFrZXByaXZhdGVrZXk=\r\nYW5vdGhlcmxpbmU'
    const remainder = '\r\nPORT=1000'
    expect(redactSecrets(pem)).toBe(REDACTED)
    expect(redactSecrets(pem + remainder)).toBe(REDACTED + remainder)
    expect(redactSecrets(JSON.stringify({ stdout: pem + remainder }))).toBe(JSON.stringify({ stdout: REDACTED + remainder }))
  })

  it('scrubs an empty-username URL and avoids quadratic scheme matching', () => {
    const url = `redis://:${OPAQUE}@localhost:6379`
    const redactedUrl = `redis://:${REDACTED}@localhost:6379`
    const repeated = 'a.b.'.repeat(8 * 1024)
    expect(redactSecrets(url)).toBe(redactedUrl)
    for (const [raw, expected] of [[repeated, repeated], [`${repeated} ${url}`, `${repeated} ${redactedUrl}`]]) {
      expect(redactSecrets(raw)).toBe(expected)
      const elapsed = Array.from({ length: 3 }, () => {
        const start = performance.now()
        redactSecrets(raw)
        return performance.now() - start
      })
      expect(Math.min(...elapsed)).toBeLessThan(10)
    }
  })

  it('redacts PEM blocks, credentialed URLs, and explicit caller secrets', () => {
    const pem = '-----BEGIN OPENSSH PRIVATE KEY-----\r\nZmFrZS1rZXk=\r\n-----END OPENSSH PRIVATE KEY-----'
    const url = 'postgresql://db-user:p@ss%3Aword@db.example.test:5432?contact=user@example.test'
    const literal = 'opaque caller / value'
    const raw = `${pem}\nUse ${url} or ${literal}`
    const cleaned = redactSecrets(raw, [undefined, ' ', literal])
    expect(cleaned).toBe(`${REDACTED}\nUse postgresql://db-user:${REDACTED}@db.example.test:5432?contact=user@example.test or ${REDACTED}`)
    expect(redactSecrets(cleaned, [literal])).toBe(cleaned)
    expect(redactSecrets(JSON.stringify({ pem }))).toBe(JSON.stringify({ pem: REDACTED }))
  })

  it.each(['', '<insert token>', '...', 'changeme', 'REDACTED', REDACTED, '$FOO', '${FOO}', 'true', 'false'])
    ('keeps empty values, placeholders, flags, and environment references (%s)', value => {
      const raw = [
        `API_KEY=${value}`, `export DB_PASSWORD='${value}'`, `password=${value}`,
        `?api_key=${value}&page=2`, JSON.stringify({ secret: value })
      ].join('\n')
      expect(redactSecrets(raw)).toBe(raw)
      expect(redactSecretValues({ secret: value })).toEqual({ secret: value })
    })

  it('keeps ordinary code, hashes, paths, env vars, and example syntax', () => {
    const raw = [
      'git show d91d62b6d84db026c83000d490a444e13c6a9c5e',
      '/opt/releases/01234567-89ab-cdef-0123-456789abcdef/src/token.ts',
      'const token = req.headers.get("Authorization")',
      'password = opts.password',
      'password = getPassword()',
      'api_key=config.get("service.api_key")',
      'password = "{db_password}"',
      'aws_secret_access_key = xxx',
      'client(openai_api_key=..., name="test")',
      'https://example.test?api_key=${encodeURIComponent(API_KEY)}',
      'password == other',
      'password === other',
      'const API_KEY = process.env.API_KEY',
      'type Settings = { password: string; apiKey: string }',
      '  password: string\n  apiKey: process.env.API_KEY',
      'cookie: string; expiry: number',
      'apiKey: this.openRouterApiKey\napiKey: opts.bar\nclientSecret: config.secret\napiKey: getKey()',
      'Authorization: this.authorization\nAuthorization: getKey()\nx-api-key: config.key',
      'PORT=8080 NODE_ENV=production DB_PATH=/opt/app/data',
      'Basic authentication and Bearer token setup at ssh://git@example.test/repo',
      'http://example.test:8080?contact=user@example.test',
      'Bearer <token>; x-api-key: <your key here>',
      'task-sk-prefix ap-0123456789 sk-short'
    ].join('\n')
    expect(redactSecrets(raw)).toBe(raw)
  })

  it('copies structured tool arguments with sensitive leaves redacted', () => {
    const input = Object.freeze({
      args: Object.freeze([{ internalSecret: OPAQUE, command: `API_KEY=${OPAQUE}` }]),
      headers: { 'Set-Cookie': `session=${OPAQUE}; HttpOnly` },
      env: { JEV_API_KEY: OPAQUE, NODE_ENV: 'production' },
      apiKey: null,
      password: '${ENV_PASSWORD}'
    })
    expect(redactSecretValues(input)).toEqual({
      args: [{ internalSecret: REDACTED, command: `API_KEY=${REDACTED}` }],
      headers: { 'Set-Cookie': REDACTED },
      env: { JEV_API_KEY: REDACTED, NODE_ENV: 'production' },
      apiKey: null,
      password: '${ENV_PASSWORD}'
    })
    expect(input.args[0]!.internalSecret).toBe(OPAQUE)
  })
})
