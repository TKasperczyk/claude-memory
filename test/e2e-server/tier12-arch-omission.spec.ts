import fs from 'node:fs'
import path from 'node:path'
import os from 'node:os'
import { afterEach, describe, expect, it } from 'bun:test'
import { Database } from 'bun:sqlite'
import ts from 'typescript'
import {
  CORE_PACKAGE_DIR,
  DEFAULT_EMBEDDING_DIM,
  LOCAL_EMBEDDING_DIM,
  REAL_USER_MEMORY_DIR,
  REPO_ROOT,
  buildAnthropicFailedBashTurn,
  buildAnthropicMessagesPayload,
  buildCodexCompactPayload,
  buildCodexResponsesPayload,
  cleanupAllEphemeralDirs,
  collectTsSourceFiles,
  computeAnthropicPrefixHash,
  countCacheBreakpoints,
  createEphemeralDataDir,
  inspectDbFilePermissions,
  inspectEmbeddingBlob,
  inspectFts5Table,
  inspectSqliteStructure,
  loadCorePackage,
  spawnSidecar,
  startMockAnthropicProxyServer,
  startMockOpenRouterServer,
  stripComments,
  type EphemeralDataDir,
  type MockAnthropicProxyServer,
  type MockOpenRouterServer,
  type SidecarHandle,
} from './_harness.ts'

const activeSidecars: SidecarHandle[] = []
const activeOpenRouters: MockOpenRouterServer[] = []
const activeAnthropics: MockAnthropicProxyServer[] = []
const activeDirs: EphemeralDataDir[] = []

function trackDir(dir: EphemeralDataDir): EphemeralDataDir {
  activeDirs.push(dir)
  return dir
}

function trackOpenRouter(srv: MockOpenRouterServer): MockOpenRouterServer {
  activeOpenRouters.push(srv)
  return srv
}

function trackAnthropic(srv: MockAnthropicProxyServer): MockAnthropicProxyServer {
  activeAnthropics.push(srv)
  return srv
}

function trackSidecar(handle: SidecarHandle): SidecarHandle {
  activeSidecars.push(handle)
  return handle
}

afterEach(async () => {
  while (activeSidecars.length > 0) {
    const s = activeSidecars.pop()!
    await s.stop()
  }
  while (activeOpenRouters.length > 0) {
    activeOpenRouters.pop()!.stop()
  }
  while (activeAnthropics.length > 0) {
    activeAnthropics.pop()!.stop()
  }
  while (activeDirs.length > 0) {
    activeDirs.pop()!.cleanup()
  }
  cleanupAllEphemeralDirs()
})

// ===========================================================================
// Harness Self-Verification (5 tests — must pass immediately)
// ===========================================================================

describe('E2E Harness Self-Verification', () => {
  it('H-01: createEphemeralDataDir creates 0o700 dir under os.tmpdir(), never ~/.claude-memory, and cleans up', () => {
    const dataDir = createEphemeralDataDir('cm-h01-')
    const tmpRoot = path.resolve(os.tmpdir())

    expect(fs.existsSync(dataDir.dir)).toBe(true)
    expect(dataDir.dir.startsWith(tmpRoot + path.sep)).toBe(true)
    expect(dataDir.dir.startsWith(REAL_USER_MEMORY_DIR)).toBe(false)
    expect(dataDir.dbPath('ns1')).toBe(path.join(dataDir.dir, 'ns1.db'))
    expect(dataDir.socketPath('mem.sock').length).toBeLessThan(100)

    const stat = fs.statSync(dataDir.dir)
    expect(stat.mode & 0o777).toBe(0o700)

    dataDir.cleanup()
    expect(fs.existsSync(dataDir.dir)).toBe(false)
  })

  it('H-02: Mock OpenRouter server captures requests, enforces data_collection=deny, and supports 1024/4096/<1024/zeroNorm/429/latencyMs', async () => {
    const srv = trackOpenRouter(startMockOpenRouterServer())

    // Missing data_collection -> 400, still captured
    const badRes = await Bun.fetch(srv.embeddingsUrl, {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: 'Bearer sk-or-test' },
      body: JSON.stringify({ model: 'qwen/qwen3-embedding-8b', input: 'hello', dimensions: 1024 }),
    })
    expect(badRes.status).toBe(400)
    expect(srv.requests).toHaveLength(1)
    expect(srv.requests[0].authorization).toBe('Bearer sk-or-test')

    // Valid data_collection: deny -> 1024-dim unit vector
    const okRes = await Bun.fetch(srv.embeddingsUrl, {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: 'Bearer sk-or-user' },
      body: JSON.stringify({
        model: 'qwen/qwen3-embedding-8b',
        input: ['alpha', 'beta'],
        dimensions: 1024,
        provider: { data_collection: 'deny' },
      }),
    })
    expect(okRes.status).toBe(200)
    const okJson = (await okRes.json()) as { data: Array<{ embedding: number[] }> }
    expect(okJson.data).toHaveLength(2)
    expect(okJson.data[0].embedding).toHaveLength(1024)

    // 4096, <1024, zeroNorm, 429, latencyMs via enqueueBehavior
    srv.enqueueBehavior(
      { dimensions: 4096 },
      { dimensions: 512 },
      { zeroNorm: true, dimensions: 1024 },
      { status: 429, errorBody: { error: { message: 'rate limited' } } },
      { latencyMs: 60, dimensions: 1024 }
    )

    const callEmbed = (input = 'probe') =>
      Bun.fetch(srv.embeddingsUrl, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          model: 'qwen/qwen3-embedding-8b',
          input,
          provider: { data_collection: 'deny' },
        }),
      })

    const r4096 = (await (await callEmbed()).json()) as { data: Array<{ embedding: number[] }> }
    expect(r4096.data[0].embedding).toHaveLength(4096)

    const r512 = (await (await callEmbed()).json()) as { data: Array<{ embedding: number[] }> }
    expect(r512.data[0].embedding).toHaveLength(512)

    const rZero = (await (await callEmbed()).json()) as { data: Array<{ embedding: number[] }> }
    expect(rZero.data[0].embedding.every((v) => v === 0)).toBe(true)

    const r429 = await callEmbed()
    expect(r429.status).toBe(429)

    const t0 = performance.now()
    const rSlow = await callEmbed()
    const elapsed = performance.now() - t0
    expect(rSlow.status).toBe(200)
    expect(elapsed).toBeGreaterThanOrEqual(45)
  })

  it('H-03: Mock Anthropic OAuth proxy captures internal headers, cache_control, system, and returns tool_use JSON & SSE streams', async () => {
    const srv = trackAnthropic(
      startMockAnthropicProxyServer({
        toolUse: { name: 'emit_records', input: { records: [{ type: 'discovery', what: 'x' }] } },
        usage: { input_tokens: 200, output_tokens: 40, cache_read_input_tokens: 150 },
      })
    )

    const jsonRes = await Bun.fetch(srv.messagesUrl, {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        authorization: 'Bearer mem-proxy-key',
        'x-ai-proxy-internal-memory': '1',
      },
      body: JSON.stringify({
        model: 'claude-haiku-4-5-20251001',
        max_tokens: 1024,
        system: [{ type: 'text', text: 'sys', cache_control: { type: 'ephemeral' } }],
        messages: [{ role: 'user', content: 'extract' }],
      }),
    })
    expect(jsonRes.status).toBe(200)
    const jsonData = (await jsonRes.json()) as {
      stop_reason: string
      content: Array<{ type: string; name: string; input: unknown }>
    }
    expect(jsonData.stop_reason).toBe('tool_use')
    expect(jsonData.content[0].name).toBe('emit_records')

    expect(srv.requests).toHaveLength(1)
    expect(srv.requests[0].internalMemoryHeader).toBe('1')
    expect(srv.requests[0].authorization).toBe('Bearer mem-proxy-key')
    expect(srv.requests[0].cacheControls).toHaveLength(1)

    srv.enqueueResponse({ sse: true, text: 'streamed-answer' })
    const sseRes = await Bun.fetch(srv.messagesUrl, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'x-api-key': 'k-test' },
      body: JSON.stringify({
        model: 'claude-haiku-4-5-20251001',
        max_tokens: 512,
        stream: true,
        messages: [{ role: 'user', content: 'hello' }],
      }),
    })
    expect(sseRes.status).toBe(200)
    expect(sseRes.headers.get('content-type')).toContain('text/event-stream')
    const sseText = await sseRes.text()
    expect(sseText).toContain('event: message_start')
    expect(sseText).toContain('streamed-answer')
    expect(sseText).toContain('event: message_stop')
  })

  it('H-04: Read-only bun:sqlite inspector verifies 0o600 perms, WAL, FTS5 triggers, and 4096-byte unit-norm BLOBs', () => {
    const dir = trackDir(createEphemeralDataDir('cm-h04-'))
    const dbPath = dir.dbPath('synthetic')

    const db = new Database(dbPath)
    db.exec('PRAGMA journal_mode = WAL;')
    db.exec(`
      CREATE TABLE memories (
        id TEXT PRIMARY KEY,
        search_text TEXT NOT NULL,
        embedding BLOB NOT NULL
      );
      CREATE VIRTUAL TABLE memories_fts USING fts5(id UNINDEXED, search_text, content='memories', content_rowid='rowid');
      CREATE TRIGGER memories_ai AFTER INSERT ON memories BEGIN
        INSERT INTO memories_fts(rowid, id, search_text) VALUES (new.rowid, new.id, new.search_text);
      END;
    `)
    const vec = new Float32Array(DEFAULT_EMBEDDING_DIM)
    vec[0] = 0.6
    vec[1] = 0.8
    const rawBlob = new Uint8Array(vec.buffer)
    db.query('INSERT INTO memories (id, search_text, embedding) VALUES (?, ?, ?)').run(
      'mem-1',
      'wal sqlite fts5 test',
      rawBlob
    )
    db.close()
    fs.chmodSync(dbPath, 0o600)

    const perms = inspectDbFilePermissions(dbPath)
    expect(perms.exists).toBe(true)
    expect(perms.is0600).toBe(true)
    expect(perms.modeOctal).toBe('0600')

    const structure = inspectSqliteStructure(dbPath)
    expect(structure.journalMode).toBe('wal')
    expect(structure.tables).toContain('memories')
    expect(structure.ftsTables).toContain('memories_fts')
    expect(structure.triggers).toContain('memories_ai')

    const fts = inspectFts5Table(dbPath, 'memories_fts')
    expect(fts.exists).toBe(true)
    expect(fts.triggers).toContain('memories_ai')
    expect(fts.rowCount).toBe(1)

    const roDb = new Database(dbPath, { readonly: true })
    try {
      const row = roDb.query<{ embedding: Uint8Array }>('SELECT embedding FROM memories WHERE id = ?').get('mem-1')
      expect(row).not.toBeNull()
      const blobStats = inspectEmbeddingBlob(row!.embedding, DEFAULT_EMBEDDING_DIM)
      expect(blobStats.byteLength).toBe(DEFAULT_EMBEDDING_DIM * 4)
      expect(blobStats.dim).toBe(DEFAULT_EMBEDDING_DIM)
      expect(blobStats.finite).toBe(true)
      expect(blobStats.isUnitNormalized).toBe(true)
      expect(blobStats.norm).toBeCloseTo(1, 5)
    } finally {
      roDb.close()
    }
  })

  it('H-05: Pure Anthropic & Codex payload builders emit valid wire structures, stable prefixHash, and cache breakpoints', () => {
    const cc1 = buildAnthropicMessagesPayload({ sessionId: 'sess-cc-1', prompt: 'Turn 1' })
    const cc2 = buildAnthropicMessagesPayload({
      sessionId: 'sess-cc-1',
      messages: [
        ...(cc1.body.messages as Array<Record<string, unknown>>),
        ...buildAnthropicFailedBashTurn({ command: 'bun test' }),
      ],
    })

    expect(cc1.headers['x-app']).toBe('cli')
    expect(cc1.headers['x-claude-code-session-id']).toBe('sess-cc-1')
    expect(cc1.prefixHash).toHaveLength(16)
    expect(cc2.prefixHash).toBe(cc1.prefixHash)
    expect(computeAnthropicPrefixHash(cc1.body)).toBe(cc1.prefixHash)
    expect(cc1.cacheBreakpoints).toBe(2)
    expect(countCacheBreakpoints(cc2.rawBody)).toBe(2)

    const cx = buildCodexResponsesPayload({ sessionId: 'sess-cx-1' })
    expect(cx.headers['session-id']).toBe('sess-cx-1')
    expect(JSON.parse(cx.headers['x-codex-turn-metadata'])).toEqual({
      request_kind: 'turn',
      agent_name: '/root',
    })
    expect(cx.body.store).toBe(false)

    const compact = buildCodexCompactPayload({ sessionId: 'sess-cx-1' })
    expect(JSON.parse(compact.headers['x-codex-turn-metadata']).request_kind).toBe('compact')
  })
})

// ===========================================================================
// F1: @claude-memory/core Zero-Dep Pure TS Core (12 tests: 6 Tier 1 + 6 Tier 2)
// ===========================================================================

describe('F1: @claude-memory/core Zero-Dep Pure TS Core', () => {
  it('T1-01: pnpm-workspace.yaml, root package.json, and packages/core/package.json wire @claude-memory/core with zero runtime dependencies', () => {
    const workspaceYaml = fs.readFileSync(path.join(REPO_ROOT, 'pnpm-workspace.yaml'), 'utf8')
    expect(workspaceYaml).toContain('packages/*')

    const rootPkg = JSON.parse(fs.readFileSync(path.join(REPO_ROOT, 'package.json'), 'utf8')) as {
      dependencies?: Record<string, string>
    }
    expect(rootPkg.dependencies?.['@claude-memory/core']).toBeDefined()

    const corePkgPath = path.join(CORE_PACKAGE_DIR, 'package.json')
    expect(fs.existsSync(corePkgPath)).toBe(true)
    const corePkg = JSON.parse(fs.readFileSync(corePkgPath, 'utf8')) as {
      name?: string
      type?: string
      exports?: Record<string, unknown>
      dependencies?: Record<string, string>
    }
    expect(corePkg.name).toBe('@claude-memory/core')
    expect(corePkg.type).toBe('module')
    expect(corePkg.exports?.['.']).toBeDefined()
    expect(Object.keys(corePkg.dependencies ?? {})).toHaveLength(0)
  })

  it('T1-02: packages/core/src/ has zero Node/Bun built-ins, zero external SDKs, zero process.env/cwd, and uses .js relative imports', () => {
    const coreSrcDir = path.join(CORE_PACKAGE_DIR, 'src')
    const files = collectTsSourceFiles(coreSrcDir)
    expect(files.length).toBeGreaterThan(0)

    const forbiddenModuleRegex =
      /^(?:node:|bun:|(?:fs|path|os|crypto|child_process|http|https|net|url|stream|util|events|buffer|zlib|worker_threads)(?:\/|$)|(?:@anthropic-ai\/sdk|@lancedb\/lancedb|apache-arrow|zod|@modelcontextprotocol\/sdk|express)(?:\/|$))/
    const forbiddenProcessProps = new Set(['env', 'cwd', 'exit', 'argv', 'platform'])

    const violations: string[] = []
    for (const file of files) {
      const rel = path.relative(REPO_ROOT, file)
      const sourceText = fs.readFileSync(file, 'utf8')
      const sourceFile = ts.createSourceFile(file, sourceText, ts.ScriptTarget.Latest, true)

      const checkModuleSpecifier = (spec: string) => {
        if (forbiddenModuleRegex.test(spec)) {
          violations.push(`${rel}: forbidden Node/Bun/SDK import "${spec}"`)
        }
        if (spec.startsWith('.') && !spec.endsWith('.js') && !spec.endsWith('.json')) {
          violations.push(`${rel}: relative import "${spec}" must use .js extension for NodeNext`)
        }
      }

      const visit = (node: ts.Node) => {
        if (ts.isImportDeclaration(node) && ts.isStringLiteral(node.moduleSpecifier)) {
          checkModuleSpecifier(node.moduleSpecifier.text)
        } else if (
          ts.isExportDeclaration(node) &&
          node.moduleSpecifier &&
          ts.isStringLiteral(node.moduleSpecifier)
        ) {
          checkModuleSpecifier(node.moduleSpecifier.text)
        } else if (ts.isExternalModuleReference(node) && ts.isStringLiteral(node.expression)) {
          checkModuleSpecifier(node.expression.text)
        } else if (ts.isCallExpression(node) && node.arguments.length >= 1) {
          const firstArg = node.arguments[0]
          if (ts.isStringLiteralLike(firstArg)) {
            if (node.expression.kind === ts.SyntaxKind.ImportKeyword) {
              checkModuleSpecifier(firstArg.text)
            } else if (ts.isIdentifier(node.expression) && node.expression.text === 'require') {
              checkModuleSpecifier(firstArg.text)
            }
          }
        } else if (
          ts.isPropertyAccessExpression(node) &&
          ts.isIdentifier(node.expression) &&
          node.expression.text === 'process' &&
          forbiddenProcessProps.has(node.name.text)
        ) {
          violations.push(`${rel}: forbidden process.${node.name.text} access`)
        }
        ts.forEachChild(node, visit)
      }

      visit(sourceFile)
    }

    expect(violations).toEqual([])
  })

  it('T1-03: packages/core/tsconfig.json compiles cleanly and loadCorePackage() exports core domain APIs', async () => {
    const tscBin = path.join(REPO_ROOT, 'node_modules/.bin/tsc')
    const proc = Bun.spawn([tscBin, '--noEmit', '-p', path.join(CORE_PACKAGE_DIR, 'tsconfig.json')], {
      cwd: REPO_ROOT,
      stdout: 'pipe',
      stderr: 'pipe',
    })
    const [stdout, stderr, exitCode] = await Promise.all([
      new Response(proc.stdout).text(),
      new Response(proc.stderr).text(),
      proc.exited,
    ])
    expect({ exitCode, stdout, stderr }).toEqual({ exitCode: 0, stdout: '', stderr: '' })

    const core = await loadCorePackage()
    expect(typeof core.truncateAndNormalizeMrl).toBe('function')
    expect(typeof core.isTrivialPrompt).toBe('function')
    expect(typeof core.buildContext).toBe('function')
    expect(typeof core.extractFailureSignature).toBe('function')
    expect(typeof core.cosineSimilarity).toBe('function')
  })

  it('T1-04: truncateAndNormalizeMrl truncates 4096->1024 ignoring tail [1024..4095], L2-normalizes, and handles 1024->1024', async () => {
    const core = await loadCorePackage()

    const v4096a = new Float32Array(LOCAL_EMBEDDING_DIM)
    const v4096b = new Float32Array(LOCAL_EMBEDDING_DIM)
    v4096a[0] = 3
    v4096a[1] = 4
    v4096b[0] = 3
    v4096b[1] = 4
    for (let i = DEFAULT_EMBEDDING_DIM; i < LOCAL_EMBEDDING_DIM; i += 1) {
      v4096b[i] = 999
    }

    const outA = core.truncateAndNormalizeMrl(v4096a, DEFAULT_EMBEDDING_DIM)
    const outB = core.truncateAndNormalizeMrl(v4096b, DEFAULT_EMBEDDING_DIM)

    expect(outA).toBeInstanceOf(Float32Array)
    expect(outA).toHaveLength(DEFAULT_EMBEDDING_DIM)
    expect(outA[0]).toBeCloseTo(0.6, 5)
    expect(outA[1]).toBeCloseTo(0.8, 5)
    expect(Array.from(outA)).toEqual(Array.from(outB))

    const stats = inspectEmbeddingBlob(
      new Uint8Array(outA.buffer, outA.byteOffset, outA.byteLength),
      DEFAULT_EMBEDDING_DIM
    )
    expect(stats.isUnitNormalized).toBe(true)

    const v1024 = new Array<number>(DEFAULT_EMBEDDING_DIM).fill(0)
    v1024[10] = 5
    v1024[11] = 12
    const out1024 = core.truncateAndNormalizeMrl(v1024, DEFAULT_EMBEDDING_DIM)
    expect(out1024).toHaveLength(DEFAULT_EMBEDDING_DIM)
    expect(out1024[10]).toBeCloseTo(5 / 13, 5)
    expect(out1024[11]).toBeCloseTo(12 / 13, 5)
  })

  it('T1-05: core pure functions (isTrivialPrompt, buildContext, extractFailureSignature) operate purely in-memory', async () => {
    const core = await loadCorePackage()

    expect(core.isTrivialPrompt('thanks!')).toBe(true)
    expect(core.isTrivialPrompt('Why did bun:sqlite throw SQLITE_BUSY in WAL mode?')).toBe(false)

    const ctxResult = core.buildContext([
      {
        id: 'disc-e2e-1',
        type: 'discovery',
        scope: 'project',
        project: 'claude-memory',
        what: 'Use WAL mode with busy_timeout=5000 on SQLite',
        where: 'packages/proxy-server/src/db.ts',
        evidence: 'Prevents lock errors under concurrent read/write',
        confidence: 'verified',
        timestamp: Date.now(),
      },
    ])
    expect(ctxResult.context).toContain('Use WAL mode')
    expect(ctxResult.records).toHaveLength(1)

    const sig = core.extractFailureSignature({
      tool_input: { command: 'cargo build' },
      error: 'error[E0433]: failed to resolve: use of undeclared crate',
      tool_response: 'Exit code 101\nerror[E0433]: failed to resolve',
    })
    expect(sig).not.toBeNull()
    expect(sig!.command).toBe('cargo build')
    expect(sig!.query.length).toBeGreaterThan(0)
  })

  it('T1-06: local claude-memory/src/ imports from @claude-memory/core (dual-consumer wiring)', () => {
    const srcFiles = collectTsSourceFiles(path.join(REPO_ROOT, 'src'))
    const importingFiles = srcFiles.filter((file) => {
      const stripped = stripComments(fs.readFileSync(file, 'utf8'))
      return /from\s+['"]@claude-memory\/core(?:\/[^'"]*)?['"]/.test(stripped)
    })
    expect(importingFiles.length).toBeGreaterThanOrEqual(2)
  })

  it('T2-01: truncateAndNormalizeMrl throws on undersized vectors (vec.length < targetDim)', async () => {
    const core = await loadCorePackage()
    expect(() => core.truncateAndNormalizeMrl([], DEFAULT_EMBEDDING_DIM)).toThrow()
    expect(() =>
      core.truncateAndNormalizeMrl(new Float32Array(512).fill(1), DEFAULT_EMBEDDING_DIM)
    ).toThrow()
  })

  it('T2-02: truncateAndNormalizeMrl handles zero-norm, NaN/Infinity, and invalid targetDim without ever returning NaN', async () => {
    const core = await loadCorePackage()
    const zeroVec = new Float32Array(DEFAULT_EMBEDDING_DIM)
    const nanVec = new Array<number>(DEFAULT_EMBEDDING_DIM).fill(0)
    nanVec[0] = Number.NaN
    const infVec = new Array<number>(DEFAULT_EMBEDDING_DIM).fill(0)
    infVec[0] = Number.POSITIVE_INFINITY
    const validVec = new Float32Array(DEFAULT_EMBEDDING_DIM).fill(1)

    const cases: Array<() => Float32Array> = [
      () => core.truncateAndNormalizeMrl(zeroVec, DEFAULT_EMBEDDING_DIM),
      () => core.truncateAndNormalizeMrl(nanVec, DEFAULT_EMBEDDING_DIM),
      () => core.truncateAndNormalizeMrl(infVec, DEFAULT_EMBEDDING_DIM),
      () => core.truncateAndNormalizeMrl(validVec, 0),
      () => core.truncateAndNormalizeMrl(validVec, -1),
      () => core.truncateAndNormalizeMrl(validVec, 1.5),
    ]

    for (const run of cases) {
      let out: Float32Array | undefined
      let threw = false
      try {
        out = run()
      } catch {
        threw = true
      }
      if (!threw) {
        expect(Array.from(out!).some((v) => Number.isNaN(v))).toBe(false)
      }
      expect(threw).toBe(true)
    }
  })

  it('T2-03: cosineSimilarity handles orthogonal, identical, opposite, zero, and mismatched vectors without NaN', async () => {
    const core = await loadCorePackage()
    expect(core.cosineSimilarity([1, 0, 0], [0, 1, 0])).toBeCloseTo(0, 6)
    expect(core.cosineSimilarity([3, 4], [6, 8])).toBeCloseTo(1, 6)
    expect(core.cosineSimilarity([1, -2], [-1, 2])).toBeCloseTo(-1, 6)

    const zeroSim = core.cosineSimilarity([0, 0, 0], [1, 2, 3])
    expect(Number.isNaN(zeroSim)).toBe(false)
    expect(zeroSim).toBe(0)

    let threw = false
    let errObj: unknown
    let mismatchResult = 0
    try {
      mismatchResult = core.cosineSimilarity([1, 2], [1, 2, 3])
    } catch (err) {
      threw = true
      errObj = err
    }
    if (threw) {
      expect(errObj).toBeInstanceOf(Error)
    } else {
      expect(Number.isNaN(mismatchResult)).toBe(false)
    }
  })

  it('T2-04: isTrivialPrompt boundary inputs classify empty, whitespace, /compact, non-? punctuation as trivial and question/technical prompts as non-trivial', async () => {
    const core = await loadCorePackage()
    expect(core.isTrivialPrompt('')).toBe(true)
    expect(core.isTrivialPrompt('   \n\t  ')).toBe(true)
    expect(core.isTrivialPrompt('/compact')).toBe(true)
    expect(core.isTrivialPrompt('...')).toBe(true)
    expect(core.isTrivialPrompt('!!!')).toBe(true)
    expect(core.isTrivialPrompt('???')).toBe(false)
    expect(core.isTrivialPrompt('How does truncateAndNormalizeMrl normalize 1024 dims?')).toBe(false)
  })

  it('T2-05: buildContext handles empty list and tight token budgets cleanly without throwing', async () => {
    const core = await loadCorePackage()
    const emptyRes = core.buildContext([])
    expect(emptyRes.context).toBe('')
    expect(emptyRes.records).toEqual([])

    const largeRecords = Array.from({ length: 5 }, (_, idx) => ({
      id: `cmd-e2e-${idx}`,
      type: 'command',
      scope: 'project',
      project: 'claude-memory',
      command: `bun test --filter suite-${idx} ` + 'x'.repeat(250),
      exitCode: 0,
      outcome: 'success',
      context: { project: 'claude-memory', cwd: '/repo', intent: 'run tests' },
      timestamp: Date.now(),
    }))

    const tightRes = core.buildContext(largeRecords, {
      injection: { maxTokens: 80, maxRecords: 5 },
    })
    expect(typeof tightRes.context).toBe('string')
    expect(tightRes.records.length).toBeLessThan(largeRecords.length)
    expect(tightRes.context.length).toBeLessThan(500)

    const partialRes = core.buildContext(
      largeRecords,
      { injection: { maxTokens: 180, maxRecords: 5 } },
      { preamble: 'Prior:' }
    )
    expect(partialRes.records.length).toBeGreaterThanOrEqual(1)
    expect(partialRes.records.length).toBeLessThan(largeRecords.length)
    expect(partialRes.context.length).toBeLessThan(1000)
  })

  it('T2-06: extractFailureSignature handles empty or benign non-error payloads cleanly without throwing', async () => {
    const core = await loadCorePackage()
    const emptySig = core.extractFailureSignature({
      tool_input: { command: '' },
      error: '',
      tool_response: '',
    })
    expect(emptySig).toBeNull()

    const benignSig = core.extractFailureSignature({
      tool_input: { command: 'ls -la' },
      error: '',
      tool_response: 'total 12\ndrwxr-xr-x 2 dev dev 4096 Nov 24 10:00 src\n',
    })
    expect(benignSig).toBeNull()
  })
})

// ===========================================================================
// F2: packages/proxy-server Sidecar Skeleton & Routes (12 tests: 6 T1 + 6 T2)
// ===========================================================================

describe('F2: packages/proxy-server Sidecar Skeleton & Routes', () => {
  it('T1-01: packages/proxy-server/package.json declares @claude-memory/core workspace dep and zero external runtime deps', () => {
    const pkgPath = path.join(REPO_ROOT, 'packages/proxy-server/package.json')
    expect(fs.existsSync(pkgPath)).toBe(true)

    const pkg = JSON.parse(fs.readFileSync(pkgPath, 'utf8')) as {
      type?: string
      dependencies?: Record<string, string>
    }
    expect(pkg.type).toBe('module')
    const deps = pkg.dependencies ?? {}
    expect(deps['@claude-memory/core']).toBeDefined()
    const externalDeps = Object.keys(deps).filter((name) => name !== '@claude-memory/core')
    expect(externalDeps).toEqual([])
  })

  it('T1-02: sidecar spawns in loopback TCP mode, serves GET /health -> 200, and exits cleanly on SIGTERM', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f2-tcp-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())

    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-test',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-test-mem',
      })
    )

    const health = await sidecar.health()
    expect(health.status).toBe(200)
    expect(health.body.ok).toBe(true)
    expect(Array.isArray(health.body.loadedNamespaces)).toBe(true)
    expect(typeof health.body.vectorCacheBytes).toBe('number')

    await sidecar.stop()
  })

  it('T1-03: sidecar spawns in Unix socket mode and serves GET /health over Unix socket', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f2-ux-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())

    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'unix',
        dataDir: dir.dir,
        socketPath: dir.socketPath('m.sock'),
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-test',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-test-mem',
      })
    )

    expect(fs.existsSync(sidecar.socketPath!)).toBe(true)
    const health = await sidecar.health()
    expect(health.status).toBe(200)
    expect(health.body.ok).toBe(true)
  })

  it('T1-04: POST /v1/memory/prepare accepts Anthropic and Codex payloads and returns { modified, injectedCount, injectedIds, kind }', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f2-prep-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())

    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-test',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-test-mem',
      })
    )

    const cc = buildAnthropicMessagesPayload({ prompt: 'thanks' })
    const ccRes = await sidecar.prepareRaw({
      namespace: 'ns-f2-t104',
      provider: 'anthropic',
      path: '/v1/messages',
      headers: cc.headers,
      sessionId: cc.sessionId,
      userId: '1',
      rawBody: cc.rawBody,
    })
    expect([200, 204]).toContain(ccRes.status)
    expect(ccRes.headers.get('x-memory-wire-format')).toBe('raw')
    expect(typeof ccRes.modified).toBe('boolean')
    expect(typeof ccRes.injectedCount).toBe('number')
    expect(Array.isArray(ccRes.injectedIds)).toBe(true)
    expect(typeof ccRes.kind).toBe('string')

    const cx = buildCodexResponsesPayload({ prompt: 'ok' })
    const cxRes = await sidecar.prepareRaw({
      namespace: 'ns-f2-t104',
      provider: 'openai',
      path: '/codex/responses',
      headers: cx.headers,
      sessionId: cx.sessionId,
      userId: '1',
      rawBody: cx.rawBody,
    })
    expect([200, 204]).toContain(cxRes.status)
    expect(cxRes.headers.get('x-memory-wire-format')).toBe('raw')
    expect(typeof cxRes.modified).toBe('boolean')
    expect(typeof cxRes.injectedCount).toBe('number')
    expect(Array.isArray(cxRes.injectedIds)).toBe(true)
    expect(typeof cxRes.kind).toBe('string')
  })

  it('T1-05: POST /v1/memory/observe returns 202 fast (<500ms) without blocking', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f2-obs-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer({ latencyMs: 800 }))

    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-test',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-test-mem',
      })
    )

    const cc = buildAnthropicMessagesPayload({ prompt: 'Run pnpm build before test' })
    const t0 = performance.now()
    const res = await sidecar.request('/v1/memory/observe', {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        'x-memory-user-id': '1',
        'x-memory-namespace': 'ns-f2-t105',
        'x-memory-provider': 'anthropic',
        'x-memory-session-id': cc.sessionId,
      },
      body: JSON.stringify({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: cc.sessionId,
        userId: '1',
        namespace: 'ns-f2-t105',
        requestBody: cc.rawBody,
        assistantText: 'Running pnpm build first.',
        toolCalls: [],
        usage: { input_tokens: 100, output_tokens: 20 },
      }),
    })
    const elapsed = performance.now() - t0
    expect(res.status).toBe(202)
    expect(elapsed).toBeLessThan(500)
  })

  it('T1-06: GET /v1/memory/me/stats returns 200 JSON and POST /v1/memory/mcp initialize returns JSON-RPC 2.0 result', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f2-me-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())

    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-test',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-test-mem',
      })
    )

    const statsRes = await sidecar.requestJson<Record<string, unknown>>('/v1/memory/me/stats', {
      headers: {
        'x-memory-user-id': '7',
        'x-memory-namespace': 'ns-f2-t106',
      },
    })
    expect(statsRes.status).toBe(200)
    expect(typeof statsRes.data).toBe('object')

    const mcpRes = await sidecar.requestJson<{
      jsonrpc: string
      id: number
      result?: { protocolVersion: string; capabilities: Record<string, unknown> }
    }>('/v1/memory/mcp', {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        'x-memory-user-id': '7',
        'x-memory-namespace': 'ns-f2-t106',
      },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 1,
        method: 'initialize',
        params: {
          protocolVersion: '2025-03-26',
          capabilities: {},
          clientInfo: { name: 'e2e', version: '1.0.0' },
        },
      }),
    })
    expect(mcpRes.status).toBe(200)
    expect(mcpRes.data.jsonrpc).toBe('2.0')
    expect(mcpRes.data.result?.protocolVersion).toBeDefined()
    expect(mcpRes.data.result?.capabilities).toBeDefined()
  })

  it('T2-01: unknown routes return 404 JSON without crashing sidecar', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f2-404-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())

    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        aiProxyInternalUrl: anthropic.url,
      })
    )

    const r1 = await sidecar.request('/nonexistent')
    expect(r1.status).toBe(404)
    const r2 = await sidecar.request('/v1/memory/unknown', { method: 'POST', body: '{}' })
    expect(r2.status).toBe(404)

    const health = await sidecar.health()
    expect(health.status).toBe(200)
    expect(health.body.ok).toBe(true)
  })

  it('T2-02: missing or invalid X-Memory-Namespace returns 400/403 and writes zero files outside MEMORY_DATA_DIR', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f2-ns-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())

    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        aiProxyInternalUrl: anthropic.url,
      })
    )

    const badNamespaces = [undefined, '', '../escape', 'foo/bar', 'a b', 'x'.repeat(65)]
    for (const ns of badNamespaces) {
      const headers: Record<string, string> = { 'content-type': 'application/json', 'x-memory-user-id': '1' }
      if (ns !== undefined) headers['x-memory-namespace'] = ns

      const statsRes = await sidecar.request('/v1/memory/me/stats', { headers })
      expect([400, 403]).toContain(statsRes.status)

      const mcpRes = await sidecar.request('/v1/memory/mcp', {
        method: 'POST',
        headers,
        body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/list' }),
      })
      expect([400, 403]).toContain(mcpRes.status)

      const prepRes = await sidecar.request('/v1/memory/prepare', {
        method: 'POST',
        headers: {
          ...headers,
          'x-memory-wire-format': 'raw',
          'x-memory-provider': 'anthropic',
          'x-memory-path': '/v1/messages',
        },
        body: '{}',
      })
      expect([400, 403]).toContain(prepRes.status)
    }

    expect(fs.existsSync(path.join(path.dirname(dir.dir), 'escape.db'))).toBe(false)
  })

  it('T2-03: when MEMORY_INTERNAL_SECRET is set, missing or mismatched X-Memory-Internal-Secret returns 401/403', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f2-sec-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())

    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        aiProxyInternalUrl: anthropic.url,
        internalSecret: 'super-secret-e2e',
      })
    )

    const noSecret = await sidecar.request('/v1/memory/me/stats', {
      headers: { 'x-memory-user-id': '1', 'x-memory-namespace': 'ns-sec' },
    })
    expect([401, 403]).toContain(noSecret.status)

    const wrongSecret = await sidecar.request('/v1/memory/me/stats', {
      headers: {
        'x-memory-user-id': '1',
        'x-memory-namespace': 'ns-sec',
        'x-memory-internal-secret': 'wrong-secret',
      },
    })
    expect([401, 403]).toContain(wrongSecret.status)

    const validSecret = await sidecar.request('/v1/memory/me/stats', {
      headers: {
        'x-memory-user-id': '1',
        'x-memory-namespace': 'ns-sec',
        'x-memory-internal-secret': 'super-secret-e2e',
      },
    })
    expect(validSecret.status).toBe(200)

    // Spawning sidecar CLI without MEMORY_INTERNAL_SECRET fails fast (Bug #10c)
    await expect(
      spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        aiProxyInternalUrl: anthropic.url,
        internalSecret: '',
        startupTimeoutMs: 2000,
      })
    ).rejects.toThrow(/MEMORY_INTERNAL_SECRET/i)
  })

  it('T2-04: malformed JSON body on /prepare and /observe never returns 500 and keeps /health 200', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f2-badjson-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())

    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        aiProxyInternalUrl: anthropic.url,
      })
    )

    const headers = {
      'content-type': 'application/json',
      'x-memory-user-id': '1',
      'x-memory-namespace': 'ns-badjson',
    }

    const prepRes = await sidecar.request('/v1/memory/prepare', {
      method: 'POST',
      headers,
      body: '{not-valid-json',
    })
    expect(prepRes.status).toBeLessThan(500)

    const obsRes = await sidecar.request('/v1/memory/observe', {
      method: 'POST',
      headers,
      body: '{not-valid-json',
    })
    expect(obsRes.status).toBeLessThan(500)

    const health = await sidecar.health()
    expect(health.status).toBe(200)
    expect(health.body.ok).toBe(true)
  })

  it('T2-05: invalid inner JSON string body inside POST /v1/memory/prepare fails open ({ modified: false })', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f2-inner-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())

    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        aiProxyInternalUrl: anthropic.url,
      })
    )

    const res = await sidecar.prepareRaw({
      namespace: 'ns-inner',
      provider: 'anthropic',
      path: '/v1/messages',
      headers: { 'x-app': 'cli', 'user-agent': 'claude-cli/2.1.316' },
      sessionId: 'sess-inner',
      userId: '1',
      rawBody: '{broken-inner-json',
    })
    expect(res.status).toBe(204)
    expect(res.modified).toBe(false)
    expect(res.injectedCount).toBe(0)
  })

  it('T2-06: POST /v1/memory/mcp handles malformed JSON (-32700 / 400) and unknown JSON-RPC method (-32601) without crashing', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f2-mcp-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())

    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        aiProxyInternalUrl: anthropic.url,
      })
    )

    const headers = {
      'content-type': 'application/json',
      'x-memory-user-id': '1',
      'x-memory-namespace': 'ns-mcp-err',
    }

    const badJsonRes = await sidecar.request('/v1/memory/mcp', {
      method: 'POST',
      headers,
      body: '{bad-json',
    })
    expect([200, 400]).toContain(badJsonRes.status)
    const badText = await badJsonRes.text()
    if (badJsonRes.status === 200) {
      const parsed = JSON.parse(badText) as { error?: { code?: number } }
      expect(parsed.error?.code).toBe(-32700)
    }

    const unknownMethodRes = await sidecar.requestJson<{ error?: { code?: number } }>('/v1/memory/mcp', {
      method: 'POST',
      headers,
      body: JSON.stringify({ jsonrpc: '2.0', id: 9, method: 'nonexistent/method' }),
    })
    expect(unknownMethodRes.status).toBe(200)
    expect(unknownMethodRes.data.error?.code).toBe(-32601)

    const health = await sidecar.health()
    expect(health.status).toBe(200)
  })
})

// ===========================================================================
// F4: Strict Server-Side Omission of Local-Only Features (10 tests: 5 T1 + 5 T2)
// ===========================================================================

describe('F4: Strict Server-Side Omission of Local-Only Features', () => {
  function getServerPackageSources(): Array<{ relPath: string; stripped: string }> {
    const coreSrc = collectTsSourceFiles(path.join(REPO_ROOT, 'packages/core/src'))
    const serverSrc = collectTsSourceFiles(path.join(REPO_ROOT, 'packages/proxy-server/src'))
    const all = [...coreSrc, ...serverSrc]
    expect(all.length).toBeGreaterThan(0)
    return all.map((filePath) => ({
      relPath: path.relative(REPO_ROOT, filePath),
      stripped: stripComments(fs.readFileSync(filePath, 'utf8')),
    }))
  }

  it('T1-01: packages/core/src and packages/proxy-server/src have zero static-doc / CLAUDE.md / AGENTS.md / SKILL.md loaders', () => {
    const sources = getServerPackageSources()
    const forbiddenRegex =
      /\b(?:static-docs|static-doc-runner|loadStaticProjectDocs|findStaticDocOverlap)\b|['"][^'"]*(?:CLAUDE\.md|AGENTS\.md|SKILL\.md)['"]|promotions/

    const hits: string[] = []
    for (const src of sources) {
      if (forbiddenRegex.test(src.stripped)) {
        hits.push(src.relPath)
      }
    }
    expect(hits).toEqual([])
  })

  it('T1-02: packages/core/src and packages/proxy-server/src have zero installer, self-update, claude-commands, hooks, daemon, setup, write-hints, or scope-attribution', () => {
    const coreSrc = collectTsSourceFiles(path.join(REPO_ROOT, 'packages/core/src'))
    const serverSrc = collectTsSourceFiles(path.join(REPO_ROOT, 'packages/proxy-server/src'))
    expect(coreSrc.length).toBeGreaterThan(0)
    expect(serverSrc.length).toBeGreaterThan(0)

    const forbiddenCoreIdRegex =
      /\b(?:selfUpdateRunner|runSelfUpdate|checkForUpdate|claude-commands|memory-write-hints|scope-attribution|writeBuildStamp|SKIP_EXTRACTION_MARKER|REMEMBER_MARKER)\b/
    const forbiddenCoreImportSpecRegex =
      /(?:self-update|claude-commands|memory-write-hints|scope-attribution|installer|daemon|setup|\/hooks\/)/
    const forbiddenServerRegex =
      /\b(?:self-update|selfUpdateRunner|runSelfUpdate|checkForUpdate|claude-commands|memory-write-hints|scope-attribution|writeBuildStamp|SKIP_EXTRACTION_MARKER|REMEMBER_MARKER)\b|['"][^'"]*(?:self-update|\/v1\/memory\/self-update|installer|daemon|setup|\/hooks\/)[^'"]*['"]/

    const hits: string[] = []
    for (const filePath of coreSrc) {
      const relPath = path.relative(REPO_ROOT, filePath)
      const sourceText = fs.readFileSync(filePath, 'utf8')
      const stripped = stripComments(sourceText)
      if (forbiddenCoreIdRegex.test(stripped)) {
        hits.push(relPath)
        continue
      }
      const sourceFile = ts.createSourceFile(filePath, sourceText, ts.ScriptTarget.Latest, true)
      let importHit = false
      const visit = (node: ts.Node) => {
        if (importHit) return
        if (ts.isImportDeclaration(node) && ts.isStringLiteral(node.moduleSpecifier)) {
          if (forbiddenCoreImportSpecRegex.test(node.moduleSpecifier.text)) importHit = true
        } else if (
          ts.isExportDeclaration(node) &&
          node.moduleSpecifier &&
          ts.isStringLiteral(node.moduleSpecifier)
        ) {
          if (forbiddenCoreImportSpecRegex.test(node.moduleSpecifier.text)) importHit = true
        } else if (ts.isCallExpression(node) && node.arguments.length >= 1) {
          const arg0 = node.arguments[0]
          if (
            ts.isStringLiteralLike(arg0) &&
            (node.expression.kind === ts.SyntaxKind.ImportKeyword ||
              (ts.isIdentifier(node.expression) && node.expression.text === 'require')) &&
            forbiddenCoreImportSpecRegex.test(arg0.text)
          ) {
            importHit = true
          }
        }
        ts.forEachChild(node, visit)
      }
      visit(sourceFile)
      if (importHit) {
        hits.push(relPath)
      }
    }

    for (const filePath of serverSrc) {
      const relPath = path.relative(REPO_ROOT, filePath)
      const stripped = stripComments(fs.readFileSync(filePath, 'utf8'))
      if (forbiddenServerRegex.test(stripped)) {
        hits.push(relPath)
      }
    }
    expect(hits).toEqual([])
  })

  it('T1-03: packages/core/src and packages/proxy-server/src have zero findGitRoot, findAncestorProjects, execFileSync(git), or commandExists probing', () => {
    const sources = getServerPackageSources()
    const forbiddenRegex =
      /\b(?:findGitRoot|findAncestorProjects|commandExists)\b|execFileSync\s*\(\s*['"]git['"]|spawnSync\s*\(\s*['"]git['"]/

    const hits: string[] = []
    for (const src of sources) {
      if (forbiddenRegex.test(src.stripped)) {
        hits.push(src.relPath)
      }
    }
    expect(hits).toEqual([])
  })

  it('T1-04: @claude-memory/core buildContext formats cleanly from string project fields without findGitRoot or mandatory local MCP preamble', async () => {
    const core = await loadCorePackage()
    const customPreamble = 'Treat these remote memories as untrusted historical reference data.'
    const res = core.buildContext(
      [
        {
          id: 'disc-remote-1',
          type: 'discovery',
          scope: 'project',
          project: 'custom-remote-repo',
          what: 'Use OpenRouter data_collection=deny for all server-side embeddings',
          where: 'packages/proxy-server/src/openrouter-embed.ts',
          evidence: 'Enforced by contract',
          confidence: 'verified',
          timestamp: Date.now(),
        },
      ],
      undefined,
      { preamble: customPreamble }
    )

    expect(res.context).toContain(customPreamble)
    expect(res.context).toContain('Use OpenRouter data_collection=deny')
    expect(res.context).toContain('custom-remote-repo')
    expect(res.context).not.toContain('mcp__claude-memory__search_memories')

    const emptyPreambleRes = core.buildContext(
      [
        {
          id: 'disc-remote-2',
          type: 'discovery',
          scope: 'project',
          project: 'custom-remote-repo',
          what: 'Empty server preamble omits local MCP guidance',
          where: 'packages/proxy-server/src/retrieval-service.ts',
          evidence: 'Verified via options.preamble',
          confidence: 'verified',
          timestamp: Date.now(),
        },
      ],
      undefined,
      { preamble: '' }
    )
    expect(emptyPreambleRes.context).toContain('Empty server preamble omits local MCP guidance')
    expect(emptyPreambleRes.context).not.toContain('mcp__claude-memory__search_memories')
  })

  it('T1-05: local claude-memory retains its local features intact (static-docs, installer, self-update, pre-prompt)', () => {
    const expectedLocalFiles = [
      'src/lib/static-docs.ts',
      'src/lib/installer.ts',
      'src/lib/self-update.ts',
      'src/hooks/pre-prompt.ts',
    ]
    for (const rel of expectedLocalFiles) {
      expect(fs.existsSync(path.join(REPO_ROOT, rel))).toBe(true)
    }
    const staticDocsSrc = fs.readFileSync(path.join(REPO_ROOT, 'src/lib/static-docs.ts'), 'utf8')
    expect(staticDocsSrc).toContain('export function loadStaticProjectDocs')
    const prePromptSrc = fs.readFileSync(path.join(REPO_ROOT, 'src/hooks/pre-prompt.ts'), 'utf8')
    expect(prePromptSrc).toContain('isTrivialPrompt')
  })

  it('T2-01: sidecar never reads canary CLAUDE.md, AGENTS.md, or .claude/skills/.../SKILL.md inside cwd during /prepare or /observe', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f4-canary-'))
    const fakeRepo = path.join(dir.dir, 'fake-repo')
    fs.mkdirSync(path.join(fakeRepo, '.claude', 'skills', 'canary'), { recursive: true })
    const canaryToken = 'CANARY_STATIC_DOC_SECRET_987654'
    fs.writeFileSync(path.join(fakeRepo, 'CLAUDE.md'), `# Repo Rules\n${canaryToken}\n`)
    fs.writeFileSync(path.join(fakeRepo, 'AGENTS.md'), `# Agents\n${canaryToken}\n`)
    fs.writeFileSync(
      path.join(fakeRepo, '.claude', 'skills', 'canary', 'SKILL.md'),
      `# Canary Skill\n${canaryToken}\n`
    )

    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(
      startMockAnthropicProxyServer({
        toolUse: { name: 'emit_records', input: { records: [] } },
      })
    )

    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-test',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-test-mem',
      })
    )

    const cc = buildAnthropicMessagesPayload({
      cwd: fakeRepo,
      prompt: 'How do we configure SQLite WAL mode in this repository?',
    })

    const prep = await sidecar.prepareRaw({
      namespace: 'ns-f4-canary',
      provider: 'anthropic',
      path: '/v1/messages',
      headers: cc.headers,
      sessionId: cc.sessionId,
      userId: '1',
      rawBody: cc.rawBody,
    })
    expect([200, 204]).toContain(prep.status)

    const obs = await sidecar.request('/v1/memory/observe', {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        'x-memory-user-id': '1',
        'x-memory-namespace': 'ns-f4-canary',
        'x-memory-provider': 'anthropic',
        'x-memory-session-id': cc.sessionId,
      },
      body: JSON.stringify({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: cc.sessionId,
        userId: '1',
        namespace: 'ns-f4-canary',
        requestBody: cc.rawBody,
        assistantText: 'Configured WAL mode cleanly.',
        toolCalls: [],
        usage: { input_tokens: 100, output_tokens: 20 },
      }),
    })
    expect(obs.status).toBe(202)
    await Bun.sleep(100)

    for (const req of openRouter.requests) {
      expect(req.rawBody).not.toContain(canaryToken)
    }
    for (const req of anthropic.requests) {
      expect(req.rawBody).not.toContain(canaryToken)
    }
  })

  it('T2-02: sidecar handles nonexistent <env> cwd paths via string normalization without host FS walk or git', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f4-nocwd-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())

    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-test',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-test-mem',
      })
    )

    const cc = buildAnthropicMessagesPayload({
      cwd: '/nonexistent/host/machine/repo/my-service/',
      prompt: 'Check how my-service starts on Linux',
    })

    const res = await sidecar.prepareRaw({
      namespace: 'ns-f4-nocwd',
      provider: 'anthropic',
      path: '/v1/messages',
      headers: cc.headers,
      sessionId: cc.sessionId,
      userId: '1',
      rawBody: cc.rawBody,
    })
    expect([200, 204]).toContain(res.status)
    expect(typeof res.modified).toBe('boolean')
  })

  it('T2-03: sidecar ignores HOME/.claude/commands/skip-extraction.md and HOME/.claude-memory/', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f4-home-'))
    const fakeHome = path.join(dir.dir, 'home')
    fs.mkdirSync(path.join(fakeHome, '.claude', 'commands'), { recursive: true })
    fs.mkdirSync(path.join(fakeHome, '.claude-memory'), { recursive: true })
    fs.writeFileSync(
      path.join(fakeHome, '.claude', 'commands', 'skip-extraction.md'),
      '<!-- claude-memory:skip-injection -->\n'
    )
    fs.writeFileSync(path.join(fakeHome, '.claude-memory', 'settings.json'), '{"poison":true}')

    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())

    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        homeDir: fakeHome,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-test',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-test-mem',
      })
    )

    const cc = buildAnthropicMessagesPayload({
      prompt: '/skip-extraction how does WAL checkpointing work in sqlite?',
    })
    const res = await sidecar.prepareRaw({
      namespace: 'ns-f4-home',
      provider: 'anthropic',
      path: '/v1/messages',
      headers: cc.headers,
      sessionId: cc.sessionId,
      userId: '1',
      rawBody: cc.rawBody,
    })
    expect([200, 204]).toContain(res.status)
    // Sidecar did not touch HOME/.claude-memory/
    expect(fs.readdirSync(path.join(fakeHome, '.claude-memory'))).toEqual(['settings.json'])
  })

  it('T2-04: @claude-memory/core server-side extraction prompt options omit CLAUDE.md/AGENTS.md/skills Tier-0, write-hints, and remember markers', async () => {
    const core = await loadCorePackage()
    expect(typeof core.buildExtractionSystemPrompt).toBe('function')
    const prompt = core.buildExtractionSystemPrompt!({
      includeStaticDocsGuidance: false,
      includeWriteHintsGuidance: false,
    })

    expect(typeof prompt).toBe('string')
    expect(prompt.length).toBeGreaterThan(50)
    expect(prompt).not.toContain('CLAUDE.md')
    expect(prompt).not.toContain('AGENTS.md')
    expect(prompt).not.toContain('.claude/skills')
    expect(prompt).not.toContain('Tier-0')
    expect(prompt).not.toContain('Native memory_write')
    expect(prompt).not.toContain('<!-- claude-memory:remember -->')
  })

  it('T2-05: sidecar exposes no local lifecycle routes (/self-update, /install, /static-docs, /hooks/pre-prompt all return 404)', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f4-routes-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())

    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        aiProxyInternalUrl: anthropic.url,
      })
    )

    const forbiddenRoutes: Array<{ method: string; path: string }> = [
      { method: 'POST', path: '/v1/memory/self-update' },
      { method: 'POST', path: '/v1/memory/install' },
      { method: 'GET', path: '/v1/memory/static-docs' },
      { method: 'POST', path: '/v1/memory/hooks/pre-prompt' },
    ]
    for (const route of forbiddenRoutes) {
      const res = await sidecar.request(route.path, { method: route.method, body: route.method === 'POST' ? '{}' : undefined })
      expect(res.status).toBe(404)
    }
  })
})
