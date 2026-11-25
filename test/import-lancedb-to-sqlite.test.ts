import { spawnSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { connect } from '@lancedb/lancedb'
import { Bool, Field, FixedSizeList, Float32, Int64, Schema, Utf8 } from 'apache-arrow'
import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  DEFAULT_LOCAL_EMBEDDING_DIM,
  DEFAULT_SERVER_EMBEDDING_DIM,
  buildEmbeddingInput,
  truncateAndNormalizeMrl,
  type EmbeddingClient
} from '@claude-memory/core'
import {
  deduplicatePreparedRows,
  importLanceDbToSqlite,
  isTransientEmbeddingError,
  normalizeImportedScopeAndProject,
  parseImportArgs,
  prepareRawRow,
  runImport,
  usageText,
  validateOutputPath,
  validateSourceDirs,
  type PreparedImportRow
} from '../scripts/import-lancedb-to-sqlite.js'

function envWithoutOpenRouterKey(): NodeJS.ProcessEnv {
  const env = { ...process.env }
  delete env.OPENROUTER_API_KEY
  return env
}

function makeBasisVector1024(basisIndex: number): Float32Array {
  const vec = new Float32Array(DEFAULT_SERVER_EMBEDDING_DIM)
  vec[basisIndex % DEFAULT_SERVER_EMBEDDING_DIM] = 1
  return vec
}

const tempDirs: string[] = []

function makeTempDir(prefix = 'cm-import-unit-'): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix))
  tempDirs.push(dir)
  return dir
}

function makeBasisVector4096(prefixCoords: number[], tailFill = 0): number[] {
  const vec = new Array<number>(DEFAULT_LOCAL_EMBEDDING_DIM).fill(0)
  for (let i = 0; i < prefixCoords.length; i += 1) {
    vec[i] = prefixCoords[i]!
  }
  for (let i = DEFAULT_SERVER_EMBEDDING_DIM; i < DEFAULT_LOCAL_EMBEDDING_DIM; i += 1) {
    vec[i] = tailFill
  }
  return vec
}

function makeUnitVector4096(seed = 1): number[] {
  const vec = new Array<number>(DEFAULT_LOCAL_EMBEDDING_DIM).fill(0)
  let sumSq = 0
  for (let i = 0; i < DEFAULT_LOCAL_EMBEDDING_DIM; i += 1) {
    const val = Math.sin((seed + 1) * (i + 1) * 0.17)
    vec[i] = val
    sumSq += val * val
  }
  const norm = Math.sqrt(sumSq) || 1
  for (let i = 0; i < DEFAULT_LOCAL_EMBEDDING_DIM; i += 1) {
    vec[i] = vec[i]! / norm
  }
  return vec
}

function buildLanceSchema(dim = DEFAULT_LOCAL_EMBEDDING_DIM): Schema {
  return new Schema([
    new Field('id', new Utf8(), false),
    new Field('type', new Utf8(), false),
    new Field('content', new Utf8(), false),
    new Field('exact_text', new Utf8(), false),
    new Field('search_text', new Utf8(), false),
    new Field('project', new Utf8(), false),
    new Field('scope', new Utf8(), false),
    new Field('timestamp', new Int64(), false),
    new Field('success_count', new Int64(), false),
    new Field('failure_count', new Int64(), false),
    new Field('retrieval_count', new Int64(), false),
    new Field('usage_count', new Int64(), false),
    new Field('last_retrieved_at', new Int64(), false),
    new Field('last_used', new Int64(), false),
    new Field('deprecated', new Bool(), false),
    new Field('deprecated_at', new Int64(), true),
    new Field('deprecated_reason', new Utf8(), true),
    new Field('superseding_record_id', new Utf8(), true),
    new Field('generalized', new Bool(), false),
    new Field('last_generalization_check', new Int64(), false),
    new Field('last_global_check', new Int64(), false),
    new Field('last_consolidation_check', new Int64(), false),
    new Field('last_cross_type_consolidation_check', new Int64(), false),
    new Field('last_conflict_check', new Int64(), false),
    new Field('last_currentness_check', new Int64(), false),
    new Field('last_warning_synthesis_check', new Int64(), false),
    new Field('source_session_id', new Utf8(), true),
    new Field('source_excerpt', new Utf8(), true),
    new Field('embedding', new FixedSizeList(dim, new Field('item', new Float32(), true)), false)
  ])
}

function makeLanceRow(params: {
  id: string
  type: 'command' | 'error' | 'discovery' | 'procedure' | 'warning'
  contentObj: Record<string, unknown>
  exactText: string
  searchText: string
  project: string
  scope: 'global' | 'environment' | 'project'
  embedding?: number[]
  deprecated?: boolean
  deprecatedAt?: number | null
  deprecatedReason?: string | null
  supersedingRecordId?: string | null
  sourceSessionId?: string | null
  sourceExcerpt?: string | null
  timestamp?: number
}): Record<string, unknown> {
  const ts = params.timestamp ?? 1_760_000_000_000
  return {
    id: params.id,
    type: params.type,
    content: JSON.stringify({
      id: params.id,
      type: params.type,
      scope: params.scope,
      project: params.project,
      timestamp: ts,
      ...params.contentObj
    }),
    exact_text: params.exactText,
    search_text: params.searchText,
    project: params.project,
    scope: params.scope,
    timestamp: ts,
    success_count: 2,
    failure_count: 0,
    retrieval_count: 3,
    usage_count: 2,
    last_retrieved_at: ts,
    last_used: ts,
    deprecated: Boolean(params.deprecated),
    deprecated_at: params.deprecatedAt ?? null,
    deprecated_reason: params.deprecatedReason ?? null,
    superseding_record_id: params.supersedingRecordId ?? null,
    generalized: false,
    last_generalization_check: 0,
    last_global_check: 0,
    last_consolidation_check: 0,
    last_cross_type_consolidation_check: 0,
    last_conflict_check: 0,
    last_currentness_check: 0,
    last_warning_synthesis_check: 0,
    source_session_id: params.sourceSessionId ?? null,
    source_excerpt: params.sourceExcerpt ?? null,
    embedding: params.embedding ?? makeUnitVector4096(params.id.length * 31 + 7)
  }
}

async function createLanceFixture(
  dir: string,
  tableName: string,
  rows: Array<Record<string, unknown>>
): Promise<string> {
  fs.mkdirSync(dir, { recursive: true })
  const conn = await connect(dir)
  try {
    await conn.createEmptyTable(tableName, buildLanceSchema(), { mode: 'create', existOk: true })
    if (rows.length > 0) {
      const table = await conn.openTable(tableName)
      try {
        await table.add(rows)
      } finally {
        table.close()
      }
    }
  } finally {
    conn.close()
  }
  return dir
}

afterEach(() => {
  vi.restoreAllMocks()
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

describe('import-lancedb-to-sqlite CLI', () => {
  it('parses repeatable --source, --user-home, --table, --output, --dry-run, and --help flags', () => {
    const parsed = parseImportArgs([
      '--',
      '--source', '/a/lance',
      '--source=/b/lance',
      '--table', 'custom_tbl',
      '--output=/out/ns.db',
      '--user-home', '/home/alice',
      '--user-home=/Users/alice',
      '--dry-run'
    ])

    expect(parsed).toEqual({
      sources: ['/a/lance', '/b/lance'],
      table: 'custom_tbl',
      output: '/out/ns.db',
      userHomes: ['/home/alice', '/Users/alice'],
      dryRun: true,
      reEmbed: false,
      verifyParity: false,
      skipParityCheck: false,
      help: false
    })

    expect(
      parseImportArgs(['--source', '/a', '--output', '/out.db', '--re-embed'])
    ).toMatchObject({ reEmbed: true, verifyParity: false, skipParityCheck: false })
    expect(
      parseImportArgs(['--source', '/a', '--output', '/out.db', '--verify-parity'])
    ).toMatchObject({ reEmbed: false, verifyParity: true, skipParityCheck: false })
    expect(
      parseImportArgs(['--source', '/a', '--output', '/out.db', '--skip-parity-check'])
    ).toMatchObject({ reEmbed: false, verifyParity: false, skipParityCheck: true })

    expect(
      parseImportArgs(['--source', '/a', '--data-dir', '/srv/data', '--namespace', 'personal_01'])
    ).toMatchObject({
      dataDir: '/srv/data',
      namespace: 'personal_01',
      output: path.join('/srv/data', 'personal_01.db')
    })

    expect(parseImportArgs(['--help'])).toMatchObject({ help: true })
    expect(parseImportArgs(['-h'])).toMatchObject({ help: true })
  })

  it('rejects missing required options, unknown flags, conflicting parity/output flags, invalid namespaces, and invalid table names', () => {
    expect(() => parseImportArgs(['--output', '/tmp/a.db'])).toThrow('--source')
    expect(() => parseImportArgs(['--source', '/tmp/s'])).toThrow('--output')
    expect(() => parseImportArgs(['--source', '/tmp/s', '--data-dir', '/tmp/data'])).toThrow('--data-dir and --namespace')
    expect(() => parseImportArgs(['--source', '/tmp/s', '--namespace', 'personal'])).toThrow('--data-dir and --namespace')
    expect(() => parseImportArgs(['--source', '/tmp/s', '--output', '/tmp/a.db', '--data-dir', '/tmp/data', '--namespace', 'personal'])).toThrow('cannot be combined')
    expect(() => parseImportArgs(['--source', '/tmp/s', '--data-dir', '/tmp/data', '--namespace', '../evil'])).toThrow('Invalid --namespace')
    expect(() => parseImportArgs(['--source', '/tmp/s', '--data-dir', '/tmp/data', '--namespace', 'bad.name'])).toThrow('Invalid --namespace')
    expect(() => parseImportArgs(['--source', '/tmp/s', '--output', '/tmp/a.db', '--bogus'])).toThrow('Unknown argument')
    expect(() => parseImportArgs(['--source', '--output', '/tmp/a.db'])).toThrow('--source requires a value')
    expect(() => parseImportArgs(['--source', '/tmp/s', '--table', 'bad;table', '--output', '/tmp/a.db'])).toThrow('Invalid --table')
    expect(() => parseImportArgs(['--source', '/tmp/s', '--output', '/tmp/a.db', '--re-embed', '--verify-parity'])).toThrow('--re-embed cannot be combined with --verify-parity')
    expect(() => parseImportArgs(['--source', '/tmp/s', '--output', '/tmp/a.db', '--verify-parity', '--skip-parity-check'])).toThrow('--verify-parity cannot be combined with --skip-parity-check')
  })

  it('prints help text with required flags and never leaks ~/.claude-memory or os.homedir()', () => {
    const help = usageText()
    expect(help).toContain('--source')
    expect(help).toContain('--table')
    expect(help).toContain('--output')
    expect(help).toContain('--data-dir')
    expect(help).toContain('--namespace')
    expect(help).toContain('--user-home')
    expect(help).toContain('--re-embed')
    expect(help).toContain('--verify-parity')
    expect(help).toContain('--skip-parity-check')
    expect(help).toContain('--dry-run')
    expect(help).not.toContain('.claude-memory')
    expect(help).not.toContain(os.homedir())
  })

  it('validates output traversal, null bytes, symlinks, and missing source dirs before touching SQLite', () => {
    const tmp = makeTempDir()
    expect(() => validateOutputPath(`${tmp}/../escape.db`)).toThrow('..')
    expect(() => validateOutputPath(`${tmp}\0bad.db`)).toThrow('null byte')

    const realTarget = path.join(tmp, 'real.db')
    fs.writeFileSync(realTarget, '')
    const symOut = path.join(tmp, 'sym.db')
    fs.symlinkSync(realTarget, symOut)
    expect(() => validateOutputPath(symOut)).toThrow('symlinked')

    expect(() => validateSourceDirs([path.join(tmp, 'missing-dir')])).toThrow('does not exist')
    expect(() => validateSourceDirs([realTarget])).toThrow('not a directory')

    // Symlinked ancestor / parent directory checks
    const realSub = path.join(tmp, 'real_sub')
    const existingSub = path.join(realSub, 'existing_sub')
    fs.mkdirSync(existingSub, { recursive: true })
    const symParent = path.join(tmp, 'sym_parent')
    fs.symlinkSync(realSub, symParent)

    expect(() => validateOutputPath(path.join(symParent, 'out.db'))).toThrow('symlinked')
    expect(() => validateOutputPath(path.join(symParent, 'nested_new', 'out.db'))).toThrow('symlinked')
    expect(() => validateOutputPath(path.join(symParent, 'existing_sub', 'out.db'))).toThrow('symlinked')

    const validNestedOut = path.join(realSub, 'nested_new', 'out.db')
    expect(validateOutputPath(validNestedOut)).toBe(path.resolve(validNestedOut))
  })

  it('normalizes cross-machine repo paths, --user-home catch-alls, global, and environment scopes', () => {
    const baseDisc = {
      id: 'd1',
      type: 'discovery' as const,
      what: 'x',
      where: 'y',
      evidence: 'z',
      confidence: 'verified' as const,
      timestamp: 1000
    }

    expect(
      normalizeImportedScopeAndProject({ ...baseDisc, scope: 'project', project: '/home/luthriel/Programming/claude-memory' }, [])
    ).toEqual({ scope: 'project', project: 'repo:claude-memory' })

    expect(
      normalizeImportedScopeAndProject({ ...baseDisc, scope: 'project', project: '/Users/tom/Code/claude-memory' }, [])
    ).toEqual({ scope: 'project', project: 'repo:claude-memory' })

    expect(
      normalizeImportedScopeAndProject({ ...baseDisc, scope: 'project', project: 'C:\\Users\\alice\\Code\\claude-memory' }, [])
    ).toEqual({ scope: 'project', project: 'repo:claude-memory' })

    // Custom --user-home catch-all matching (not /home/*)
    expect(
      normalizeImportedScopeAndProject({ ...baseDisc, scope: 'project', project: '/srv/homes/alice' }, ['/srv/homes/alice'])
    ).toEqual({ scope: 'environment', project: '' })
    expect(
      normalizeImportedScopeAndProject({ ...baseDisc, scope: 'project', project: '/srv/homes/alice/Downloads' }, ['/srv/homes/alice'])
    ).toEqual({ scope: 'environment', project: '' })
    expect(
      normalizeImportedScopeAndProject({ ...baseDisc, scope: 'project', project: '/srv/homes/alice/Desktop' }, ['/srv/homes/alice'])
    ).toEqual({ scope: 'environment', project: '' })

    expect(
      normalizeImportedScopeAndProject({ ...baseDisc, scope: 'global', project: '/home/x/repo' }, [])
    ).toEqual({ scope: 'global', project: '' })
    expect(
      normalizeImportedScopeAndProject({ ...baseDisc, scope: 'environment', project: '/home/x/repo' }, [])
    ).toEqual({ scope: 'environment', project: '' })
  })

  it('slices 4096->1024 MRL embeddings, skips corrupt vectors, preserves search_text & metadata, and deduplicates across sources', () => {
    const nowMs = 1_760_000_000_000
    const rowA = makeLanceRow({
      id: 'mrl-a',
      type: 'discovery',
      contentObj: {
        what: 'Router behavior',
        where: 'src/router.ts',
        evidence: 'verified',
        confidence: 'verified',
        entities: ['router', 'fts5'],
        relations: [{
          targetId: 'other-1',
          kind: 'supersedes',
          weight: 0.8,
          createdAt: '2026-10-01T00:00:00Z',
          lastReinforcedAt: '2026-10-01T00:00:00Z',
          reinforcementCount: 1
        }],
        volatility: 'evolving',
        ttlDays: 30
      },
      exactText: 'Router behavior',
      searchText: 'Router behavior custom_routing_keyword',
      project: '/home/luthriel/Programming/claude-memory',
      scope: 'project',
      deprecated: true,
      deprecatedAt: 1_760_000_010_000,
      deprecatedReason: 'Replaced',
      supersedingRecordId: 'mrl-b',
      sourceSessionId: 'sess-1',
      sourceExcerpt: 'excerpt',
      embedding: makeBasisVector4096([3, 4], 999)
    })

    const prepA = prepareRawRow(rowA, [], nowMs)
    expect(prepA.ok).toBe(true)
    if (!prepA.ok) throw new Error('expected ok')

    expect(prepA.row.embeddingBlob.byteLength).toBe(4096)
    const f32 = new Float32Array(prepA.row.embeddingBlob.buffer, prepA.row.embeddingBlob.byteOffset, 1024)
    expect(f32[0]).toBeCloseTo(0.6, 5)
    expect(f32[1]).toBeCloseTo(0.8, 5)
    expect(prepA.row.searchText).toBe('Router behavior custom_routing_keyword')
    expect(prepA.row.project).toBe('repo:claude-memory')
    expect(prepA.row.record.deprecated).toBe(true)
    expect(prepA.row.record.volatility).toBe('evolving')
    expect(prepA.row.record.ttlDays).toBe(30)
    expect(prepA.row.record.entities).toEqual(['router', 'fts5'])
    expect(prepA.row.record.relations).toHaveLength(1)

    // Corrupt vectors skipped
    const zeroRow = makeLanceRow({
      id: 'zero',
      type: 'discovery',
      contentObj: { what: 'z', where: 'z', evidence: 'z', confidence: 'tentative' },
      exactText: 'z',
      searchText: 'z',
      project: '/home/a/repo',
      scope: 'project',
      embedding: new Array<number>(4096).fill(0)
    })
    expect(prepareRawRow(zeroRow, [], nowMs)).toMatchObject({ ok: false, reason: 'corrupt_embedding' })

    const nanVec = makeUnitVector4096(1)
    nanVec[5] = Number.NaN
    const nanRow = { ...zeroRow, id: 'nan', embedding: nanVec }
    expect(prepareRawRow(nanRow, [], nowMs)).toMatchObject({ ok: false, reason: 'corrupt_embedding' })

    const shortRow = { ...zeroRow, id: 'short', embedding: new Array<number>(512).fill(1) }
    expect(prepareRawRow(shortRow, [], nowMs)).toMatchObject({ ok: false, reason: 'corrupt_embedding' })

    // Cross-source deduplication by ID and normalized content key
    const dupIdOlder = prepareRawRow(makeLanceRow({
      id: 'shared-1',
      type: 'discovery',
      contentObj: { what: 'Same topic', where: 'a.ts', evidence: 'older', confidence: 'verified' },
      exactText: 'Same topic',
      searchText: 'Same topic',
      project: '/home/luthriel/Programming/claude-memory',
      scope: 'project',
      timestamp: 1000
    }), [], nowMs)
    const dupIdNewer = prepareRawRow(makeLanceRow({
      id: 'shared-1',
      type: 'discovery',
      contentObj: { what: 'Same topic', where: 'a.ts', evidence: 'newer', confidence: 'verified' },
      exactText: 'Same topic',
      searchText: 'Same topic',
      project: '/Users/tom/Code/claude-memory',
      scope: 'project',
      timestamp: 2000
    }), [], nowMs)
    const dupContent = prepareRawRow(makeLanceRow({
      id: 'other-id',
      type: 'discovery',
      contentObj: { what: 'Same topic', where: 'a.ts', evidence: 'dup content', confidence: 'verified' },
      exactText: 'Same topic',
      searchText: 'Same topic',
      project: '/srv/work/claude-memory',
      scope: 'project',
      timestamp: 1500
    }), [], nowMs)

    if (!dupIdOlder.ok || !dupIdNewer.ok || !dupContent.ok) throw new Error('prep failed')
    const deduped = deduplicatePreparedRows([dupIdOlder.row, dupIdNewer.row, dupContent.row])
    expect(deduped.survivors).toHaveLength(1)
    expect(deduped.dedupedById).toBe(1)
    expect(deduped.dedupedByContent).toBe(1)
    expect((deduped.survivors[0]!.record as { evidence?: string }).evidence).toBe('newer')
  })

  it('executes --dry-run and fail-fast table checks against real LanceDB fixtures without creating output DB files', async () => {
    const tmp = makeTempDir()
    const src1 = await createLanceFixture(path.join(tmp, 'src1'), 'memories', [
      makeLanceRow({
        id: 'd1',
        type: 'discovery',
        contentObj: { what: 'Dry run discovery', where: 'a.ts', evidence: 'ok', confidence: 'verified' },
        exactText: 'Dry run discovery',
        searchText: 'Dry run discovery',
        project: '/home/luthriel/Programming/claude-memory',
        scope: 'project'
      })
    ])
    const src2 = await createLanceFixture(path.join(tmp, 'src2'), 'memories', [
      makeLanceRow({
        id: 'd2-dup',
        type: 'discovery',
        contentObj: { what: 'Dry run discovery', where: 'a.ts', evidence: 'dup', confidence: 'verified' },
        exactText: 'Dry run discovery',
        searchText: 'Dry run discovery',
        project: '/Users/tom/Code/claude-memory',
        scope: 'project'
      })
    ])

    const outDb = path.join(tmp, 'nested', 'dry.db')
    const writeToSqlite = vi.fn(async () => ({ existingSkipped: 0, imported: 0 }))
    const stdoutLines: string[] = []
    const summary = await runImport(
      ['--source', src1, '--source', src2, '--output', outDb, '--dry-run'],
      {
        writeToSqlite,
        openRouterApiKey: '',
        logStdout: (m) => stdoutLines.push(m),
        logStderr: () => {}
      }
    )

    expect(summary).not.toBeNull()
    expect(summary!.dryRun).toBe(true)
    expect(summary!.scanned).toBe(2)
    expect(summary!.valid).toBe(1)
    expect(summary!.dedupedByContent).toBe(1)
    expect(writeToSqlite).not.toHaveBeenCalled()
    expect(fs.existsSync(outDb)).toBe(false)
    expect(fs.existsSync(path.dirname(outDb))).toBe(false)
    expect(JSON.parse(stdoutLines[0]!)).toMatchObject({ dryRun: true, valid: 1 })

    // Missing table must fail before writeToSqlite is called
    await expect(
      runImport(['--source', src1, '--table', 'nonexistent_table', '--output', outDb, '--skip-parity-check'], {
        writeToSqlite,
        openRouterApiKey: '',
        logStdout: () => {},
        logStderr: () => {}
      })
    ).rejects.toThrow('not found')
    expect(writeToSqlite).not.toHaveBeenCalled()

    // Non-dry-run with explicit --skip-parity-check passes prepared rows to writeToSqlite
    let capturedRows: PreparedImportRow[] = []
    const realMockWrite = vi.fn(async (_out: string, rows: PreparedImportRow[]) => {
      capturedRows = rows
      return { existingSkipped: 0, imported: rows.length }
    })
    const writeSummary = await runImport(
      ['--source', src1, '--source', src2, '--output', outDb, '--skip-parity-check'],
      {
        writeToSqlite: realMockWrite,
        openRouterApiKey: '',
        logStdout: () => {},
        logStderr: () => {}
      }
    )
    expect(realMockWrite).toHaveBeenCalledTimes(1)
    expect(capturedRows).toHaveLength(1)
    expect(writeSummary!.imported).toBe(1)
  })

  it('runs end-to-end under Bun against real LanceDB and SQLite with 0o600 permissions and idempotent re-import', async () => {
    const bunCheck = spawnSync('bun', ['--version'], { encoding: 'utf8' })
    if (bunCheck.status !== 0) {
      throw new Error('bun binary is required for import-lancedb-to-sqlite integration test')
    }

    const tmp = makeTempDir()
    const nanVec = makeUnitVector4096(5)
    nanVec[0] = Number.NaN

    const lanceDir = await createLanceFixture(path.join(tmp, 'lance'), 'memories', [
      makeLanceRow({
        id: 'bun-cmd',
        type: 'command',
        contentObj: {
          command: 'pnpm test',
          exitCode: 0,
          outcome: 'success',
          context: { project: '/home/luthriel/Programming/claude-memory', intent: 'test' }
        },
        exactText: 'pnpm test',
        searchText: 'pnpm test vitest',
        project: '/home/luthriel/Programming/claude-memory',
        scope: 'project'
      }),
      makeLanceRow({
        id: 'bun-err',
        type: 'error',
        contentObj: {
          errorText: 'ENOENT',
          errorType: 'fs',
          resolution: 'mkdir first',
          context: { project: '/Users/tom/Code/claude-memory', tool: 'Bash' }
        },
        exactText: 'ENOENT',
        searchText: 'ENOENT mkdir first',
        project: '/Users/tom/Code/claude-memory',
        scope: 'project'
      }),
      makeLanceRow({
        id: 'bun-disc',
        type: 'discovery',
        contentObj: { what: 'WAL mode enabled', where: 'db.ts', evidence: 'pragma', confidence: 'verified' },
        exactText: 'WAL mode enabled',
        searchText: 'WAL mode enabled',
        project: '/home/custom/Downloads',
        scope: 'project'
      }),
      makeLanceRow({
        id: 'bun-proc',
        type: 'procedure',
        contentObj: { name: 'Build core', steps: ['pnpm run build:core'], context: { project: '/home/luthriel/Programming/claude-memory' } },
        exactText: 'Build core',
        searchText: 'Build core pnpm run build:core',
        project: '/home/luthriel/Programming/claude-memory',
        scope: 'project'
      }),
      makeLanceRow({
        id: 'bun-warn',
        type: 'warning',
        contentObj: { avoid: 'eval', useInstead: 'JSON.parse', reason: 'safety', severity: 'critical' },
        exactText: 'eval',
        searchText: 'eval JSON.parse',
        project: '',
        scope: 'global'
      }),
      makeLanceRow({
        id: 'bun-nan',
        type: 'discovery',
        contentObj: { what: 'Bad', where: 'x', evidence: 'y', confidence: 'tentative' },
        exactText: 'Bad',
        searchText: 'Bad',
        project: '/home/luthriel/Programming/claude-memory',
        scope: 'project',
        embedding: nanVec
      })
    ])

    const outDb = path.join(tmp, 'imported.db')
    const cliArgs = [
      'run',
      'scripts/import-lancedb-to-sqlite.ts',
      '--source', lanceDir,
      '--table', 'memories',
      '--user-home', '/home/custom',
      '--output', outDb,
      '--skip-parity-check'
    ]

    // Without OPENROUTER_API_KEY and without --skip-parity-check, CLI fails closed (non-zero exit)!
    const failClosed = spawnSync('bun', cliArgs.slice(0, -1), {
      cwd: path.resolve(import.meta.dirname, '..'),
      env: envWithoutOpenRouterKey(),
      encoding: 'utf8'
    })
    expect(failClosed.status).not.toBe(0)
    expect(failClosed.stderr).toContain('--re-embed')
    expect(failClosed.stderr).toContain('--skip-parity-check')
    expect(fs.existsSync(outDb)).toBe(false)

    const first = spawnSync('bun', cliArgs, {
      cwd: path.resolve(import.meta.dirname, '..'),
      env: envWithoutOpenRouterKey(),
      encoding: 'utf8'
    })
    expect(first.status).toBe(0)
    const firstSummary = JSON.parse(first.stdout)
    expect(firstSummary.scanned).toBe(6)
    expect(firstSummary.skippedCorruptEmbedding).toBe(1)
    expect(firstSummary.imported).toBe(5)
    expect(firstSummary.parityCheck).toEqual({ status: 'skipped', sampled: 0 })
    expect(firstSummary.byScope).toEqual({ global: 1, environment: 1, project: 3 })

    const mode = fs.statSync(outDb).mode & 0o777
    expect(mode).toBe(0o600)

    const second = spawnSync('bun', cliArgs, {
      cwd: path.resolve(import.meta.dirname, '..'),
      env: envWithoutOpenRouterKey(),
      encoding: 'utf8'
    })
    expect(second.status).toBe(0)
    const secondSummary = JSON.parse(second.stdout)
    expect(secondSummary.imported).toBe(0)
    expect(secondSummary.existingSkipped).toBe(5)

    // --data-dir + --namespace creates <data-dir>/<namespace>.db with 0o600 permissions
    const dataDir = path.join(tmp, 'sidecar-data')
    const nsRes = spawnSync(
      'bun',
      [
        'run',
        'scripts/import-lancedb-to-sqlite.ts',
        '--source', lanceDir,
        '--table', 'memories',
        '--user-home', '/home/custom',
        '--data-dir', dataDir,
        '--namespace', 'personal_main',
        '--skip-parity-check'
      ],
      {
        cwd: path.resolve(import.meta.dirname, '..'),
        env: envWithoutOpenRouterKey(),
        encoding: 'utf8'
      }
    )
    expect(nsRes.status).toBe(0)
    const nsDbPath = path.join(dataDir, 'personal_main.db')
    expect(fs.existsSync(nsDbPath)).toBe(true)
    expect(fs.statSync(nsDbPath).mode & 0o777).toBe(0o600)
    expect(JSON.parse(nsRes.stdout).output).toBe(path.resolve(nsDbPath))
    expect(JSON.parse(nsRes.stdout).imported).toBe(5)
  })

  it('preserves deprecation during multi-host dedup when deprecatedAt is newer than active copy (by ID and by content)', () => {
    const nowMs = 1_760_000_000_000
    const makeRow = (overrides: {
      id: string
      lastUsed: number
      deprecated: boolean
      deprecatedAt?: number | null
      deprecatedReason?: string | null
      supersedingRecordId?: string | null
    }) => {
      const raw = makeLanceRow({
        id: overrides.id,
        type: 'discovery',
        contentObj: { what: 'Same discovery', where: 'src/app.ts', evidence: 'verified', confidence: 'verified' },
        exactText: 'Same discovery',
        searchText: 'Same discovery',
        project: '/home/luthriel/Programming/claude-memory',
        scope: 'project',
        timestamp: 1000,
        deprecated: overrides.deprecated,
        deprecatedAt: overrides.deprecatedAt ?? null,
        deprecatedReason: overrides.deprecatedReason ?? null,
        supersedingRecordId: overrides.supersedingRecordId ?? null
      })
      raw.last_used = overrides.lastUsed
      const prepared = prepareRawRow(raw, [], nowMs)
      if (!prepared.ok) throw new Error(`prep failed: ${prepared.reason}`)
      return prepared.row
    }

    // By ID: Host A deprecated at T=3000 (lastUsed=1000), Host B active at T=2000
    const deprecatedById = makeRow({
      id: 'same-id',
      lastUsed: 1000,
      deprecated: true,
      deprecatedAt: 3000,
      deprecatedReason: 'Superseded on host A',
      supersedingRecordId: 'replacement-1'
    })
    const activeById = makeRow({
      id: 'same-id',
      lastUsed: 2000,
      deprecated: false
    })

    for (const pair of [[deprecatedById, activeById], [activeById, deprecatedById]]) {
      const deduped = deduplicatePreparedRows(pair)
      expect(deduped.survivors).toHaveLength(1)
      expect(deduped.dedupedById).toBe(1)
      expect(deduped.survivors[0]!.record.deprecated).toBe(true)
      expect(deduped.survivors[0]!.record.deprecatedAt).toBe(3000)
      expect(deduped.survivors[0]!.record.deprecatedReason).toBe('Superseded on host A')
      expect(deduped.survivors[0]!.record.supersedingRecordId).toBe('replacement-1')
    }

    // By content: different IDs, deprecated copy has newer deprecatedAt
    const deprecatedByContent = makeRow({
      id: 'host-a-id',
      lastUsed: 1000,
      deprecated: true,
      deprecatedAt: 3000,
      deprecatedReason: 'Obsolete'
    })
    const activeByContent = makeRow({
      id: 'host-b-id',
      lastUsed: 2000,
      deprecated: false
    })
    for (const pair of [[deprecatedByContent, activeByContent], [activeByContent, deprecatedByContent]]) {
      const deduped = deduplicatePreparedRows(pair)
      expect(deduped.survivors).toHaveLength(1)
      expect(deduped.dedupedByContent).toBe(1)
      expect(deduped.survivors[0]!.record.deprecated).toBe(true)
      expect(deduped.survivors[0]!.record.deprecatedAt).toBe(3000)
    }

    // Equal recency tie-breaks in favor of deprecated
    const activeTied = makeRow({ id: 'tie-id', lastUsed: 3000, deprecated: false })
    const deprecatedTied = makeRow({ id: 'tie-id', lastUsed: 3000, deprecated: true, deprecatedAt: 3000 })
    const tied = deduplicatePreparedRows([activeTied, deprecatedTied])
    expect(tied.survivors[0]!.record.deprecated).toBe(true)
  })

  it('preserves context.project as empty string for global/environment command and error records while omitting empty procedure context.project', () => {
    const nowMs = 1_760_000_000_000
    const globalCmd = prepareRawRow(makeLanceRow({
      id: 'g-cmd',
      type: 'command',
      contentObj: {
        command: 'git status',
        exitCode: 0,
        outcome: 'success',
        context: { project: '/home/alice/repo', intent: 'inspect status' }
      },
      exactText: 'git status',
      searchText: 'git status',
      project: '/home/alice/repo',
      scope: 'global'
    }), [], nowMs)
    const envErr = prepareRawRow(makeLanceRow({
      id: 'e-err',
      type: 'error',
      contentObj: {
        errorText: 'EACCES',
        errorType: 'fs',
        resolution: 'fix permissions',
        context: { project: '/home/alice/Downloads', tool: 'Bash' }
      },
      exactText: 'EACCES',
      searchText: 'EACCES',
      project: '/home/alice/Downloads',
      scope: 'project'
    }), ['/home/alice'], nowMs)
    const globalProc = prepareRawRow(makeLanceRow({
      id: 'g-proc',
      type: 'procedure',
      contentObj: {
        name: 'Clean build',
        steps: ['rm -rf dist', 'pnpm build'],
        context: { project: '/home/alice/repo' }
      },
      exactText: 'Clean build',
      searchText: 'Clean build',
      project: '/home/alice/repo',
      scope: 'global'
    }), [], nowMs)

    expect(globalCmd.ok && envErr.ok && globalProc.ok).toBe(true)
    if (!globalCmd.ok || !envErr.ok || !globalProc.ok) throw new Error('prep failed')

    expect(globalCmd.row.record.type === 'command' && globalCmd.row.record.context.project).toBe('')
    expect(envErr.row.scope).toBe('environment')
    expect(envErr.row.record.type === 'error' && envErr.row.record.context.project).toBe('')
    expect(globalProc.row.record.type === 'procedure' ? globalProc.row.record.context?.project : 'wrong').toBeUndefined()
  })

  it('rejects importing into an existing SQLite DB whose schema_meta.embedding_dim mismatches targetDim', async () => {
    const bunCheck = spawnSync('bun', ['--version'], { encoding: 'utf8' })
    if (bunCheck.status !== 0) {
      throw new Error('bun binary is required for embedding_dim mismatch test')
    }

    const tmp = makeTempDir()
    const lanceDir = await createLanceFixture(path.join(tmp, 'lance'), 'memories', [
      makeLanceRow({
        id: 'dim-test-1',
        type: 'discovery',
        contentObj: { what: 'dim test', where: 'x.ts', evidence: 'ok', confidence: 'verified' },
        exactText: 'dim test',
        searchText: 'dim test',
        project: '/home/alice/repo',
        scope: 'project'
      })
    ])

    const outDb = path.join(tmp, 'mismatch.db')
    const seedScript = `
      import { Database } from 'bun:sqlite';
      const db = new Database(process.argv[1], { create: true });
      db.exec('CREATE TABLE IF NOT EXISTS schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)');
      db.query('INSERT OR REPLACE INTO schema_meta (key, value) VALUES (?, ?)').run('embedding_dim', '512');
      db.close();
    `
    const seeded = spawnSync('bun', ['-e', seedScript, outDb], { encoding: 'utf8' })
    expect(seeded.status).toBe(0)

    const res = spawnSync(
      'bun',
      ['run', 'scripts/import-lancedb-to-sqlite.ts', '--source', lanceDir, '--table', 'memories', '--output', outDb, '--skip-parity-check'],
      {
        cwd: path.resolve(import.meta.dirname, '..'),
        env: envWithoutOpenRouterKey(),
        encoding: 'utf8'
      }
    )
    expect(res.status).not.toBe(0)
    expect(res.stderr).toContain('Namespace database embedding_dim mismatch: expected 1024, found 512')
  })

  it('delegates SQLite writes to insertPreparedMemoryBatch and preserves FTS5 search integrity across DELETE + VACUUM', async () => {
    const bunCheck = spawnSync('bun', ['--version'], { encoding: 'utf8' })
    if (bunCheck.status !== 0) {
      throw new Error('bun binary is required for VACUUM + FTS5 test')
    }

    const tmp = makeTempDir()
    const lanceDir = await createLanceFixture(path.join(tmp, 'lance'), 'memories', [
      makeLanceRow({
        id: 'fts-alpha',
        type: 'discovery',
        contentObj: { what: 'Alpha quasar token', where: 'a.ts', evidence: 'ok', confidence: 'verified' },
        exactText: 'Alpha quasar token',
        searchText: 'Alpha quasar token',
        project: '/home/alice/repo',
        scope: 'project'
      }),
      makeLanceRow({
        id: 'fts-beta',
        type: 'discovery',
        contentObj: { what: 'Beta nebula marker', where: 'b.ts', evidence: 'ok', confidence: 'verified' },
        exactText: 'Beta nebula marker',
        searchText: 'Beta nebula marker',
        project: '/home/alice/repo',
        scope: 'project'
      }),
      makeLanceRow({
        id: 'fts-gamma',
        type: 'command',
        contentObj: {
          command: 'cargo test --workspace pulsar',
          exitCode: 0,
          outcome: 'success',
          context: { project: '/home/alice/repo', intent: 'run pulsar tests' }
        },
        exactText: 'cargo test --workspace pulsar',
        searchText: 'cargo test --workspace pulsar gamma',
        project: '/home/alice/repo',
        scope: 'project'
      })
    ])

    const outDb = path.join(tmp, 'vacuum-fts.db')
    const importRes = spawnSync(
      'bun',
      ['run', 'scripts/import-lancedb-to-sqlite.ts', '--source', lanceDir, '--output', outDb, '--skip-parity-check'],
      {
        cwd: path.resolve(import.meta.dirname, '..'),
        env: envWithoutOpenRouterKey(),
        encoding: 'utf8'
      }
    )
    expect(importRes.status).toBe(0)
    expect(JSON.parse(importRes.stdout).imported).toBe(3)

    const verifyScript = `
      import { Database } from 'bun:sqlite';
      const db = new Database(process.argv[1], { readwrite: true });
      const search = (q) => db.query(
        'SELECT m.id, m.seq, m.search_text FROM memories_fts JOIN memories m ON m.seq = memories_fts.rowid WHERE memories_fts MATCH ?'
      ).all(q);

      const beforeBeta = search('nebula');
      const beforeGamma = search('pulsar');
      db.query('DELETE FROM memories WHERE id = ?').run('fts-alpha');
      db.exec('VACUUM');
      const afterAlpha = search('quasar');
      const afterBeta = search('nebula');
      const afterGamma = search('pulsar');
      db.close();
      console.log(JSON.stringify({ beforeBeta, beforeGamma, afterAlpha, afterBeta, afterGamma }));
    `
    const verified = spawnSync('bun', ['-e', verifyScript, outDb], { encoding: 'utf8' })
    expect(verified.status).toBe(0)
    const result = JSON.parse(verified.stdout) as {
      beforeBeta: Array<{ id: string; seq: number; search_text: string }>
      beforeGamma: Array<{ id: string; seq: number; search_text: string }>
      afterAlpha: Array<{ id: string; seq: number; search_text: string }>
      afterBeta: Array<{ id: string; seq: number; search_text: string }>
      afterGamma: Array<{ id: string; seq: number; search_text: string }>
    }

    expect(result.beforeBeta.map(r => r.id)).toEqual(['fts-beta'])
    expect(result.beforeGamma.map(r => r.id)).toEqual(['fts-gamma'])
    expect(result.afterAlpha).toEqual([])
    expect(result.afterBeta).toEqual(result.beforeBeta)
    expect(result.afterGamma).toEqual(result.beforeGamma)
  })

  it('supports --re-embed with an injectable embedder, batches calls, replaces stored embeddings, and persists to SQLite', async () => {
    const tmp = makeTempDir()
    const lanceDir = await createLanceFixture(path.join(tmp, 'lance'), 'memories', [
      makeLanceRow({
        id: 're-1',
        type: 'discovery',
        contentObj: { what: 'First memory', where: 'a.ts', evidence: 'ok', confidence: 'verified' },
        exactText: 'First memory',
        searchText: 'First memory',
        project: '/home/alice/repo',
        scope: 'project',
        embedding: makeBasisVector4096([1, 0, 0])
      }),
      makeLanceRow({
        id: 're-2',
        type: 'discovery',
        contentObj: { what: 'Second memory', where: 'b.ts', evidence: 'ok', confidence: 'verified' },
        exactText: 'Second memory',
        searchText: 'Second memory',
        project: '/home/alice/repo',
        scope: 'project',
        embedding: makeBasisVector4096([0, 1, 0])
      }),
      makeLanceRow({
        id: 're-3-zero',
        type: 'discovery',
        contentObj: { what: 'Recovered zero-vector memory', where: 'c.ts', evidence: 'ok', confidence: 'verified' },
        exactText: 'Recovered zero-vector memory',
        searchText: 'Recovered zero-vector memory',
        project: '/home/alice/repo',
        scope: 'project',
        embedding: new Array<number>(DEFAULT_LOCAL_EMBEDDING_DIM).fill(0)
      })
    ])

    const outDb = path.join(tmp, 'reembed.db')

    // Missing API key / embedder must fail fast without writing SQLite
    const neverWrite = vi.fn(async () => ({ existingSkipped: 0, imported: 0 }))
    await expect(
      importLanceDbToSqlite(
        ['--source', lanceDir, '--output', outDb, '--re-embed'],
        {
          openRouterApiKey: '',
          writeToSqlite: neverWrite,
          logStdout: () => {},
          logStderr: () => {}
        }
      )
    ).rejects.toThrow('--re-embed requires OPENROUTER_API_KEY')
    expect(neverWrite).not.toHaveBeenCalled()

    // Injectable embedder batches surviving rows and replaces embeddings in 1024-dim space
    const batchesSeen: string[][] = []
    let counter = 10
    const mockEmbedder: EmbeddingClient = {
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      embed: vi.fn(async (texts: string[]) => {
        batchesSeen.push(texts)
        return texts.map(() => makeBasisVector1024(counter++))
      })
    }

    const capturedRows: PreparedImportRow[] = []
    const captureWrite = vi.fn(async (_out: string, rows: PreparedImportRow[]) => {
      capturedRows.push(...rows)
      return { existingSkipped: 0, imported: rows.length }
    })

    const summary = await importLanceDbToSqlite(
      ['--source', lanceDir, '--output', outDb, '--re-embed'],
      {
        embedder: mockEmbedder,
        openRouterApiKey: '',
        reEmbedBatchSize: 2,
        writeToSqlite: captureWrite,
        logStdout: () => {},
        logStderr: () => {}
      }
    )

    expect(summary).not.toBeNull()
    expect(summary!.reEmbed).toBe(true)
    expect(summary!.reEmbedded).toBe(3)
    expect(summary!.skippedCorruptEmbedding).toBe(0)
    expect(summary!.parityCheck).toEqual({ status: 're-embedded', sampled: 0 })
    expect(captureWrite).toHaveBeenCalledTimes(2)
    expect(batchesSeen).toEqual([
      [expect.stringContaining('First memory'), expect.stringContaining('Second memory')],
      [expect.stringContaining('Recovered zero-vector memory')]
    ])
    expect(capturedRows).toHaveLength(3)

    for (let i = 0; i < capturedRows.length; i += 1) {
      const row = capturedRows[i]!
      expect(row.embeddingDim).toBe(DEFAULT_SERVER_EMBEDDING_DIM)
      expect(row.embeddingBlob.byteLength).toBe(DEFAULT_SERVER_EMBEDDING_DIM * 4)
      const vec = new Float32Array(
        row.embeddingBlob.buffer,
        row.embeddingBlob.byteOffset,
        DEFAULT_SERVER_EMBEDDING_DIM
      )
      // Old LanceDB basis indices 0/1/zero were replaced by new OpenRouter basis indices 10, 11, 12
      expect(vec[0]).toBe(0)
      expect(vec[1]).toBe(0)
      expect(vec[10 + i]).toBeCloseTo(1, 5)
      expect(batchesSeen.flat()[i]).toBe(buildEmbeddingInput(row.record, row.exactText, row.contentJson))
    }

    // End-to-end real SQLite persistence of --re-embed via Bun
    const bunCheck = spawnSync('bun', ['--version'], { encoding: 'utf8' })
    if (bunCheck.status === 0) {
      const e2eScript = `
        import { Database } from 'bun:sqlite';
        import { DEFAULT_SERVER_EMBEDDING_DIM } from '@claude-memory/core';
        import { importLanceDbToSqlite } from './scripts/import-lancedb-to-sqlite.js';

        const [lanceDir, outDb] = process.argv.slice(1);
        const embedder = {
          dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
          async embed(texts) {
            return texts.map((_, idx) => {
              const v = new Float32Array(DEFAULT_SERVER_EMBEDDING_DIM);
              v[42 + idx] = 1;
              return v;
            });
          }
        };
        const summary = await importLanceDbToSqlite(
          ['--source', lanceDir, '--output', outDb, '--re-embed'],
          { embedder, openRouterApiKey: '', logStdout: () => {}, logStderr: () => {} }
        );
        const db = new Database(outDb, { readonly: true });
        const rows = db.query('SELECT id, embedding, embedding_dim FROM memories ORDER BY seq ASC').all();
        const peakIndices = rows.map(r => {
          const f32 = new Float32Array(r.embedding.buffer, r.embedding.byteOffset, r.embedding_dim);
          let best = 0;
          for (let i = 1; i < f32.length; i += 1) if (f32[i] > f32[best]) best = i;
          return { id: r.id, dim: r.embedding_dim, peak: best };
        });
        db.close();
        console.log(JSON.stringify({ reEmbedded: summary.reEmbedded, imported: summary.imported, peakIndices }));
      `
      const e2e = spawnSync('bun', ['-e', e2eScript, lanceDir, outDb], {
        cwd: path.resolve(import.meta.dirname, '..'),
        encoding: 'utf8'
      })
      expect(e2e.status).toBe(0)
      const parsed = JSON.parse(e2e.stdout) as {
        reEmbedded: number
        imported: number
        peakIndices: Array<{ id: string; dim: number; peak: number }>
      }
      expect(parsed.reEmbedded).toBe(3)
      expect(parsed.imported).toBe(3)
      expect(parsed.peakIndices).toEqual([
        { id: 're-1', dim: 1024, peak: 42 },
        { id: 're-2', dim: 1024, peak: 43 },
        { id: 're-3-zero', dim: 1024, peak: 44 }
      ])
    }
  })

  it('runs sampled cosine parity probe: passes when aligned, fails fast on mismatch recommending --re-embed, supports --skip-parity-check, and warns when unverified', async () => {
    const tmp = makeTempDir()
    const storedRows = Array.from({ length: 7 }, (_, i) =>
      makeLanceRow({
        id: `parity-${i}`,
        type: 'discovery',
        contentObj: {
          what: `Parity memory #${i}`,
          where: `src/file-${i}.ts`,
          evidence: 'verified',
          confidence: 'verified'
        },
        exactText: `Parity memory #${i}`,
        searchText: `Parity memory #${i}`,
        project: '/home/alice/repo',
        scope: 'project',
        embedding: makeUnitVector4096(i + 1)
      })
    )
    const lanceDir = await createLanceFixture(path.join(tmp, 'lance'), 'memories', storedRows)
    const outDb = path.join(tmp, 'parity.db')

    // Build expected aligned 1024-dim vectors keyed by exactText marker
    const expectedVecByMarker = new Map<string, Float32Array>()
    for (let i = 0; i < storedRows.length; i += 1) {
      expectedVecByMarker.set(
        `Parity memory #${i}`,
        truncateAndNormalizeMrl(storedRows[i]!.embedding as number[], DEFAULT_SERVER_EMBEDDING_DIM)
      )
    }

    // 1) Aligned vectors (>= 0.90): samples at most 5 records, passes, writes to SQLite
    const alignedEmbedSpy = vi.fn(async (texts: string[]) =>
      texts.map(text => {
        for (const [marker, vec] of expectedVecByMarker.entries()) {
          if (text.includes(marker)) return vec
        }
        throw new Error(`Unexpected parity probe text: ${text}`)
      })
    )
    const alignedEmbedder: EmbeddingClient = {
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      embed: alignedEmbedSpy
    }
    const writeSpy = vi.fn(async (_out: string, rows: PreparedImportRow[]) => ({
      existingSkipped: 0,
      imported: rows.length
    }))

    const passSummary = await importLanceDbToSqlite(
      ['--source', lanceDir, '--output', outDb],
      {
        embedder: alignedEmbedder,
        openRouterApiKey: '',
        writeToSqlite: writeSpy,
        logStdout: () => {},
        logStderr: () => {}
      }
    )

    expect(alignedEmbedSpy).toHaveBeenCalledTimes(1)
    expect(alignedEmbedSpy.mock.calls[0]![0]).toHaveLength(5)
    expect(passSummary!.parityCheck.status).toBe('passed')
    expect(passSummary!.parityCheck.sampled).toBe(5)
    expect(passSummary!.parityCheck.minCosine).toBeGreaterThanOrEqual(0.99)
    expect(passSummary!.parityCheck.meanCosine).toBeGreaterThanOrEqual(0.99)
    expect(writeSpy).toHaveBeenCalledTimes(1)

    // 2) Mismatched embedding space (< 0.90): fails fast recommending --re-embed, never writes SQLite
    const mismatchedEmbedder: EmbeddingClient = {
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      embed: vi.fn(async (texts: string[]) =>
        texts.map((_t, idx) => makeBasisVector1024(idx))
      )
    }
    const blockedWrite = vi.fn(async () => ({ existingSkipped: 0, imported: 0 }))

    await expect(
      importLanceDbToSqlite(
        ['--source', lanceDir, '--output', outDb],
        {
          embedder: mismatchedEmbedder,
          openRouterApiKey: '',
          writeToSqlite: blockedWrite,
          logStdout: () => {},
          logStderr: () => {}
        }
      )
    ).rejects.toThrow(/parity check failed.*--re-embed/i)
    expect(blockedWrite).not.toHaveBeenCalled()

    // 3) --skip-parity-check bypasses mismatch without calling embedder
    const skipEmbedSpy = vi.fn(async (texts: string[]) =>
      texts.map((_t, idx) => makeBasisVector1024(idx))
    )
    const skipWrite = vi.fn(async (_out: string, rows: PreparedImportRow[]) => ({
      existingSkipped: 0,
      imported: rows.length
    }))
    const skipStderr: string[] = []
    const skipSummary = await importLanceDbToSqlite(
      ['--source', lanceDir, '--output', outDb, '--skip-parity-check'],
      {
        embedder: { dimensions: DEFAULT_SERVER_EMBEDDING_DIM, embed: skipEmbedSpy },
        openRouterApiKey: '',
        writeToSqlite: skipWrite,
        logStdout: () => {},
        logStderr: (m) => skipStderr.push(m)
      }
    )
    expect(skipEmbedSpy).not.toHaveBeenCalled()
    expect(skipWrite).toHaveBeenCalledTimes(1)
    expect(skipSummary!.parityCheck).toEqual({ status: 'skipped', sampled: 0 })
    expect(skipStderr).toEqual([])

    // 4) No API key / no embedder on live import: FAILS CLOSED recommending --re-embed or --skip-parity-check!
    const failClosedWrite = vi.fn(async (_out: string, rows: PreparedImportRow[]) => ({
      existingSkipped: 0,
      imported: rows.length
    }))
    await expect(
      importLanceDbToSqlite(
        ['--source', lanceDir, '--output', outDb],
        {
          openRouterApiKey: '',
          writeToSqlite: failClosedWrite,
          logStdout: () => {},
          logStderr: () => {}
        }
      )
    ).rejects.toThrow(/--re-embed.*--skip-parity-check/i)
    expect(failClosedWrite).not.toHaveBeenCalled()

    // 5) Explicit --verify-parity without API key / embedder fails fast before writing
    const verifyFailWrite = vi.fn(async () => ({ existingSkipped: 0, imported: 0 }))
    await expect(
      importLanceDbToSqlite(
        ['--source', lanceDir, '--output', outDb, '--verify-parity'],
        {
          openRouterApiKey: '',
          writeToSqlite: verifyFailWrite,
          logStdout: () => {},
          logStderr: () => {}
        }
      )
    ).rejects.toThrow('--verify-parity requires OPENROUTER_API_KEY')
    expect(verifyFailWrite).not.toHaveBeenCalled()
  })

  it('retries transient 429/5xx errors with exponential backoff and resumes interrupted --re-embed runs without re-embedding committed batches (Bug #9)', async () => {
    expect(isTransientEmbeddingError(new Error('OpenRouter embedding API returned HTTP 429: rate limited'))).toBe(true)
    expect(isTransientEmbeddingError(new Error('OpenRouter embedding API returned HTTP 503: unavailable'))).toBe(true)
    expect(isTransientEmbeddingError(new Error('OpenRouter embedding API returned HTTP 401: invalid key'))).toBe(false)
    expect(isTransientEmbeddingError(new Error('OpenRouter API key is not configured for embeddings'))).toBe(false)

    const tmp = makeTempDir()
    const lanceDir = await createLanceFixture(path.join(tmp, 'lance'), 'memories', [
      makeLanceRow({
        id: 'resume-1',
        type: 'discovery',
        contentObj: { what: 'Batch one first', where: 'a.ts', evidence: 'ok', confidence: 'verified' },
        exactText: 'Batch one first',
        searchText: 'Batch one first',
        project: '/home/alice/repo',
        scope: 'project'
      }),
      makeLanceRow({
        id: 'resume-2',
        type: 'discovery',
        contentObj: { what: 'Batch one second', where: 'b.ts', evidence: 'ok', confidence: 'verified' },
        exactText: 'Batch one second',
        searchText: 'Batch one second',
        project: '/home/alice/repo',
        scope: 'project'
      }),
      makeLanceRow({
        id: 'resume-3',
        type: 'discovery',
        contentObj: { what: 'Batch two third', where: 'c.ts', evidence: 'ok', confidence: 'verified' },
        exactText: 'Batch two third',
        searchText: 'Batch two third',
        project: '/home/alice/repo',
        scope: 'project'
      }),
      makeLanceRow({
        id: 'resume-4',
        type: 'discovery',
        contentObj: { what: 'Batch two fourth', where: 'd.ts', evidence: 'ok', confidence: 'verified' },
        exactText: 'Batch two fourth',
        searchText: 'Batch two fourth',
        project: '/home/alice/repo',
        scope: 'project'
      })
    ])

    const outDb = path.join(tmp, 'resumable.db')

    // 1. Unit test: transient 429 + 503 retry with exponential backoff, then commit incrementally;
    // fatal 401 on batch 2 leaves batch 1 committed, and resume skips batch 1 before calling OpenRouter!
    const committedIds = new Set<string>()
    const committedContentKeys = new Set<string>()
    const backoffDelays: number[] = []
    const embeddedTextsRun1: string[][] = []
    let batch1Attempts = 0

    const flakyEmbedder: EmbeddingClient = {
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      async embed(texts) {
        embeddedTextsRun1.push(texts)
        if (texts[0]?.includes('Batch one')) {
          batch1Attempts += 1
          if (batch1Attempts === 1) {
            throw new Error('OpenRouter embedding API returned HTTP 429: Too Many Requests')
          }
          if (batch1Attempts === 2) {
            throw new Error('OpenRouter embedding API returned HTTP 503: Service Unavailable')
          }
          return texts.map((_, idx) => makeBasisVector1024(20 + idx))
        }
        // Non-transient error on batch 2 -> fails immediately without retry
        throw new Error('OpenRouter embedding API returned HTTP 401: Unauthorized')
      }
    }

    const storeWrite = vi.fn(async (_out: string, rows: PreparedImportRow[]) => {
      let imported = 0
      let existingSkipped = 0
      for (const row of rows) {
        if (committedIds.has(row.id) || committedContentKeys.has(row.dedupKey)) {
          existingSkipped += 1
          continue
        }
        committedIds.add(row.id)
        committedContentKeys.add(row.dedupKey)
        imported += 1
      }
      return { existingSkipped, imported }
    })

    const readKeys = vi.fn(async () => ({
      existingIds: new Set(committedIds),
      existingContentKeys: new Set(committedContentKeys)
    }))

    await expect(
      importLanceDbToSqlite(
        ['--source', lanceDir, '--output', outDb, '--re-embed'],
        {
          embedder: flakyEmbedder,
          openRouterApiKey: '',
          reEmbedBatchSize: 2,
          reEmbedMaxRetries: 3,
          reEmbedInitialBackoffMs: 100,
          sleep: async (ms) => {
            backoffDelays.push(ms)
          },
          readExistingKeys: readKeys,
          writeToSqlite: storeWrite,
          logStdout: () => {},
          logStderr: () => {}
        }
      )
    ).rejects.toThrow('HTTP 401')

    // Exponential backoff fired for 429 (100ms) and 503 (200ms), NOT for 401!
    expect(backoffDelays).toEqual([100, 200])
    // Batch 1 was already committed to SQLite before batch 2 failed!
    expect(Array.from(committedIds).sort()).toEqual(['resume-1', 'resume-2'])
    expect(storeWrite).toHaveBeenCalledTimes(1)

    // Run 2 (resume): batch 1 IDs are skipped BEFORE calling OpenRouter; only batch 2 is embedded & committed!
    const embeddedTextsRun2: string[][] = []
    const healthyEmbedder: EmbeddingClient = {
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      async embed(texts) {
        embeddedTextsRun2.push(texts)
        return texts.map((_, idx) => makeBasisVector1024(40 + idx))
      }
    }

    const resumeSummary = await importLanceDbToSqlite(
      ['--source', lanceDir, '--output', outDb, '--re-embed'],
      {
        embedder: healthyEmbedder,
        openRouterApiKey: '',
        reEmbedBatchSize: 2,
        readExistingKeys: readKeys,
        writeToSqlite: storeWrite,
        logStdout: () => {},
        logStderr: () => {}
      }
    )

    expect(embeddedTextsRun2).toHaveLength(1)
    expect(embeddedTextsRun2[0]).toHaveLength(2)
    expect(embeddedTextsRun2[0]![0]).toContain('Batch two third')
    expect(embeddedTextsRun2[0]![1]).toContain('Batch two fourth')
    expect(resumeSummary!.existingSkipped).toBe(2)
    expect(resumeSummary!.reEmbedded).toBe(2)
    expect(resumeSummary!.imported).toBe(2)
    expect(Array.from(committedIds).sort()).toEqual(['resume-1', 'resume-2', 'resume-3', 'resume-4'])

    // 2. Real SQLite end-to-end resume under Bun: interrupted after batch 1 -> rerun embeds ONLY batch 2
    const bunCheck = spawnSync('bun', ['--version'], { encoding: 'utf8' })
    if (bunCheck.status === 0) {
      const realDataDir = path.join(tmp, 'real-resume-data')
      const resumeScript = `
        import { Database } from 'bun:sqlite';
        import path from 'node:path';
        import { DEFAULT_SERVER_EMBEDDING_DIM } from '@claude-memory/core';
        import { importLanceDbToSqlite } from './scripts/import-lancedb-to-sqlite.js';

        const [lanceDir, dataDir] = process.argv.slice(1);
        const run1Texts = [];
        const embedder1 = {
          dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
          async embed(texts) {
            run1Texts.push(texts);
            if (run1Texts.length === 2) {
              throw new Error('OpenRouter embedding API returned HTTP 401: simulated interrupt');
            }
            return texts.map((_, idx) => {
              const v = new Float32Array(DEFAULT_SERVER_EMBEDDING_DIM);
              v[10 + idx] = 1;
              return v;
            });
          }
        };

        let failed = false;
        try {
          await importLanceDbToSqlite(
            ['--source', lanceDir, '--data-dir', dataDir, '--namespace', 'resume_ns', '--re-embed'],
            { embedder: embedder1, openRouterApiKey: '', reEmbedBatchSize: 2, logStdout: () => {}, logStderr: () => {} }
          );
        } catch {
          failed = true;
        }

        const dbPath = path.join(dataDir, 'resume_ns.db');
        const midDb = new Database(dbPath, { readonly: true });
        const midIds = midDb.query('SELECT id FROM memories ORDER BY id ASC').all().map(r => r.id);
        midDb.close();

        const run2Texts = [];
        const embedder2 = {
          dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
          async embed(texts) {
            run2Texts.push(texts);
            return texts.map((_, idx) => {
              const v = new Float32Array(DEFAULT_SERVER_EMBEDDING_DIM);
              v[30 + idx] = 1;
              return v;
            });
          }
        };

        const summary2 = await importLanceDbToSqlite(
          ['--source', lanceDir, '--data-dir', dataDir, '--namespace', 'resume_ns', '--re-embed'],
          { embedder: embedder2, openRouterApiKey: '', reEmbedBatchSize: 2, logStdout: () => {}, logStderr: () => {} }
        );

        const finalDb = new Database(dbPath, { readonly: true });
        const finalIds = finalDb.query('SELECT id FROM memories ORDER BY id ASC').all().map(r => r.id);
        finalDb.close();

        console.log(JSON.stringify({
          failed,
          midIds,
          run2CallCount: run2Texts.length,
          run2Count: run2Texts.flat().length,
          summary2: { existingSkipped: summary2.existingSkipped, reEmbedded: summary2.reEmbedded, imported: summary2.imported },
          finalIds
        }));
      `
      const e2e = spawnSync('bun', ['-e', resumeScript, lanceDir, realDataDir], {
        cwd: path.resolve(import.meta.dirname, '..'),
        encoding: 'utf8'
      })
      expect(e2e.status).toBe(0)
      const parsed = JSON.parse(e2e.stdout) as {
        failed: boolean
        midIds: string[]
        run2CallCount: number
        run2Count: number
        summary2: { existingSkipped: number; reEmbedded: number; imported: number }
        finalIds: string[]
      }
      expect(parsed.failed).toBe(true)
      expect(parsed.midIds).toEqual(['resume-1', 'resume-2'])
      expect(parsed.run2CallCount).toBe(1)
      expect(parsed.run2Count).toBe(2)
      expect(parsed.summary2).toEqual({ existingSkipped: 2, reEmbedded: 2, imported: 2 })
      expect(parsed.finalIds).toEqual(['resume-1', 'resume-2', 'resume-3', 'resume-4'])
    }
  })
})
