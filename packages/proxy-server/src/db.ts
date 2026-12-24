import fs from 'node:fs'
import path from 'node:path'
import { Database } from 'bun:sqlite'
import {
  DEFAULT_SERVER_EMBEDDING_DIM,
  isValidTableName,
  systemClock,
  type Clock,
  type Settings
} from '@claude-memory/core'
import { backfillV4FromV3, ensureExtractionRunsV4Columns } from './migrations/v4.js'
import { migrateV4ToV5Data } from './migrations/v5.js'
import { migrateV5ToV6Providers, V6_PROVIDER_CHECK } from './migrations/v6.js'

export const NAMESPACE_PATTERN = /^[a-zA-Z0-9_-]{1,64}$/
export const DEFAULT_MAX_OPEN_DBS = 32
export const DEFAULT_DB_IDLE_TTL_MS = 15 * 60 * 1000
export const SCHEMA_VERSION = '6'

export class InvalidNamespaceError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'InvalidNamespaceError'
  }
}

export class UnsafeDatabasePathError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'UnsafeDatabasePathError'
  }
}

export class EmbeddingDimensionMismatchError extends Error {
  readonly expectedDim: number
  readonly actualDim: number | string

  constructor(expectedDim: number, actualDim: number | string) {
    super(
      `Namespace database embedding_dim mismatch: expected ${expectedDim}, found ${String(actualDim)}`
    )
    this.name = 'EmbeddingDimensionMismatchError'
    this.expectedDim = expectedDim
    this.actualDim = actualDim
  }
}

export class SchemaVersionMismatchError extends Error {
  readonly expectedVersion: string
  readonly actualVersion: string

  constructor(expectedVersion: string, actualVersion: string) {
    super(
      `Namespace database schema_version mismatch: expected ${expectedVersion}, found ${actualVersion}`
    )
    this.name = 'SchemaVersionMismatchError'
    this.expectedVersion = expectedVersion
    this.actualVersion = actualVersion
  }
}

export class DatabasePoolClosedError extends Error {
  constructor(message = 'NamespaceDbPool is closed') {
    super(message)
    this.name = 'DatabasePoolClosedError'
  }
}

export function validateNamespace(namespace: string): string {
  if (typeof namespace !== 'string') {
    throw new InvalidNamespaceError('Namespace must be a string')
  }
  if (!NAMESPACE_PATTERN.test(namespace) || !isValidTableName(namespace)) {
    throw new InvalidNamespaceError(
      `Invalid namespace "${namespace.slice(0, 80)}": must match ${NAMESPACE_PATTERN.source}`
    )
  }
  return namespace
}

export function discoverNamespaces(
  dataDir: string,
  extraNamespaces?: Iterable<string>
): string[] {
  const found = new Set<string>()
  if (extraNamespaces) {
    for (const ns of extraNamespaces) {
      try {
        found.add(validateNamespace(ns))
      } catch {
        // skip invalid namespace names
      }
    }
  }

  try {
    const entries = fs.readdirSync(dataDir)
    for (const entry of entries) {
      if (!entry.endsWith('.db')) continue
      const fullPath = path.join(dataDir, entry)
      try {
        const stat = fs.lstatSync(fullPath)
        if (stat.isSymbolicLink() || !stat.isFile()) continue
      } catch {
        continue
      }
      const ns = entry.slice(0, -3)
      try {
        found.add(validateNamespace(ns))
      } catch {
        // skip invalid namespace filenames
      }
    }
  } catch {
    // ignore unreadable dataDir
  }

  return Array.from(found).sort()
}

export function ensureSecureDataDir(dataDir: string): string {
  if (typeof dataDir !== 'string' || dataDir.trim().length === 0) {
    throw new UnsafeDatabasePathError('dataDir must be a non-empty string')
  }
  if (dataDir.includes('\0')) {
    throw new UnsafeDatabasePathError('dataDir contains null byte')
  }

  const resolvedInput = path.resolve(dataDir)
  let existingStat: fs.Stats | null = null
  try {
    existingStat = fs.lstatSync(resolvedInput)
  } catch (error) {
    const err = error as NodeJS.ErrnoException
    if (err.code !== 'ENOENT') throw error
  }

  if (existingStat) {
    if (existingStat.isSymbolicLink()) {
      throw new UnsafeDatabasePathError(`Refusing symlinked dataDir: ${resolvedInput}`)
    }
    if (!existingStat.isDirectory()) {
      throw new UnsafeDatabasePathError(`dataDir is not a directory: ${resolvedInput}`)
    }
  } else {
    fs.mkdirSync(resolvedInput, { recursive: true, mode: 0o700 })
  }

  fs.chmodSync(resolvedInput, 0o700)
  const realDir = fs.realpathSync(resolvedInput)
  const realStat = fs.lstatSync(realDir)
  if (realStat.isSymbolicLink() || !realStat.isDirectory()) {
    throw new UnsafeDatabasePathError(`Resolved dataDir is invalid: ${realDir}`)
  }
  return realDir
}

function assertNotSymlinkIfExists(filePath: string): boolean {
  try {
    const stat = fs.lstatSync(filePath)
    if (stat.isSymbolicLink()) {
      throw new UnsafeDatabasePathError(`Refusing symlinked SQLite file: ${filePath}`)
    }
    if (!stat.isFile()) {
      throw new UnsafeDatabasePathError(`SQLite path is not a regular file: ${filePath}`)
    }
    return true
  } catch (error) {
    const err = error as NodeJS.ErrnoException
    if (err.code === 'ENOENT') return false
    throw error
  }
}

export function resolveNamespaceDbPath(dataDir: string, namespace: string): string {
  const validNs = validateNamespace(namespace)
  const realDataDir = ensureSecureDataDir(dataDir)
  const dbPath = path.resolve(realDataDir, `${validNs}.db`)
  const expectedPrefix = realDataDir.endsWith(path.sep) ? realDataDir : `${realDataDir}${path.sep}`
  if (path.dirname(dbPath) !== realDataDir || !dbPath.startsWith(expectedPrefix)) {
    throw new UnsafeDatabasePathError(`Resolved DB path escaped dataDir: ${dbPath}`)
  }
  assertNotSymlinkIfExists(dbPath)
  assertNotSymlinkIfExists(`${dbPath}-wal`)
  assertNotSymlinkIfExists(`${dbPath}-shm`)
  return dbPath
}

export function enforceDbFilePermissions(dbPath: string): void {
  for (const target of [dbPath, `${dbPath}-wal`, `${dbPath}-shm`]) {
    if (assertNotSymlinkIfExists(target)) {
      fs.chmodSync(target, 0o600)
    }
  }
}

const SCHEMA_DDL = `
CREATE TABLE IF NOT EXISTS memories (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  id TEXT NOT NULL UNIQUE,
  type TEXT NOT NULL CHECK(type IN ('command', 'error', 'discovery', 'procedure', 'warning')),
  content_json TEXT NOT NULL,
  exact_text TEXT NOT NULL,
  search_text TEXT NOT NULL,
  project TEXT NOT NULL DEFAULT '',
  scope TEXT NOT NULL DEFAULT 'project' CHECK(scope IN ('global', 'environment', 'project')),
  volatility TEXT,
  ttl_days INTEGER,
  timestamp INTEGER NOT NULL DEFAULT 0,
  success_count INTEGER NOT NULL DEFAULT 0,
  failure_count INTEGER NOT NULL DEFAULT 0,
  retrieval_count INTEGER NOT NULL DEFAULT 0,
  usage_count INTEGER NOT NULL DEFAULT 0,
  last_retrieved_at INTEGER NOT NULL DEFAULT 0,
  last_used INTEGER NOT NULL DEFAULT 0,
  deprecated INTEGER NOT NULL DEFAULT 0,
  deprecated_at INTEGER,
  deprecated_reason TEXT,
  superseding_record_id TEXT,
  generalized INTEGER NOT NULL DEFAULT 0,
  last_generalization_check INTEGER NOT NULL DEFAULT 0,
  last_global_check INTEGER NOT NULL DEFAULT 0,
  last_consolidation_check INTEGER NOT NULL DEFAULT 0,
  last_cross_type_consolidation_check INTEGER NOT NULL DEFAULT 0,
  last_conflict_check INTEGER NOT NULL DEFAULT 0,
  last_currentness_check INTEGER NOT NULL DEFAULT 0,
  last_warning_synthesis_check INTEGER NOT NULL DEFAULT 0,
  source_session_id TEXT,
  source_excerpt TEXT,
  embedding BLOB,
  embedding_dim INTEGER NOT NULL DEFAULT 1024
);

CREATE INDEX IF NOT EXISTS idx_memories_active_project_type
  ON memories(deprecated, project, scope, type);

CREATE INDEX IF NOT EXISTS idx_memories_active_timestamp
  ON memories(deprecated, timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_memories_active_checks
  ON memories(
    deprecated,
    last_consolidation_check,
    last_cross_type_consolidation_check,
    last_conflict_check,
    last_currentness_check,
    last_warning_synthesis_check
  );

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
  id UNINDEXED,
  search_text,
  content='memories',
  content_rowid='seq',
  tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
  INSERT INTO memories_fts(rowid, id, search_text)
  VALUES (new.seq, new.id, new.search_text);
END;

CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
  INSERT INTO memories_fts(memories_fts, rowid, id, search_text)
  VALUES ('delete', old.seq, old.id, old.search_text);
END;

CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE OF id, search_text ON memories BEGIN
  INSERT INTO memories_fts(memories_fts, rowid, id, search_text)
  VALUES ('delete', old.seq, old.id, old.search_text);
  INSERT INTO memories_fts(rowid, id, search_text)
  VALUES (new.seq, new.id, new.search_text);
END;

CREATE TABLE IF NOT EXISTS session_injections (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL,
  provider TEXT NOT NULL,
  anchor_key TEXT NOT NULL,
  anchor_kind TEXT NOT NULL DEFAULT 'prompt' CHECK(anchor_kind IN ('prompt', 'failure')),
  occurrence_idx INTEGER NOT NULL DEFAULT 0,
  injected_text TEXT NOT NULL,
  memory_ids_json TEXT NOT NULL DEFAULT '[]',
  compaction_epoch INTEGER NOT NULL DEFAULT 0,
  previous_response_id TEXT,
  created_at INTEGER NOT NULL,
  UNIQUE(session_id, provider, compaction_epoch, anchor_key, occurrence_idx)
);

CREATE INDEX IF NOT EXISTS idx_session_injections_lookup
  ON session_injections(session_id, provider, compaction_epoch, created_at);

CREATE TABLE IF NOT EXISTS active_sessions (
  session_id TEXT NOT NULL,
  provider TEXT NOT NULL DEFAULT 'anthropic',
  user_id TEXT,
  project TEXT,
  cwd TEXT,
  created_at INTEGER NOT NULL DEFAULT 0,
  last_seen_at INTEGER NOT NULL DEFAULT 0,
  last_progress_bytes INTEGER NOT NULL DEFAULT 0,
  last_extracted_event_idx INTEGER NOT NULL DEFAULT 0,
  extracted_high_water INTEGER NOT NULL DEFAULT 0,
  last_ingested_msg_count INTEGER NOT NULL DEFAULT 0,
  last_ingested_tail_hash TEXT NOT NULL DEFAULT '',
  last_event_was_response INTEGER NOT NULL DEFAULT 0,
  events_json TEXT NOT NULL DEFAULT '[]',
  compaction_epoch INTEGER NOT NULL DEFAULT 0,
  retrieval_state_version INTEGER NOT NULL DEFAULT 0,
  recently_injected_ids_json TEXT NOT NULL DEFAULT '[]',
  previous_prompt_embedding BLOB,
  last_prompt_at TEXT,
  injected_memories_json TEXT NOT NULL DEFAULT '[]',
  rated_memory_ids_json TEXT NOT NULL DEFAULT '[]',
  counted_memory_count INTEGER NOT NULL DEFAULT 0,
  rated_memory_count INTEGER NOT NULL DEFAULT 0,
  helpful_rated_through INTEGER NOT NULL DEFAULT 0,
  next_retry_at INTEGER,
  retry_count INTEGER NOT NULL DEFAULT 0,
  first_failure_at INTEGER,
  pruned_at INTEGER,
  PRIMARY KEY (session_id, provider)
);

CREATE INDEX IF NOT EXISTS idx_active_sessions_last_seen
  ON active_sessions(last_seen_at);

CREATE TABLE IF NOT EXISTS session_epochs (
  session_id TEXT NOT NULL,
  provider TEXT NOT NULL,
  compaction_epoch INTEGER NOT NULL DEFAULT 0,
  updated_at INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (session_id, provider)
);

CREATE TABLE IF NOT EXISTS session_extraction_watermarks (
  session_id TEXT NOT NULL,
  provider TEXT NOT NULL DEFAULT 'anthropic',
  extracted_high_water INTEGER NOT NULL DEFAULT 0,
  last_extracted_at INTEGER NOT NULL DEFAULT 0,
  pruned_at INTEGER NOT NULL DEFAULT 0,
  updated_at INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (session_id, provider)
);

CREATE INDEX IF NOT EXISTS idx_session_extraction_watermarks_updated
  ON session_extraction_watermarks(updated_at);

CREATE TABLE IF NOT EXISTS extraction_runs (
  run_id TEXT PRIMARY KEY,
  session_id TEXT NOT NULL,
  timestamp INTEGER NOT NULL,
  record_count INTEGER NOT NULL DEFAULT 0,
  duration_ms INTEGER NOT NULL DEFAULT 0,
  payload_json TEXT NOT NULL,
  provider TEXT,
  project TEXT,
  status TEXT,
  created_count INTEGER NOT NULL DEFAULT 0,
  updated_count INTEGER NOT NULL DEFAULT 0,
  skipped_count INTEGER NOT NULL DEFAULT 0,
  total_tokens INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_extraction_runs_ts
  ON extraction_runs(timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_extraction_runs_session
  ON extraction_runs(session_id, timestamp DESC);

CREATE TABLE IF NOT EXISTS maintenance_runs (
  run_id TEXT PRIMARY KEY,
  timestamp INTEGER NOT NULL,
  dry_run INTEGER NOT NULL DEFAULT 0,
  trigger TEXT NOT NULL DEFAULT 'auto',
  duration_ms INTEGER NOT NULL DEFAULT 0,
  has_errors INTEGER NOT NULL DEFAULT 0,
  payload_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_maintenance_runs_ts
  ON maintenance_runs(timestamp DESC);

CREATE TABLE IF NOT EXISTS verdict_cache (
  cache_key TEXT PRIMARY KEY,
  kind TEXT NOT NULL CHECK(kind IN ('consolidation', 'currentness')),
  mode TEXT,
  policy_version TEXT NOT NULL,
  durable_content_hash TEXT NOT NULL,
  checked_at INTEGER NOT NULL,
  payload_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_verdict_cache_kind_checked
  ON verdict_cache(kind, checked_at);

CREATE TABLE IF NOT EXISTS retrieval_telemetry (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  timestamp INTEGER NOT NULL,
  session_id TEXT,
  project TEXT,
  pipeline TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'ok',
  injected_count INTEGER NOT NULL DEFAULT 0,
  total_ms INTEGER NOT NULL DEFAULT 0,
  payload_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_retrieval_telemetry_ts
  ON retrieval_telemetry(timestamp DESC);

CREATE TABLE IF NOT EXISTS retrieval_events (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  id TEXT NOT NULL,
  type TEXT,
  timestamp INTEGER NOT NULL,
  group_id TEXT,
  co_injected_ids_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_retrieval_events_ts
  ON retrieval_events(timestamp DESC);

CREATE TABLE IF NOT EXISTS token_usage_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  timestamp INTEGER NOT NULL,
  source TEXT NOT NULL,
  model TEXT NOT NULL,
  session_id TEXT,
  run_id TEXT,
  input_tokens INTEGER NOT NULL,
  output_tokens INTEGER NOT NULL,
  cache_creation_input_tokens INTEGER NOT NULL,
  cache_read_input_tokens INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_token_usage_events_ts
  ON token_usage_events(timestamp DESC, source);

CREATE TABLE IF NOT EXISTS user_settings (
  id INTEGER PRIMARY KEY CHECK(id = 1),
  settings_version INTEGER NOT NULL DEFAULT 2,
  settings_json TEXT NOT NULL DEFAULT '{}',
  updated_at INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS schema_meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
`

const SCHEMA_V4_ADDITIVE_DDL = `
CREATE TABLE IF NOT EXISTS session_history (
  session_id TEXT NOT NULL,
  provider TEXT NOT NULL ${V6_PROVIDER_CHECK},
  project TEXT,
  cwd TEXT,
  first_prompt TEXT,
  created_at INTEGER NOT NULL,
  last_activity_at INTEGER NOT NULL,
  turn_count INTEGER NOT NULL DEFAULT 0,
  prompt_eval_count INTEGER NOT NULL DEFAULT 0,
  injection_event_count INTEGER NOT NULL DEFAULT 0,
  prompt_injection_count INTEGER NOT NULL DEFAULT 0,
  failure_injection_count INTEGER NOT NULL DEFAULT 0,
  unique_injected_count INTEGER NOT NULL DEFAULT 0,
  helpful_count INTEGER NOT NULL DEFAULT 0,
  unhelpful_count INTEGER NOT NULL DEFAULT 0,
  rated_count INTEGER NOT NULL DEFAULT 0,
  extracted_count INTEGER NOT NULL DEFAULT 0,
  extraction_run_count INTEGER NOT NULL DEFAULT 0,
  compaction_count INTEGER NOT NULL DEFAULT 0,
  last_status TEXT,
  last_extracted_at INTEGER,
  PRIMARY KEY (session_id, provider)
);

CREATE INDEX IF NOT EXISTS idx_session_history_activity
  ON session_history(last_activity_at DESC);

CREATE INDEX IF NOT EXISTS idx_session_history_project
  ON session_history(project, last_activity_at DESC);

CREATE INDEX IF NOT EXISTS idx_session_history_provider
  ON session_history(provider, last_activity_at DESC);

CREATE TABLE IF NOT EXISTS session_injection_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL,
  provider TEXT NOT NULL ${V6_PROVIDER_CHECK},
  compaction_epoch INTEGER NOT NULL DEFAULT 0,
  kind TEXT NOT NULL CHECK(kind IN ('prompt', 'failure')),
  status TEXT NOT NULL CHECK(status IN ('injected', 'no_matches', 'empty_prompt', 'trivial_prompt', 'timeout', 'error')),
  pipeline TEXT NOT NULL DEFAULT 'short-circuit',
  trigger_preview TEXT NOT NULL DEFAULT '',
  abstain_reason TEXT,
  stage1_candidates INTEGER NOT NULL DEFAULT 0,
  bm25_hits INTEGER NOT NULL DEFAULT 0,
  vector_hits INTEGER NOT NULL DEFAULT 0,
  suppressed_count INTEGER NOT NULL DEFAULT 0,
  reranker_called INTEGER NOT NULL DEFAULT 0,
  reranker_abstained INTEGER NOT NULL DEFAULT 0,
  injected_count INTEGER NOT NULL DEFAULT 0,
  context_chars INTEGER NOT NULL DEFAULT 0,
  total_ms INTEGER NOT NULL DEFAULT 0,
  matches_json TEXT NOT NULL DEFAULT '[]',
  created_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_session_inj_events_session
  ON session_injection_events(session_id, provider, created_at ASC, id ASC);

CREATE INDEX IF NOT EXISTS idx_session_inj_events_ts
  ON session_injection_events(created_at DESC);

CREATE TABLE IF NOT EXISTS session_memory_verdicts (
  session_id TEXT NOT NULL,
  provider TEXT NOT NULL ${V6_PROVIDER_CHECK},
  memory_id TEXT NOT NULL,
  memory_type TEXT,
  snippet TEXT NOT NULL DEFAULT '',
  first_injected_at INTEGER NOT NULL,
  last_injected_at INTEGER NOT NULL,
  inject_count INTEGER NOT NULL DEFAULT 1,
  trigger_kind TEXT NOT NULL DEFAULT 'prompt' CHECK(trigger_kind IN ('prompt', 'failure')),
  similarity REAL,
  score REAL,
  keyword_match INTEGER NOT NULL DEFAULT 0,
  auto_verdict TEXT CHECK(auto_verdict IN ('helpful', 'unhelpful')),
  auto_rated_at INTEGER,
  user_verdict TEXT CHECK(user_verdict IN ('helpful', 'unhelpful')),
  user_rated_at INTEGER,
  usage_counted INTEGER NOT NULL DEFAULT 0 CHECK(usage_counted IN (0, 1)),
  PRIMARY KEY (session_id, provider, memory_id)
);

CREATE INDEX IF NOT EXISTS idx_session_verdicts_session
  ON session_memory_verdicts(session_id, provider, first_injected_at ASC);

CREATE INDEX IF NOT EXISTS idx_session_verdicts_memory
  ON session_memory_verdicts(memory_id, last_injected_at DESC);

CREATE INDEX IF NOT EXISTS idx_session_verdicts_last_inj
  ON session_memory_verdicts(last_injected_at DESC);

CREATE TABLE IF NOT EXISTS daily_stats_snapshots (
  day_key TEXT PRIMARY KEY,
  timestamp INTEGER NOT NULL,
  active_count INTEGER NOT NULL DEFAULT 0,
  deprecated_count INTEGER NOT NULL DEFAULT 0,
  total_count INTEGER NOT NULL DEFAULT 0,
  avg_retrieval_count REAL NOT NULL DEFAULT 0,
  avg_usage_count REAL NOT NULL DEFAULT 0,
  avg_usage_ratio REAL NOT NULL DEFAULT 0,
  by_type_json TEXT NOT NULL DEFAULT '{}',
  updated_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memories_source_session
  ON memories(source_session_id) WHERE source_session_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_retrieval_telemetry_session_ts
  ON retrieval_telemetry(session_id, timestamp DESC) WHERE session_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_token_usage_events_session
  ON token_usage_events(session_id, timestamp DESC) WHERE session_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_extraction_runs_status_ts
  ON extraction_runs(status, timestamp DESC);
`

interface SchemaMetaSnapshot {
  schemaVersion?: string
  embeddingDim?: string
}

function readSchemaMeta(db: Database): SchemaMetaSnapshot | null {
  try {
    const rows = db
      .query<{ key: string; value: string }, []>(
        `SELECT key, value FROM schema_meta WHERE key IN ('schema_version', 'embedding_dim')`
      )
      .all()
    const snapshot: SchemaMetaSnapshot = {}
    for (const row of rows) {
      if (row.key === 'schema_version') snapshot.schemaVersion = row.value
      else if (row.key === 'embedding_dim') snapshot.embeddingDim = row.value
    }
    return snapshot
  } catch {
    return null
  }
}

function assertEmbeddingDimMatches(storedValue: string | undefined, expectedDim: number): void {
  if (storedValue === undefined) return
  const parsed = Number(storedValue)
  if (!Number.isInteger(parsed) || parsed !== expectedDim) {
    throw new EmbeddingDimensionMismatchError(expectedDim, storedValue)
  }
}

const OPEN_RETRY_BUDGET_MS = 250
const OPEN_RETRY_STEP_MS = 10

function isTransientSqliteBusyError(error: unknown): boolean {
  if (!error || typeof error !== 'object') return false
  const err = error as { code?: unknown; errno?: unknown; message?: unknown }
  const code = typeof err.code === 'string' ? err.code : ''
  if (code === 'SQLITE_BUSY' || code === 'SQLITE_BUSY_RECOVERY' || code === 'SQLITE_BUSY_SNAPSHOT') {
    return true
  }
  if (typeof err.errno === 'number' && (err.errno & 0xff) === 5) {
    return true
  }
  return typeof err.message === 'string' && err.message.toLowerCase().includes('database is locked')
}

function sleepSyncMs(ms: number): void {
  const globalBun = (globalThis as { Bun?: { sleepSync?: (durationMs: number) => void } }).Bun
  if (typeof globalBun?.sleepSync === 'function') {
    globalBun.sleepSync(ms)
    return
  }
  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms)
}

const RERANK_CAPTURES_DDL = `
CREATE TABLE IF NOT EXISTS rerank_captures (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  timestamp INTEGER NOT NULL,
  session_id TEXT,
  provider TEXT,
  project TEXT,
  rerank_outcome TEXT,
  serving_token TEXT,
  candidate_count INTEGER NOT NULL DEFAULT 0,
  selected_count INTEGER NOT NULL DEFAULT 0,
  duration_ms INTEGER NOT NULL DEFAULT 0,
  remaining_budget_ms INTEGER,
  payload_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rerank_captures_ts
  ON rerank_captures(timestamp DESC);
`

function ensureRerankCapturesTable(db: Database): void {
  const existing = db
    .query<{ name: string }, []>(
      `SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'rerank_captures'`
    )
    .get()
  if (!existing) {
    db.exec(RERANK_CAPTURES_DDL)
  }
}

const PENDING_HELPFUL_NOTICES_SESSION_INDEX_DDL = `
CREATE INDEX IF NOT EXISTS idx_pending_helpful_notices_session
  ON pending_helpful_notices(user_id, session_id, provider, delivered_at, created_at DESC);
`

const PENDING_HELPFUL_NOTICES_DDL = `
CREATE TABLE IF NOT EXISTS pending_helpful_notices (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id TEXT NOT NULL,
  session_id TEXT NOT NULL,
  provider TEXT NOT NULL,
  summary TEXT NOT NULL,
  helpful_memory_ids_json TEXT NOT NULL DEFAULT '[]',
  created_at INTEGER NOT NULL,
  delivered_at INTEGER
);
${PENDING_HELPFUL_NOTICES_SESSION_INDEX_DDL}
`

function ensurePendingHelpfulNoticesTable(db: Database): void {
  const existing = db
    .query<{ name: string }, []>(
      `SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'pending_helpful_notices'`
    )
    .get()
  if (!existing) {
    db.transaction(() => db.exec(PENDING_HELPFUL_NOTICES_DDL)).immediate()
    return
  }
  const hasSessionIndex = Boolean(
    db.query<{ name: string }, []>(
      `SELECT name FROM sqlite_master WHERE type = 'index' AND name = 'idx_pending_helpful_notices_session'`
    ).get()
  )
  const hasLegacyIndex = Boolean(
    db.query<{ name: string }, []>(
      `SELECT name FROM sqlite_master WHERE type = 'index' AND name = 'idx_pending_helpful_notices_user'`
    ).get()
  )
  if (!hasSessionIndex || hasLegacyIndex) {
    db.transaction(() => {
      if (hasLegacyIndex) db.exec('DROP INDEX IF EXISTS idx_pending_helpful_notices_user;')
      if (!hasSessionIndex) db.exec(PENDING_HELPFUL_NOTICES_SESSION_INDEX_DDL)
      db.run(
        `UPDATE pending_helpful_notices
         SET delivered_at = -1
         WHERE delivered_at IS NULL
           AND NOT EXISTS (
             SELECT 1 FROM active_sessions s
             WHERE s.session_id = pending_helpful_notices.session_id
               AND s.provider = pending_helpful_notices.provider
               AND s.user_id = pending_helpful_notices.user_id
           )`
      )
    }).immediate()
  }
}

function ensureHelpfulNoticeTables(db: Database): void {
  ensurePendingHelpfulNoticesTable(db)
  const deliveryCountsTable = db.query(
    `SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'helpful_notice_delivery_counts'`
  )
  if (deliveryCountsTable.get()) return

  db.transaction(() => {
    if (deliveryCountsTable.get()) return
    db.exec(`
      CREATE TABLE helpful_notice_delivery_counts (
        user_id TEXT PRIMARY KEY,
        delivered_count INTEGER NOT NULL
      );
      INSERT OR IGNORE INTO helpful_notice_delivery_counts (user_id, delivered_count)
      SELECT user_id, COUNT(*) FROM pending_helpful_notices
      WHERE delivered_at > 0 GROUP BY user_id;
    `)
  }).immediate()
}

function ensureActiveSessionsColumns(db: Database): void {
  const cols = new Set(
    db
      .query<{ name: string }, []>('PRAGMA table_info(active_sessions)')
      .all()
      .map(c => c.name)
  )
  if (cols.size > 0 && !cols.has('last_event_was_response')) {
    db.exec('ALTER TABLE active_sessions ADD COLUMN last_event_was_response INTEGER NOT NULL DEFAULT 0;')
  }
  if (cols.size > 0 && !cols.has('user_id')) {
    db.exec('ALTER TABLE active_sessions ADD COLUMN user_id TEXT;')
  }
  if (cols.size > 0 && !cols.has('helpful_rated_through')) {
    db.exec('ALTER TABLE active_sessions ADD COLUMN helpful_rated_through INTEGER NOT NULL DEFAULT 0;')
  }
}

function migrateSchema(db: Database, embeddingDim: number): void {
  const tx = db.transaction(() => {
    const currentMeta = readSchemaMeta(db)
    if (currentMeta?.embeddingDim !== undefined) {
      assertEmbeddingDimMatches(currentMeta.embeddingDim, embeddingDim)
    }
    if (currentMeta?.schemaVersion === SCHEMA_VERSION) {
      return
    }
    if (currentMeta?.schemaVersion === '3') {
      ensureExtractionRunsV4Columns(db)
      db.exec(SCHEMA_V4_ADDITIVE_DDL)
      backfillV4FromV3(db)
      migrateV4ToV5Data(db)
    } else if (currentMeta?.schemaVersion === '4') {
      migrateV4ToV5Data(db)
    } else if (currentMeta?.schemaVersion !== '5') {
      throw new SchemaVersionMismatchError(SCHEMA_VERSION, currentMeta?.schemaVersion ?? 'unknown')
    }
    migrateV5ToV6Providers(db)
    ensureActiveSessionsColumns(db)
    ensureRerankCapturesTable(db)
    ensureHelpfulNoticeTables(db)

    if (currentMeta?.embeddingDim === undefined) {
      db.run(
        `INSERT OR IGNORE INTO schema_meta(key, value) VALUES ('embedding_dim', ?)`,
        String(embeddingDim)
      )
    }
    db.run(
      `INSERT OR REPLACE INTO schema_meta(key, value) VALUES ('schema_version', ?)`,
      SCHEMA_VERSION
    )
  })
  tx.immediate()
}

export function initializeNamespaceSchema(
  db: Database,
  embeddingDim: number = DEFAULT_SERVER_EMBEDDING_DIM
): void {
  if (!Number.isInteger(embeddingDim) || embeddingDim <= 0) {
    throw new Error(`Invalid embeddingDim: ${embeddingDim}`)
  }

  // Set busy_timeout before WAL initialization/recovery so concurrent access waits instead of failing immediately
  db.exec('PRAGMA busy_timeout = 5000;')
  db.exec('PRAGMA journal_mode = WAL;')
  db.exec('PRAGMA synchronous = NORMAL;')
  db.exec('PRAGMA foreign_keys = ON;')

  // Fast read-only check on already-initialized databases avoids redundant DDL, PRAGMA table_info, and write locks
  const existingMeta = readSchemaMeta(db)
  if (existingMeta?.embeddingDim !== undefined) {
    assertEmbeddingDimMatches(existingMeta.embeddingDim, embeddingDim)
  }
  if (
    existingMeta?.schemaVersion === SCHEMA_VERSION
    && existingMeta.embeddingDim === String(embeddingDim)
  ) {
    ensureActiveSessionsColumns(db)
    ensureRerankCapturesTable(db)
    ensureHelpfulNoticeTables(db)
    return
  }
  if (existingMeta?.schemaVersion === '3' || existingMeta?.schemaVersion === '4' || existingMeta?.schemaVersion === '5') {
    migrateSchema(db, embeddingDim)
    return
  }
  if (existingMeta?.schemaVersion !== undefined && existingMeta.schemaVersion !== SCHEMA_VERSION) {
    throw new SchemaVersionMismatchError(SCHEMA_VERSION, existingMeta.schemaVersion)
  }

  db.exec(SCHEMA_DDL)
  ensureActiveSessionsColumns(db)
  ensureRerankCapturesTable(db)
  ensureHelpfulNoticeTables(db)
  ensureExtractionRunsV4Columns(db)
  db.exec(SCHEMA_V4_ADDITIVE_DDL)
  db.transaction(() => migrateV5ToV6Providers(db)).immediate()

  db.run(
    'INSERT OR IGNORE INTO schema_meta(key, value) VALUES (?, ?)',
    'embedding_dim',
    String(embeddingDim)
  )
  db.run(
    'INSERT OR IGNORE INTO schema_meta(key, value) VALUES (?, ?)',
    'schema_version',
    SCHEMA_VERSION
  )
  const verifiedMeta = readSchemaMeta(db)
  assertEmbeddingDimMatches(verifiedMeta?.embeddingDim, embeddingDim)
  if (verifiedMeta?.schemaVersion !== undefined && verifiedMeta.schemaVersion !== SCHEMA_VERSION) {
    throw new SchemaVersionMismatchError(SCHEMA_VERSION, verifiedMeta.schemaVersion)
  }
}

export function openNamespaceDatabase(
  dataDir: string,
  namespace: string,
  options: { embeddingDim?: number } = {}
): { db: Database; dbPath: string } {
  const dbPath = resolveNamespaceDbPath(dataDir, namespace)
  const embeddingDim = options.embeddingDim ?? DEFAULT_SERVER_EMBEDDING_DIM
  const deadline = Date.now() + OPEN_RETRY_BUDGET_MS

  while (true) {
    const db = new Database(dbPath, { create: true, readwrite: true })
    try {
      initializeNamespaceSchema(db, embeddingDim)
      enforceDbFilePermissions(dbPath)
      return { db, dbPath }
    } catch (error) {
      try {
        db.close(false)
      } catch {
        // ignore close error on init failure
      }
      if (isTransientSqliteBusyError(error) && Date.now() < deadline) {
        sleepSyncMs(OPEN_RETRY_STEP_MS)
        continue
      }
      throw error
    }
  }
}

export interface NamespaceDbPoolOptions {
  dataDir: string
  maxOpenDbs?: number
  idleTtlMs?: number
  embeddingDim?: number
  defaultSettingsOverrides?: Partial<Settings>
  clock?: Clock
  onEvict?: (namespace: string) => void
}

interface PoolEntry {
  namespace: string
  db: Database
  dbPath: string
  lastUsedAt: number
}

export class NamespaceDbPool {
  readonly dataDir: string
  readonly maxOpenDbs: number
  readonly idleTtlMs: number
  readonly embeddingDim: number
  readonly defaultSettingsOverrides?: Partial<Settings>
  private readonly clock: Clock
  private readonly onEvict?: (namespace: string) => void
  private readonly handles = new Map<string, PoolEntry>()
  private closed = false

  constructor(options: NamespaceDbPoolOptions) {
    this.dataDir = ensureSecureDataDir(options.dataDir)
    this.maxOpenDbs = Math.max(1, Math.trunc(options.maxOpenDbs ?? DEFAULT_MAX_OPEN_DBS))
    this.idleTtlMs = Math.max(0, Math.trunc(options.idleTtlMs ?? DEFAULT_DB_IDLE_TTL_MS))
    this.embeddingDim = options.embeddingDim ?? DEFAULT_SERVER_EMBEDDING_DIM
    this.defaultSettingsOverrides = options.defaultSettingsOverrides
    this.clock = options.clock ?? systemClock
    this.onEvict = options.onEvict
  }

  isClosed(): boolean {
    return this.closed
  }

  getDb(namespace: string): Database {
    if (this.closed) {
      throw new DatabasePoolClosedError()
    }
    const validNs = validateNamespace(namespace)
    const now = this.clock.now()
    this.evictIdle(validNs, now)

    const existing = this.handles.get(validNs)
    if (existing) {
      // Refresh LRU order (delete + re-insert moves key to Map tail)
      this.handles.delete(validNs)
      existing.lastUsedAt = now
      this.handles.set(validNs, existing)
      return existing.db
    }

    while (this.handles.size >= this.maxOpenDbs) {
      const oldestKey = this.handles.keys().next().value
      if (!oldestKey) break
      this.closeEntry(oldestKey)
    }

    const { db, dbPath } = openNamespaceDatabase(this.dataDir, validNs, {
      embeddingDim: this.embeddingDim
    })
    if (this.closed) {
      try {
        db.close(false)
      } catch {
        // ignore close errors
      }
      throw new DatabasePoolClosedError()
    }
    this.handles.set(validNs, {
      namespace: validNs,
      db,
      dbPath,
      lastUsedAt: now
    })
    return db
  }

  hasOpenDb(namespace: string): boolean {
    const validNs = validateNamespace(namespace)
    return this.handles.has(validNs)
  }

  /**
   * Read-only lookup of an already-open namespace Database handle.
   * Never opens a closed DB, never refreshes `lastUsedAt`, and never mutates LRU order (Bug #8).
   */
  peekOpenDb(namespace: string): Database | null {
    if (this.closed) return null
    const validNs = validateNamespace(namespace)
    return this.handles.get(validNs)?.db ?? null
  }

  listOpenNamespaces(): string[] {
    return Array.from(this.handles.keys())
  }

  evictIdle(excludeNamespace?: string, nowMs?: number): number {
    if (this.idleTtlMs <= 0) return 0
    const now = nowMs ?? this.clock.now()
    let evicted = 0
    for (const [ns, entry] of Array.from(this.handles.entries())) {
      if (ns === excludeNamespace) continue
      if (now - entry.lastUsedAt >= this.idleTtlMs) {
        this.closeEntry(ns)
        evicted += 1
      }
    }
    return evicted
  }

  closeAll(): void {
    this.closed = true
    for (const ns of Array.from(this.handles.keys())) {
      this.closeEntry(ns)
    }
  }

  private closeEntry(namespace: string): boolean {
    const entry = this.handles.get(namespace)
    if (!entry) return false
    this.handles.delete(namespace)
    try {
      entry.db.exec('PRAGMA wal_checkpoint(TRUNCATE);')
    } catch {
      // ignore checkpoint errors during close/eviction
    }
    try {
      entry.db.close(false)
    } catch {
      // ignore close errors during eviction
    }
    if (this.onEvict) {
      try {
        this.onEvict(namespace)
      } catch {
        // ignore listener errors
      }
    }
    return true
  }
}
