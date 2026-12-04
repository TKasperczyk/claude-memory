import type { Database } from 'bun:sqlite'

const LEGACY_PROVIDER_CHECK = /CHECK\s*\(\s*provider\s+IN\s*\(\s*'anthropic'\s*,\s*'openai'\s*\)\s*\)/i
export const V6_PROVIDER_CHECK = "CHECK(provider IN ('anthropic', 'openai', 'google'))"

/** Rebuild the constrained tables inside the caller's immediate schema transaction. */
export function migrateV5ToV6Providers(db: Database): void {
  const tables = db.query<{ name: string; sql: string }, []>(
    "SELECT name, sql FROM sqlite_schema WHERE type = 'table' AND sql IS NOT NULL"
  ).all()
  for (const { name, sql } of tables) {
    if (!LEGACY_PROVIDER_CHECK.test(sql)) continue
    const table = quoteIdentifier(name)
    const temp = quoteIdentifier(`${name}_v6`)
    const dependentDdl = db.query<{ sql: string }, [string]>(
      "SELECT sql FROM sqlite_schema WHERE tbl_name = ? AND type IN ('index', 'trigger') AND sql IS NOT NULL"
    ).all(name)
    const sequence = /\bAUTOINCREMENT\b/i.test(sql)
      ? db.query<{ seq: number }, [string]>('SELECT seq FROM sqlite_sequence WHERE name = ?').get(name)
      : null
    const schema = sql.slice(sql.indexOf('(')).replace(LEGACY_PROVIDER_CHECK, V6_PROVIDER_CHECK)
    db.exec(`CREATE TABLE ${temp} ${schema};
      INSERT INTO ${temp} SELECT * FROM ${table};
      DROP TABLE ${table};
      ALTER TABLE ${temp} RENAME TO ${table};`)
    for (const entry of dependentDdl) db.exec(entry.sql)
    if (sequence) {
      db.run('INSERT INTO sqlite_sequence (name, seq) SELECT ?, ? WHERE NOT EXISTS (SELECT 1 FROM sqlite_sequence WHERE name = ?)', name, sequence.seq, name)
      db.run('UPDATE sqlite_sequence SET seq = MAX(seq, ?) WHERE name = ?', sequence.seq, name)
    }
  }
}

function quoteIdentifier(identifier: string): string {
  return `"${identifier.replaceAll('"', '""')}"`
}
