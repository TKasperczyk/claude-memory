import {
  ALL_SETTINGS_FIELDS,
  CURRENT_SETTINGS_VERSION,
  DEFAULT_SETTINGS,
  KNOWN_SETTING_KEYS,
  buildSparseSettingsFile,
  diffSettingsOverrides,
  filterServerUserEditableSettings,
  isPlainObject,
  normalizeSettingValue,
  systemClock,
  validateSettingValue,
  type Clock,
  type Settings
} from '@claude-memory/core'
import { validateNamespace, type NamespaceDbPool } from './db.js'

export class SettingsValidationError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'SettingsValidationError'
  }
}

export interface PersistedNamespaceSettings {
  settingsVersion: number
  settings: Settings
  topK: number
  autoExtract: boolean
  autoInject: boolean
  overrides: Partial<Settings> & { autoExtract?: boolean; autoInject?: boolean }
}

export interface SaveSettingsOptions {
  /**
   * When true (required for non-admin user APIs like `PUT /v1/memory/me/settings`),
   * strictly restricts mutable fields to `@claude-memory/core`'s
   * `SERVER_USER_EDITABLE_SETTING_KEYS` plus `topK`, `autoExtract`, and `autoInject`.
   */
  enforceUserAllowlist?: boolean
}

function parseBoolOptional(value: unknown): boolean | null {
  if (typeof value === 'boolean') return value
  if (value === 'true') return true
  if (value === 'false') return false
  return null
}

export class SqliteSettingsStore {
  readonly namespace: string
  private readonly dbPool: NamespaceDbPool
  private readonly clock: Clock

  constructor(options: { namespace: string; dbPool: NamespaceDbPool; clock?: Clock }) {
    this.namespace = validateNamespace(options.namespace)
    this.dbPool = options.dbPool
    this.clock = options.clock ?? systemClock
  }

  private resolveBaseDefaults(): Settings {
    const extra = this.dbPool.defaultSettingsOverrides
    return extra ? ({ ...DEFAULT_SETTINGS, ...extra } as Settings) : DEFAULT_SETTINGS
  }

  loadSettings(): PersistedNamespaceSettings {
    const db = this.dbPool.getDb(this.namespace)
    const row = db
      .query<{ settings_version: number; settings_json: string }, []>(
        'SELECT settings_version, settings_json FROM user_settings WHERE id = 1'
      )
      .get()

    const baseDefaults = this.resolveBaseDefaults()
    const resolved: Record<string, number | boolean | string> = { ...baseDefaults }
    let autoExtract = true
    let autoInject = true

    if (row?.settings_json) {
      try {
        const parsed = JSON.parse(row.settings_json) as unknown
        if (isPlainObject(parsed)) {
          for (const field of ALL_SETTINGS_FIELDS) {
            if (!Object.prototype.hasOwnProperty.call(parsed, field.key)) continue
            const validation = validateSettingValue(field.key, parsed[field.key])
            if (validation.ok) {
              resolved[field.key] = normalizeSettingValue(validation.normalized)
            }
          }
          if (Object.prototype.hasOwnProperty.call(parsed, 'autoExtract')) {
            const parsedBool = parseBoolOptional(parsed.autoExtract)
            if (parsedBool !== null) autoExtract = parsedBool
          }
          if (Object.prototype.hasOwnProperty.call(parsed, 'autoInject')) {
            const parsedBool = parseBoolOptional(parsed.autoInject)
            if (parsedBool !== null) autoInject = parsedBool
          }
        }
      } catch {
        // fallback to defaults
      }
    }

    const typedSettings = resolved as unknown as Settings
    const overrides: PersistedNamespaceSettings['overrides'] = {
      ...diffSettingsOverrides(typedSettings, baseDefaults),
      ...(!autoExtract ? { autoExtract: false } : {}),
      ...(!autoInject ? { autoInject: false } : {})
    }

    return {
      settingsVersion: CURRENT_SETTINGS_VERSION,
      settings: typedSettings,
      topK: typedSettings.maxRecords,
      autoExtract,
      autoInject,
      overrides
    }
  }

  saveSettings(
    patch: Partial<Settings> & { topK?: number; autoExtract?: boolean; autoInject?: boolean },
    options: SaveSettingsOptions = {}
  ): PersistedNamespaceSettings {
    if (!isPlainObject(patch)) {
      throw new SettingsValidationError('Settings payload must be a JSON object')
    }

    const current = this.loadSettings()
    const nextSettings: Record<string, number | boolean | string> = { ...current.settings }
    let nextAutoExtract = current.autoExtract
    let nextAutoInject = current.autoInject

    // Support `topK` UI alias for `maxRecords` (explicit `maxRecords` wins if both provided)
    const normalizedPatch: Record<string, unknown> = { ...patch }
    if (Object.prototype.hasOwnProperty.call(normalizedPatch, 'topK')) {
      if (!Object.prototype.hasOwnProperty.call(normalizedPatch, 'maxRecords')) {
        normalizedPatch.maxRecords = normalizedPatch.topK
      }
      delete normalizedPatch.topK
    }

    const remainingSettingsPatch: Record<string, unknown> = {}
    for (const [key, rawVal] of Object.entries(normalizedPatch)) {
      if (key === 'settingsVersion') continue
      if (key === 'autoExtract') {
        const b = parseBoolOptional(rawVal)
        if (b === null) throw new SettingsValidationError('Invalid autoExtract: must be a boolean')
        nextAutoExtract = b
        continue
      }
      if (key === 'autoInject') {
        const b = parseBoolOptional(rawVal)
        if (b === null) throw new SettingsValidationError('Invalid autoInject: must be a boolean')
        nextAutoInject = b
        continue
      }
      remainingSettingsPatch[key] = rawVal
    }

    if (options.enforceUserAllowlist) {
      const filtered = filterServerUserEditableSettings(remainingSettingsPatch)
      if (filtered.rejectedKeys.length > 0) {
        throw new SettingsValidationError(
          `Disallowed setting(s): ${filtered.rejectedKeys.join(', ')}`
        )
      }
      const errorEntries = Object.entries(filtered.errors)
      if (errorEntries.length > 0) {
        const [badKey, badMsg] = errorEntries[0]!
        throw new SettingsValidationError(`Invalid ${badKey}: ${badMsg}`)
      }
      for (const [key, val] of Object.entries(filtered.allowed)) {
        if (val !== undefined) {
          nextSettings[key] = val
        }
      }
    } else {
      for (const [key, rawVal] of Object.entries(remainingSettingsPatch)) {
        if (!KNOWN_SETTING_KEYS.has(key)) {
          throw new SettingsValidationError(`Unknown setting: ${key}`)
        }
        const validation = validateSettingValue(key as keyof Settings, rawVal)
        if (!validation.ok) {
          throw new SettingsValidationError(`Invalid ${key}: ${validation.error}`)
        }
        nextSettings[key] = normalizeSettingValue(validation.normalized)
      }
    }

    const baseDefaults = this.resolveBaseDefaults()
    const typedSettings = nextSettings as unknown as Settings
    const sparsePayload: Record<string, number | boolean | string> = {
      ...buildSparseSettingsFile(typedSettings, baseDefaults),
      ...(!nextAutoExtract ? { autoExtract: false } : {}),
      ...(!nextAutoInject ? { autoInject: false } : {})
    }
    const overrides: PersistedNamespaceSettings['overrides'] = {
      ...diffSettingsOverrides(typedSettings, baseDefaults),
      ...(!nextAutoExtract ? { autoExtract: false } : {}),
      ...(!nextAutoInject ? { autoInject: false } : {})
    }

    const db = this.dbPool.getDb(this.namespace)
    const now = this.clock.now()
    db.run(
      `INSERT INTO user_settings (id, settings_version, settings_json, updated_at)
       VALUES (1, ?, ?, ?)
       ON CONFLICT(id) DO UPDATE SET
         settings_version = excluded.settings_version,
         settings_json = excluded.settings_json,
         updated_at = excluded.updated_at`,
      CURRENT_SETTINGS_VERSION,
      JSON.stringify(sparsePayload),
      now
    )

    return {
      settingsVersion: CURRENT_SETTINGS_VERSION,
      settings: typedSettings,
      topK: typedSettings.maxRecords,
      autoExtract: nextAutoExtract,
      autoInject: nextAutoInject,
      overrides
    }
  }
}
