import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { describe, expect, it } from 'bun:test'
import { OPENAI_TEXT_EMBEDDING_3_THRESHOLD_DEFAULTS, resolveEmbeddingThresholdDefaults } from '@claude-memory/core'
import { NamespaceDbPool } from '../src/db.js'
import { SqliteSettingsStore } from '../src/sqlite-settings.js'
import {
  DEFAULT_MEMORY_HOST,
  DEFAULT_MEMORY_PORT,
  DEFAULT_MEMORY_SOCKET_MODE,
  ProxyConfigError,
  loadProxyServerConfig
} from '../src/config.js'

describe('config.ts — ProxyServerConfig env loading & validation', () => {
  it('loads sensible defaults with optional secrets/keys omitted at boot', () => {
    const cfg = loadProxyServerConfig({ HOME: '/tmp/cm-home' })

    expect(cfg.dataDir).toBe(path.join('/tmp/cm-home', '.claude-memory', 'proxy-data'))
    expect(cfg.socketPath).toBeUndefined()
    expect(cfg.socketMode).toBe(DEFAULT_MEMORY_SOCKET_MODE)
    expect(cfg.socketMode).toBe(0o660)
    expect(cfg.host).toBe(DEFAULT_MEMORY_HOST)
    expect(cfg.host).toBe('127.0.0.1')
    expect(cfg.port).toBe(DEFAULT_MEMORY_PORT)
    expect(cfg.port).toBe(8090)
    expect(cfg.internalSecret).toBeUndefined()
    expect(cfg.openRouterApiKey).toBeUndefined()
    expect(cfg.openRouterBaseUrl).toBe('https://openrouter.ai/api/v1')
    expect(cfg.openRouterProvider).toBeUndefined()
    expect(cfg.aiProxyInternalUrl).toBe('')
    expect(cfg.memoryProxyApiKey).toBe('')
    expect(cfg.sessionIdleMs).toBe(900_000)
    expect(cfg.idleSweepIntervalMs).toBe(60_000)
    expect(cfg.maintenanceInitialDelayMs).toBe(60_000)
    expect(cfg.maintenanceIntervalMs).toBe(3_600_000)
    expect(cfg.hasExplicitMaintenanceIntervalOverride).toBe(false)
    expect(cfg.vectorMaxBytes).toBe(256 * 1024 * 1024)
    expect(cfg.vectorIdleTtlMs).toBe(900_000)
    expect(cfg.maxOpenDbs).toBe(32)
    expect(cfg.dbIdleTtlMs).toBe(900_000)
  })

  it('parses all explicit env overrides and octal socket modes cleanly', () => {
    const cfg = loadProxyServerConfig({
      MEMORY_DATA_DIR: '/var/lib/claude-memory',
      MEMORY_SOCKET_PATH: '/run/claude-memory/mem.sock',
      MEMORY_SOCKET_MODE: '0o600',
      MEMORY_HOST: '127.0.0.2',
      MEMORY_PORT: '9095',
      MEMORY_INTERNAL_SECRET: 'sec-123',
      OPENROUTER_API_KEY: 'sk-or-test',
      OPENROUTER_BASE_URL: 'https://openrouter.example/api/v1/',
      OPENROUTER_PROVIDER: '{"order":["SiliconFlow"],"ignore":["Nebius"]}',
      AI_PROXY_INTERNAL_URL: 'http://127.0.0.1:8080/',
      MEMORY_PROXY_API_KEY: 'ap-mem-key',
      MEMORY_SESSION_IDLE_MS: '250',
      MEMORY_IDLE_SWEEP_INTERVAL_MS: '100',
      MEMORY_MAINTENANCE_INITIAL_DELAY_MS: '0',
      MEMORY_MAINTENANCE_INTERVAL_MS: '200',
      MEMORY_VECTOR_CACHE_MAX_BYTES: '1048576',
      MEMORY_VECTOR_CACHE_IDLE_TTL_MS: '5000',
      MEMORY_DB_MAX_OPEN: '8',
      MEMORY_DB_IDLE_TTL_MS: '4000'
    })

    expect(cfg.dataDir).toBe('/var/lib/claude-memory')
    expect(cfg.socketPath).toBe('/run/claude-memory/mem.sock')
    expect(cfg.socketMode).toBe(0o600)
    expect(cfg.host).toBe('127.0.0.2')
    expect(cfg.port).toBe(9095)
    expect(cfg.internalSecret).toBe('sec-123')
    expect(cfg.openRouterApiKey).toBe('sk-or-test')
    expect(cfg.openRouterBaseUrl).toBe('https://openrouter.example/api/v1')
    expect(cfg.openRouterProvider).toEqual({ order: ['SiliconFlow'], ignore: ['Nebius'] })
    expect(cfg.aiProxyInternalUrl).toBe('http://127.0.0.1:8080')
    expect(cfg.memoryProxyApiKey).toBe('ap-mem-key')
    expect(cfg.sessionIdleMs).toBe(250)
    expect(cfg.idleSweepIntervalMs).toBe(100)
    expect(cfg.maintenanceInitialDelayMs).toBe(0)
    expect(cfg.maintenanceIntervalMs).toBe(200)
    expect(cfg.hasExplicitMaintenanceIntervalOverride).toBe(true)
    expect(cfg.vectorMaxBytes).toBe(1_048_576)
    expect(cfg.vectorIdleTtlMs).toBe(5_000)
    expect(cfg.maxOpenDbs).toBe(8)
    expect(cfg.dbIdleTtlMs).toBe(4_000)

    expect(loadProxyServerConfig({ MEMORY_SOCKET_MODE: '0660' }).socketMode).toBe(0o660)
    expect(loadProxyServerConfig({ MEMORY_SOCKET_MODE: '640' }).socketMode).toBe(0o640)
  })

  it('rejects invalid ports, octal socket modes, URLs, null bytes, and out-of-range integers', () => {
    const invalidCases: Array<Record<string, string>> = [
      { MEMORY_PORT: '0' },
      { MEMORY_PORT: '65536' },
      { MEMORY_PORT: '8090abc' },
      { MEMORY_PORT: '80.5' },
      { MEMORY_SOCKET_MODE: '0888' },
      { MEMORY_SOCKET_MODE: '1000' },
      { MEMORY_SOCKET_MODE: 'rwx' },
      { MEMORY_SESSION_IDLE_MS: '0' },
      { MEMORY_IDLE_SWEEP_INTERVAL_MS: '9' },
      { MEMORY_MAINTENANCE_INITIAL_DELAY_MS: '-1' },
      { MEMORY_MAINTENANCE_INTERVAL_MS: '5' },
      { MEMORY_MAINTENANCE_INTERVAL_MS: '100ms' },
      { MEMORY_VECTOR_CACHE_MAX_BYTES: '-10' },
      { MEMORY_DB_MAX_OPEN: '0' },
      { OPENROUTER_BASE_URL: 'ftp://invalid.example' },
      { OPENROUTER_PROVIDER: '{invalid' },
      { OPENROUTER_PROVIDER: '["SiliconFlow"]' },
      { OPENROUTER_PROVIDER: '"SiliconFlow"' },
      { OPENROUTER_PROVIDER: 'null' },
      { AI_PROXY_INTERNAL_URL: 'not-a-url' },
      { MEMORY_DATA_DIR: '/tmp/bad\0dir' },
      { MEMORY_SOCKET_PATH: '/tmp/bad\0sock' }
    ]

    for (const env of invalidCases) {
      expect(() => loadProxyServerConfig(env)).toThrow(ProxyConfigError)
    }
  })

  it('parses direct embedding configuration without affecting default OpenRouter mode', () => {
    const openRouterCfg = loadProxyServerConfig({
      OPENROUTER_API_KEY: 'sk-or-default',
      OPENROUTER_BASE_URL: 'https://openrouter.ai/api/v1'
    })
    expect(openRouterCfg.directEmbedding).toBe(false)
    expect(openRouterCfg.embeddingBaseUrl).toBe('https://openrouter.ai/api/v1')
    expect(openRouterCfg.embeddingApiKey).toBe('sk-or-default')
    expect(openRouterCfg.embeddingModel).toBe('openai/text-embedding-3-large')

    const directCfg = loadProxyServerConfig({
      OPENROUTER_API_KEY: 'sk-or-unused',
      EMBEDDING_BASE_URL: 'https://api.deepinfra.com/v1/openai',
      EMBEDDING_MODEL: 'Qwen/Qwen3-Embedding-8B',
      EMBEDDING_API_KEY: 'sk-di-secret'
    })
    expect(directCfg.directEmbedding).toBe(true)
    expect(directCfg.embeddingBaseUrl).toBe('https://api.deepinfra.com/v1/openai')
    expect(directCfg.embeddingApiKey).toBe('sk-di-secret')
    expect(directCfg.embeddingModel).toBe('Qwen/Qwen3-Embedding-8B')

    // Reject partial or contradictory direct embedding configuration so credentials never leak cross-provider
    const partialDirectCases: Array<Record<string, string>> = [
      { EMBEDDING_BASE_URL: 'https://api.deepinfra.com/v1/openai', OPENROUTER_API_KEY: 'sk-or-only' },
      { EMBEDDING_API_KEY: 'sk-di-only', OPENROUTER_BASE_URL: 'https://openrouter.ai/api/v1' },
      { EMBEDDING_DIRECT: 'true', OPENROUTER_API_KEY: 'sk-or-only' },
      { EMBEDDING_DIRECT: 'false', EMBEDDING_BASE_URL: 'https://api.deepinfra.com/v1/openai', EMBEDDING_API_KEY: 'sk-di-secret' },
      { EMBEDDING_DIRECT: 'maybe' },
      { EMBEDDING_BASE_URL: 'ftp://bad.example', EMBEDDING_API_KEY: 'sk-di-secret' }
    ]
    for (const env of partialDirectCases) {
      expect(() => loadProxyServerConfig(env)).toThrow(ProxyConfigError)
    }

    // Hedged fallback embedding configuration + strict validation
    const hedgedCfg = loadProxyServerConfig({
      EMBEDDING_BASE_URL: 'https://api.deepinfra.com/v1/openai',
      EMBEDDING_MODEL: 'Qwen/Qwen3-Embedding-8B',
      EMBEDDING_API_KEY: 'sk-di-secret',
      EMBEDDING_FALLBACK_BASE_URL: 'https://openrouter.ai/api/v1',
      EMBEDDING_FALLBACK_MODEL: 'qwen/qwen3-embedding-8b',
      EMBEDDING_FALLBACK_API_KEY: 'sk-or-fallback',
      EMBEDDING_FALLBACK_PROVIDER: '{"only":["PrimeIntellect"],"allow_fallbacks":false,"data_collection":"deny"}',
      EMBEDDING_HEDGE_DELAY_MS: '800'
    })
    expect(hedgedCfg.embeddingFallbackBaseUrl).toBe('https://openrouter.ai/api/v1')
    expect(hedgedCfg.embeddingFallbackApiKey).toBe('sk-or-fallback')
    expect(hedgedCfg.embeddingFallbackModel).toBe('qwen/qwen3-embedding-8b')
    expect(hedgedCfg.embeddingFallbackDirect).toBe(false)
    expect(hedgedCfg.embeddingFallbackProvider).toEqual({
      only: ['PrimeIntellect'],
      allow_fallbacks: false,
      data_collection: 'deny'
    })
    expect(hedgedCfg.embeddingHedgeDelayMs).toBe(800)

    const invalidFallbackCases: Array<Record<string, string>> = [
      { EMBEDDING_FALLBACK_BASE_URL: 'https://openrouter.ai/api/v1' },
      { EMBEDDING_FALLBACK_API_KEY: 'sk-or-only' },
      { EMBEDDING_FALLBACK_BASE_URL: 'https://openrouter.ai/api/v1', EMBEDDING_FALLBACK_API_KEY: 'sk-or-only' },
      {
        EMBEDDING_FALLBACK_BASE_URL: 'https://openrouter.ai/api/v1',
        EMBEDDING_FALLBACK_MODEL: 'qwen/qwen3-embedding-8b',
        EMBEDDING_FALLBACK_API_KEY: 'sk-or-only',
        EMBEDDING_FALLBACK_DIRECT: 'true',
        EMBEDDING_FALLBACK_PROVIDER: '{"only":["PrimeIntellect"]}'
      },
      {
        EMBEDDING_MODEL: 'openai/text-embedding-3-large',
        EMBEDDING_FALLBACK_BASE_URL: 'https://openrouter.ai/api/v1',
        EMBEDDING_FALLBACK_MODEL: 'qwen/qwen3-embedding-8b',
        EMBEDDING_FALLBACK_API_KEY: 'sk-or-only'
      },
      { EMBEDDING_HEDGE_DELAY_MS: '10' }
    ]
    for (const env of invalidFallbackCases) {
      expect(() => loadProxyServerConfig(env)).toThrow(ProxyConfigError)
    }
  })

  it('applies calibrated text-embedding-3-* threshold defaults through NamespaceDbPool and keeps sparse saves clean', () => {
    expect(resolveEmbeddingThresholdDefaults('openai/text-embedding-3-large')).toEqual(
      OPENAI_TEXT_EMBEDDING_3_THRESHOLD_DEFAULTS
    )
    expect(resolveEmbeddingThresholdDefaults('text-embedding-3-small')).toEqual(
      OPENAI_TEXT_EMBEDDING_3_THRESHOLD_DEFAULTS
    )
    expect(resolveEmbeddingThresholdDefaults('qwen/qwen3-embedding-8b')).toEqual({})

    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cm-te3-settings-'))
    const pool = new NamespaceDbPool({
      dataDir: dir,
      defaultSettingsOverrides: resolveEmbeddingThresholdDefaults('openai/text-embedding-3-large')
    })
    try {
      const store = new SqliteSettingsStore({ namespace: 'te3_ns', dbPool: pool })
      const loaded = store.loadSettings()
      expect(loaded.settings.stage1MinSimilarity).toBe(0.30)
      expect(loaded.settings.consolidationThreshold).toBe(0.67)
      expect(loaded.settings.extractionDedupThreshold).toBe(0.77)
      expect(loaded.settings.writeReconciliationThreshold).toBe(0.62)
      expect(loaded.overrides).toEqual({})

      // Saving an unrelated toggle keeps calibrated defaults out of persisted overrides.
      const saved = store.saveSettings({ autoExtract: false }, { enforceUserAllowlist: true })
      expect(saved.settings.stage1MinSimilarity).toBe(0.30)
      expect(saved.overrides).toEqual({ autoExtract: false })

      // Explicit user overrides still take precedence over model defaults.
      const custom = store.saveSettings({ stage1MinSimilarity: 0.38 }, { enforceUserAllowlist: true })
      expect(custom.settings.stage1MinSimilarity).toBe(0.38)
      expect(custom.overrides).toEqual({ stage1MinSimilarity: 0.38, autoExtract: false })
    } finally {
      pool.closeAll()
      fs.rmSync(dir, { recursive: true, force: true })
    }
  })
})
