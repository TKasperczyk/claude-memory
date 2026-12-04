import path from 'path'
import {
  CONTEXT_PREAMBLE,
  applyMMR,
  applyRecentlyInjectedSuppression,
  computeEmbeddingTimeoutMs,
  computeUnifiedScore,
  cosineSimilarity,
  extractFallbackKeywords,
  retrieveContextCore,
  systemClock,
  type RetrievalDiagnostics,
  type RetrievalRequest,
  type RetrievalResult,
  type RetrievalSettings,
  type RetrievalTelemetry,
  type UnifiedScoreBreakdown,
  type UnifiedScoreInputs,
  UNIFIED_SEMANTIC_WEIGHT
} from '@claude-memory/core'
import { extractSignals, findAncestorProjects } from './context.js'
import {
  createLanceDbMemoryStore,
  createLocalEmbeddingClient,
  createLocalLlmTransport,
  createLocalSessionSuppressionStore,
  createLocalTokenUsageRecorder,
  createLocalTranscriptProvider
} from './core-adapters.js'
import { closeLanceDB, initLanceDB } from './lancedb.js'
import { canonicalizePath } from './paths.js'
import { isStrictCatchAllRoot, resolveRetrievalScope } from './scope-attribution.js'
import { loadSettings } from './settings.js'
import { DEFAULT_CONFIG, type Config, type PrePromptInput } from './types.js'

export {
  UNIFIED_SEMANTIC_WEIGHT,
  applyMMR,
  applyRecentlyInjectedSuppression,
  computeEmbeddingTimeoutMs,
  computeUnifiedScore,
  cosineSimilarity,
  extractFallbackKeywords,
  type RetrievalDiagnostics,
  type RetrievalRequest,
  type RetrievalResult,
  type RetrievalTelemetry,
  type UnifiedScoreBreakdown,
  type UnifiedScoreInputs
}

export type PrePromptResult = RetrievalResult
export type PrePromptDiagnostics = RetrievalDiagnostics

export type RetrievalOptions = {
  projectRoot?: string
  settingsOverride?: Partial<RetrievalSettings>
  diagnostic?: boolean
  closeOnTimeout?: boolean
}

function applySettingsToConfig(config: Config, settings: RetrievalSettings): Config {
  return {
    ...config,
    injection: {
      ...config.injection,
      maxRecords: settings.maxRecords,
      maxTokens: settings.maxTokens
    }
  }
}

/**
 * Core retrieval logic used by hooks and the dashboard.
 */
export async function retrieveContext(
  input: RetrievalRequest,
  config: Config = DEFAULT_CONFIG,
  options: RetrievalOptions = {}
): Promise<RetrievalResult> {
  if (!input.prompt || !input.prompt.trim()) {
    return {
      context: null,
      signals: { errors: [], commands: [] },
      results: [],
      injectedRecords: [],
      timedOut: false
    }
  }

  const signals = extractSignals(input.prompt, input.cwd, options.projectRoot)
  const baseSettings = loadSettings()
  const settings: RetrievalSettings = options.settingsOverride
    ? { ...baseSettings, ...options.settingsOverride }
    : baseSettings
  const runtimeConfig = applySettingsToConfig(config, settings)

  const attribution = resolveRetrievalScope(input.cwd, signals.projectRoot)
  const project = attribution.isCatchAll ? undefined : attribution.project
  const ancestorProjects = project
    ? findAncestorProjects(project).filter(ancestor => !isStrictCatchAllRoot(ancestor))
    : []
  const linkedWorkspaces = (runtimeConfig.linkedWorkspaces ?? [])
    .map(workspace => canonicalizePath(workspace))
    .filter(workspace => workspace && workspace !== project && !isStrictCatchAllRoot(workspace))

  const tableName = runtimeConfig.lancedb.table
  const store = createLanceDbMemoryStore(runtimeConfig)

  return retrieveContextCore(
    {
      ...input,
      signals,
      settings,
      injectionConfig: runtimeConfig.injection,
      project,
      ancestorProjects,
      linkedWorkspaces,
      onlySharedScopes: attribution.isCatchAll,
      diagnostic: options.diagnostic === true
    },
    {
      store,
      embedder: createLocalEmbeddingClient(runtimeConfig),
      llm: createLocalLlmTransport(),
      clock: systemClock,
      sessionStore: createLocalSessionSuppressionStore(tableName, runtimeConfig.embeddings.dimensions),
      tokenUsage: createLocalTokenUsageRecorder(tableName),
      transcriptProvider: createLocalTranscriptProvider(input.transcriptPath),
      initStore: () => initLanceDB(runtimeConfig),
      closeStore: () => closeLanceDB(),
      closeOnTimeout: options.closeOnTimeout === true,
      contextPreamble: CONTEXT_PREAMBLE,
      formatProjectLabel: p => path.basename(p)
    }
  )
}

export async function handlePrePrompt(
  input: PrePromptInput,
  config: Config = DEFAULT_CONFIG,
  options: RetrievalOptions = {}
): Promise<RetrievalResult> {
  return retrieveContext({
    prompt: input.prompt,
    cwd: input.cwd,
    transcriptPath: input.transcript_path,
    sessionId: input.session_id
  }, config, {
    ...options,
    closeOnTimeout: options.closeOnTimeout ?? true
  })
}
