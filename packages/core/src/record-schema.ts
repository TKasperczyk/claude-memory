import { asTrimmedString, isPlainObject } from './parsing.js'
import type { MemoryRecord } from './types.js'

/**
 * Single source of truth for record type schemas.
 * Used by both extraction (JSON schema) and review (human-readable description).
 */

export interface ToolInputSchema {
  type: 'object'
  properties?: unknown | null
  required?: readonly string[] | string[]
  [k: string]: unknown
}

interface JsonSchema extends ToolInputSchema {
  properties: Record<string, unknown>
  required: string[]
}

interface RecordTypeDefinition {
  /** JSON Schema for this record type (used in extraction tool) */
  schema: JsonSchema
  /** Human-readable field summary (used in review prompt) */
  description: string
}

const COMMON_OPTIONAL_PROPERTIES = {
  scope: {
    type: 'string',
    enum: ['global', 'environment', 'project'],
    description: 'project = tied to a specific repo/app/service, including its local config/state paths, test commands, and deployments (default); environment = cross-project host/OS/shell/workstation/shared-infra facts valid regardless of which repo is open; global = third-party tool/library behavior true on any machine.'
  },
  project: {
    type: 'string',
    description: 'Only with scope=project: the slug from allowed_projects that this record belongs to, when that differs from the session\'s open project or the session has no open project. Omit when the record belongs to the open project. Never use a value outside allowed_projects.'
  },
  volatility: {
    type: 'string',
    enum: ['stable', 'evolving'],
    description: 'Durability class: stable = long-lived invariant/quirk/preference; evolving = active config/workflow.'
  },
  ttlDays: {
    type: 'integer',
    minimum: 1,
    maximum: 3650,
    description: 'Optional expiry horizon in days for time-bounded knowledge.'
  },
  supersedes: {
    type: 'string',
    description: 'Full UUID of a prior knowledge memory that this record supersedes/invalidates. Only set when this extraction corrects outdated information from an injected memory.'
  },
  entities: {
    type: 'array',
    items: { type: 'string' },
    maxItems: 8,
    description: 'Specific named entities anchoring this knowledge: file paths, hostnames/servers, service names, CLI tools, project/repo names. Lowercase, verbatim from the text where possible, max 8. Never generic terms like "git", "server", or "config".'
  }
} as const

const SOURCE_EXCERPT_PROPERTY = {
  sourceExcerpt: {
    type: 'string',
    description: 'Verbatim quote from transcript that supports this extraction (required for verification)'
  }
} as const

export const RECORD_TYPE_DEFINITIONS: Record<string, RecordTypeDefinition> = {
  command: {
    schema: {
      type: 'object',
      additionalProperties: false,
      required: ['type', 'command', 'exitCode', 'context', 'outcome', 'sourceExcerpt'],
      properties: {
        type: { const: 'command' },
        command: { type: 'string' },
        exitCode: { type: 'number' },
        truncatedOutput: { type: 'string' },
        outcome: { type: 'string', enum: ['success', 'failure', 'partial'] },
        resolution: { type: 'string' },
        ...COMMON_OPTIONAL_PROPERTIES,
        ...SOURCE_EXCERPT_PROPERTY,
        context: {
          type: 'object',
          additionalProperties: false,
          required: ['intent'],
          properties: {
            cwd: { type: 'string', description: 'Working directory path' },
            intent: { type: 'string' }
          }
        }
      }
    },
    description: '{ command, exitCode, outcome, sourceExcerpt, truncatedOutput?, resolution?, context }'
  },

  error: {
    schema: {
      type: 'object',
      additionalProperties: false,
      required: ['type', 'errorText', 'errorType', 'resolution', 'sourceExcerpt'],
      properties: {
        type: { const: 'error' },
        errorText: { type: 'string' },
        errorType: { type: 'string' },
        cause: { type: 'string' },
        resolution: { type: 'string' },
        ...COMMON_OPTIONAL_PROPERTIES,
        ...SOURCE_EXCERPT_PROPERTY,
        context: {
          type: 'object',
          additionalProperties: false,
          properties: {
            file: { type: 'string' },
            tool: { type: 'string' }
          }
        }
      }
    },
    description: '{ errorText, errorType, resolution, sourceExcerpt, cause?, context? }'
  },

  discovery: {
    schema: {
      type: 'object',
      additionalProperties: false,
      required: ['type', 'what', 'where', 'evidence', 'confidence', 'sourceExcerpt'],
      properties: {
        type: { const: 'discovery' },
        what: {
          type: 'string',
          description: 'One atomic, settled finding. Omit tentative "planned fix", "next step", "work in progress", or "cause not established" clauses.'
        },
        where: { type: 'string' },
        evidence: { type: 'string' },
        confidence: { type: 'string', enum: ['verified', 'inferred', 'tentative'] },
        ...COMMON_OPTIONAL_PROPERTIES,
        ...SOURCE_EXCERPT_PROPERTY
      }
    },
    description: '{ what, where, evidence, confidence, sourceExcerpt }'
  },

  procedure: {
    schema: {
      type: 'object',
      additionalProperties: false,
      required: ['type', 'name', 'steps', 'sourceExcerpt'],
      properties: {
        type: { const: 'procedure' },
        name: { type: 'string' },
        steps: { type: 'array', items: { type: 'string' } },
        prerequisites: { type: 'array', items: { type: 'string' } },
        verification: { type: 'string' },
        ...COMMON_OPTIONAL_PROPERTIES,
        ...SOURCE_EXCERPT_PROPERTY
      }
    },
    description: '{ name, steps[], sourceExcerpt, prerequisites?, verification? }'
  },

  warning: {
    schema: {
      type: 'object',
      additionalProperties: false,
      required: ['type', 'avoid', 'useInstead', 'reason', 'severity', 'sourceExcerpt'],
      properties: {
        type: { const: 'warning' },
        avoid: { type: 'string', description: 'The anti-pattern or approach to avoid' },
        useInstead: { type: 'string', description: 'The recommended alternative' },
        reason: { type: 'string', description: 'Why the avoided approach fails' },
        severity: {
          type: 'string',
          enum: ['caution', 'warning', 'critical'],
          description: 'caution = minor pitfall; warning = will fail or waste real time; critical = ONLY data loss, security exposure, or destructive damage (never preferences/speed tiers).'
        },
        ...COMMON_OPTIONAL_PROPERTIES,
        ...SOURCE_EXCERPT_PROPERTY
      }
    },
    description: '{ avoid, useInstead, reason, severity, sourceExcerpt }'
  }
}

export const HISTORY_PREVIEW_SCHEMA = {
  type: 'object',
  additionalProperties: false,
  required: ['topic', 'detail'],
  description: 'Display copy for this record alone. Use plain language in the language of the record. No markdown, paths, IDs, logs or personal information. Keep full technical detail in the original fields.',
  properties: {
    topic: { type: 'string', maxLength: 40, description: 'Name the subject in 2-4 everyday words, e.g. "Mail search" or "Accented filenames". Use sentence case. No category prefix.' },
    detail: { type: 'string', maxLength: 96, description: 'Give one useful fact or action in a short sentence, ideally under 70 characters. Preserve uncertainty. Skip jargon and avoid repeating the topic.' }
  }
} as const

export function asHistoryPreview(value: unknown): MemoryRecord['historyPreview'] {
  if (!isPlainObject(value)) return
  const topic = asTrimmedString(value.topic)?.replace(/\s+/g, ' ')
  const detail = asTrimmedString(value.detail)?.replace(/\s+/g, ' ')
  const limits = HISTORY_PREVIEW_SCHEMA.properties
  if (!topic || !detail || topic === detail
    || topic.length > limits.topic.maxLength || detail.length > limits.detail.maxLength) return
  return { topic, detail }
}

export function getRecordSchemaOneOf(includeHistoryPreview = false): JsonSchema[] {
  return Object.values(RECORD_TYPE_DEFINITIONS).map(({ schema }) => includeHistoryPreview ? {
    ...schema,
    required: [...schema.required, 'historyPreview'],
    properties: { ...schema.properties, historyPreview: HISTORY_PREVIEW_SCHEMA }
  } : schema)
}

export function getSchemaDescription(): string {
  return Object.entries(RECORD_TYPE_DEFINITIONS)
    .map(([type, def]) => `- ${type}: ${def.description}`)
    .join('\n')
}
