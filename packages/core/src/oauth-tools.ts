/**
 * Anthropic OAuth tool-name capitalization & reversal helpers.
 *
 * Anthropic's OAuth validation (`/v1/messages?beta=true`) requires tool names to either:
 * - Start with an uppercase letter (PascalCase or Capital_snake)
 * - Have the `mcp__` prefix
 *
 * These pure helpers transform lowercase tool names outbound and restore the
 * original names in JSON and SSE responses.
 */

export function transformToolNameForOAuth(name: string): string {
  if (!name) return name
  if (name.startsWith('mcp__')) return name
  if (name.charAt(0) === name.charAt(0).toUpperCase() && /[A-Z]/.test(name.charAt(0))) {
    return name
  }
  return name.charAt(0).toUpperCase() + name.slice(1)
}

export function reverseToolNameTransform(name: string): string {
  if (!name) return name
  if (name.startsWith('mcp__')) return name
  return name.charAt(0).toLowerCase() + name.slice(1)
}

export function reverseToolNameForRequest(
  name: string,
  renamedTools: ReadonlyMap<string, string>,
  trackedRequestTools: boolean
): string {
  const mapped = renamedTools.get(name)
  if (mapped !== undefined) return mapped
  if (trackedRequestTools) return name
  return reverseToolNameTransform(name)
}

export function transformOutboundOAuthToolsBody(
  parsed: Record<string, unknown>,
  renamedTools: Map<string, string>
): { modified: boolean; trackedRequestTools: boolean } {
  let modified = false
  let trackedRequestTools = false

  const mapOutboundToolName = (originalName: string): string => {
    const transformed = transformToolNameForOAuth(originalName)
    if (transformed !== originalName) {
      renamedTools.set(transformed, originalName)
    }
    return transformed
  }

  if (parsed.tools && Array.isArray(parsed.tools)) {
    trackedRequestTools = true
    parsed.tools = (parsed.tools as Array<{ name?: string }>).map(tool => {
      if (tool.name) {
        const transformed = mapOutboundToolName(tool.name)
        if (transformed !== tool.name) modified = true
        return { ...tool, name: transformed }
      }
      return tool
    })
  }

  const toolChoice = parsed.tool_choice as { name?: string } | undefined
  if (toolChoice?.name) {
    const transformed = mapOutboundToolName(toolChoice.name)
    if (transformed !== toolChoice.name) {
      parsed.tool_choice = { ...toolChoice, name: transformed }
      modified = true
    }
  }

  if (Array.isArray(parsed.messages)) {
    parsed.messages = (parsed.messages as Array<{ role?: string; content?: unknown }>).map(message => {
      if (!message || !Array.isArray(message.content)) return message
      let messageModified = false
      const nextContent = message.content.map(block => {
        if (
          block
          && typeof block === 'object'
          && (block as { type?: unknown }).type === 'tool_use'
          && typeof (block as { name?: unknown }).name === 'string'
        ) {
          const originalName = (block as { name: string }).name
          const transformed = mapOutboundToolName(originalName)
          if (transformed !== originalName) {
            messageModified = true
            modified = true
            return { ...(block as Record<string, unknown>), name: transformed }
          }
        }
        return block
      })
      return messageModified ? { ...message, content: nextContent } : message
    })
  }

  return { modified, trackedRequestTools }
}

export function mutateToolUseNames(
  value: unknown,
  renamedTools: ReadonlyMap<string, string>,
  trackedRequestTools: boolean
): boolean {
  if (!value || typeof value !== 'object') return false
  let changed = false

  if (Array.isArray(value)) {
    for (const entry of value) {
      if (mutateToolUseNames(entry, renamedTools, trackedRequestTools)) changed = true
    }
    return changed
  }

  const record = value as Record<string, unknown>
  if (record.type === 'tool_use' && typeof record.name === 'string') {
    const original = reverseToolNameForRequest(record.name, renamedTools, trackedRequestTools)
    if (original !== record.name) {
      record.name = original
      changed = true
    }
  }

  for (const key of Object.keys(record)) {
    if (mutateToolUseNames(record[key], renamedTools, trackedRequestTools)) changed = true
  }

  return changed
}

export function transformSseEventToolNames(
  event: string,
  renamedTools: ReadonlyMap<string, string>,
  trackedRequestTools: boolean
): string {
  if (!event.includes('data:')) return event
  const lines = event.split('\n')
  const transformed = lines.map(line => {
    if (!line.startsWith('data:')) return line
    const prefixMatch = line.match(/^data:\s*/)
    const prefix = prefixMatch ? prefixMatch[0] : 'data: '
    const data = line.slice(prefix.length)
    if (!data || data === '[DONE]') return line
    try {
      const parsed = JSON.parse(data) as unknown
      if (mutateToolUseNames(parsed, renamedTools, trackedRequestTools)) {
        return `${prefix}${JSON.stringify(parsed)}`
      }
      return line
    } catch {
      return line
    }
  })
  return transformed.join('\n')
}
