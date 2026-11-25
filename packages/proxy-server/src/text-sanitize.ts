import { CONTEXT_PREAMBLE, SERVER_CONTEXT_PREAMBLE } from '@claude-memory/core'

export { SERVER_CONTEXT_PREAMBLE }

const MACHINE_AND_INJECTED_TAG_RE =
  /<(environment_context|turn_aborted|system-reminder|task-notification|local-command-[\w-]+|command-name|command-message|command-args|bash-input|bash-stdout|bash-stderr|bash-exit-code|prior-knowledge|known-pitfalls|known-failure-matches)\b[^>]*>[\s\S]*?<\/\1\s*>/gi

export function stripInjectedAndMachineText(raw: string): string {
  if (!raw) return ''
  let cleaned = raw.replace(MACHINE_AND_INJECTED_TAG_RE, '')
  if (cleaned.includes(CONTEXT_PREAMBLE)) {
    cleaned = cleaned.split(CONTEXT_PREAMBLE).join('')
  }
  if (cleaned.includes(SERVER_CONTEXT_PREAMBLE)) {
    cleaned = cleaned.split(SERVER_CONTEXT_PREAMBLE).join('')
  }
  return cleaned.trim()
}
