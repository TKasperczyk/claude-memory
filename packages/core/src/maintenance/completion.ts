import type { LlmCompletionResponse } from '../ports.js'

export class MaintenanceRefusal extends Error {}

export function validateMaintenanceCompletion<Input, Verdict>(
  response: LlmCompletionResponse,
  context: { operation: string; model: string; records: readonly { id: string }[] },
  output: Input | undefined,
  parse: (output: Input) => Verdict | null,
  expectedOutput = 'tool call'
): Verdict {
  const { operation, model, records } = context
  const { stopReason } = response
  const members = records.map(record => record.id).join(', ')
  const target = `${operation} (model=${model}, members=${members})`
  if (stopReason === 'refusal') {
    throw new MaintenanceRefusal(`${target}: model refused`)
  }

  const status = `stopReason=${stopReason ?? 'unknown'}`
  if (stopReason === 'max_tokens') {
    throw new Error(`${target}: truncated completion (${status})`)
  }
  if (output === undefined || output === null || (typeof output === 'string' && !output.trim())) {
    throw new Error(`${target}: missing ${expectedOutput} (${status})`)
  }

  const verdict = parse(output)
  if (verdict === null) {
    throw new Error(`${target}: invalid or incomplete ${expectedOutput} (${status})`)
  }
  return verdict
}
