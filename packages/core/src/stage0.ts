export const TASK_NOTIFICATION_PREFIX = '<task-notification>'

export const TRAILING_BOOKKEEPING_TYPES = new Set([
  'queue-operation',
  'progress',
  'last-prompt',
  'ai-title',
  'mode',
  'permission-mode',
  'atis-latch',
  'file-history-snapshot',
  'file-history-delta',
  'tools-used'
])

const IMAGE_ONLY_PROMPT_REGEX = /^\[Image #\d+\](?:\s*\[Image #\d+\])*$/i
const BARE_SLASH_COMMAND_REGEX = /^\/[a-zA-Z0-9_-]+$/

const TRIVIAL_PHRASES = new Set([
  'y', 'yes', 'yeah', 'yep', 'yup', 'ya', 'aye',
  'n', 'no', 'nope', 'nah',
  'k', 'kk', 'ok', 'okay', 'alright', 'all right', 'sure', 'fine',
  'good', 'great', 'nice', 'cool', 'perfect', 'awesome', 'sweet', 'lgtm',
  'thanks', 'thank you', 'thx', 'ty', 'cheers',
  'hi', 'hello', 'hey', 'ping',
  'continue', 'go', 'go on', 'go ahead', 'proceed', 'do it', 'please do',
  'yes please', 'ok go ahead', 'okay go ahead', 'yeah go ahead', 'yes go ahead',
  'k go ahead', 'sure go ahead', 'alright go ahead',
  'ok do it', 'okay do it', 'yeah do it', 'yes do it', 'sure do it',
  'sounds good', 'looks good', 'looks good to me', 'makes sense',
  'sounds good go ahead', 'looks good go ahead', 'go for it', 'ship it',
  'done', 'ok done', 'cancel', 'stop', 'wait', 'nevermind', 'never mind'
])

const TRIVIAL_FILLER_WORDS = new Set([
  'y', 'yes', 'yeah', 'yep', 'yup', 'ok', 'okay', 'k', 'kk', 'alright', 'sure',
  'fine', 'good', 'great', 'nice', 'cool', 'perfect', 'awesome', 'lgtm',
  'sounds', 'looks', 'i', 'agree', 'with', 'you', 'go', 'ahead', 'please',
  'do', 'it', 'proceed', 'continue', 'thanks', 'thank', 'thx', 'ty', 'but',
  'just', 'that', 'this', 'one', 'final', 'for', 'now', 'done', 'all', 'right',
  'no', 'nope', 'nah', 'and', 'then', 'lets', "let's", 'on', 'both', 'them'
])

/**
 * Stage-0 deterministic gate: skip embeddings, DB search, and LLM calls for
 * non-technical conversational fillers, image-only placeholders, and bare
 * slash commands that carry no retrieval intent.
 */
export function isTrivialPrompt(prompt: string): boolean {
  const trimmed = prompt.trim()
  if (!trimmed) return true
  if (IMAGE_ONLY_PROMPT_REGEX.test(trimmed)) return true
  if (BARE_SLASH_COMMAND_REGEX.test(trimmed)) return true

  // Never skip prompts containing code, paths, URLs, flags, or explicit questions.
  if (/[`\\/?]|--[a-z0-9]|https?:\/\/|\.[a-z0-9]{1,5}\b/i.test(trimmed)) return false

  const normalized = trimmed
    .toLowerCase()
    .replace(/[!.,;:'"()\[\]]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
  if (!normalized) return true
  if (TRIVIAL_PHRASES.has(normalized)) return true

  const words = normalized.split(' ')
  if (words.length <= 8 && words.every(word => TRIVIAL_FILLER_WORDS.has(word))) {
    return true
  }
  if (
    words.length <= 6
    && words.every(word => TRIVIAL_FILLER_WORDS.has(word) || /^(?:\d+|option|number|choice)$/.test(word))
  ) {
    return true
  }

  return false
}

export type TaskNotificationTranscriptEntry = {
  type?: unknown
  isSidechain?: unknown
  isMeta?: unknown
  origin?: { kind?: unknown }
  promptSource?: unknown
  message?: {
    role?: unknown
    content?: unknown
  }
  attachment?: {
    type?: unknown
    prompt?: unknown
    commandMode?: unknown
    humanTurn?: unknown
    origin?: { kind?: unknown }
  }
}

export function isProvenTaskNotificationUserEntry(
  entry: TaskNotificationTranscriptEntry,
  prompt: string
): boolean {
  return entry.type === 'user'
    && entry.message?.role === 'user'
    && entry.isSidechain !== true
    && entry.isMeta !== true
    && entry.origin?.kind === 'task-notification'
    && entry.promptSource === 'system'
    && typeof entry.message.content === 'string'
    && entry.message.content === prompt
}

export function isProvenTaskNotificationQueuedAttachment(
  entry: TaskNotificationTranscriptEntry,
  prompt: string
): boolean {
  return entry.type === 'attachment'
    && entry.isSidechain !== true
    && entry.isMeta !== true
    && entry.attachment?.type === 'queued_command'
    && entry.attachment?.commandMode === 'task-notification'
    && entry.attachment?.origin?.kind === 'task-notification'
    && entry.attachment?.humanTurn !== true
    && typeof entry.attachment?.prompt === 'string'
    && entry.attachment.prompt === prompt
}

export function isTrailingBookkeepingEntry(entry: TaskNotificationTranscriptEntry): boolean {
  if (typeof entry.type !== 'string') return false
  if (TRAILING_BOOKKEEPING_TYPES.has(entry.type)) return true
  if (entry.type === 'attachment' && entry.attachment?.type !== 'queued_command') {
    return true
  }
  return false
}
