export const GEMINI_PATH = '/v1beta/models/gemini-3-pro:streamGenerateContent?alt=sse'
export const GEMINI_SESSION = '1c8b3c70-47fa-4f4d-8ec2-777d5721e6ae'
export const GEMINI_CWD = '/mnt/Programming/workbench'
export const GEMINI_PROJECT = 'repo:workbench'
export const GEMINI_COMPACTION_PROMPT =
  'You have been working on the task described above but have not yet completed\nit. Write a continuation summary for the next turn.'
export const GEMINI_COMMAND = 'cargo test --package widget-core'
export const GEMINI_ERROR = 'SQLITE_BUSY: database is locked during cargo test --package widget-core'
export const GEMINI_FAILURE_OUTPUT = `Output:\n${GEMINI_ERROR}\nCommand exited with code 1.\n`

export function geminiUser(text: string) {
  return {
    role: 'user',
    parts: [
      { text: `<USER_REQUEST>\n${text}\n</USER_REQUEST>` },
      { text: '<ADDITIONAL_METADATA>metadata text</ADDITIONAL_METADATA>' },
      { text: '<USER_SETTINGS_CHANGE>settings text</USER_SETTINGS_CHANGE>' }
    ]
  }
}

export function geminiCall(command = GEMINI_COMMAND, id?: string, name = 'run_command') {
  return { functionCall: { name, ...(id ? { id } : {}), args: { CommandLine: command } } }
}

export function geminiResult(output = GEMINI_FAILURE_OUTPUT, id?: string, name = 'run_command') {
  return { functionResponse: { name, ...(id ? { id } : {}), response: { output } } }
}

export function geminiBody(
  contents: Array<Record<string, unknown>>,
  { sessionId = GEMINI_SESSION, cwd = GEMINI_CWD } = {}
) {
  return {
    contents,
    systemInstruction: {
      parts: [{
        text: [
          '<user_information>',
          `Conversation ID: ${sessionId}`,
          ...(cwd ? [`Command Working Directory: ${cwd}`] : []),
          'Active Workspaces:',
          '- /mnt/Programming/fallback-repo',
          '- /mnt/Programming/second-workspace',
          '</user_information>'
        ].join('\n')
      }]
    },
    tools: [{ functionDeclarations: [{ name: 'run_command', parameters: { type: 'OBJECT' } }] }],
    generationConfig: { temperature: 1 }
  }
}
