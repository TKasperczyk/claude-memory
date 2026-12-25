import { createHash } from 'node:crypto'
import { prepareTeamDocumentText, redactSecrets } from '@claude-memory/core'

export type DocumentFormat = 'html' | 'markdown' | 'text'
export type DocumentFormatInput = DocumentFormat | 'auto'

export interface NormalizedDocument {
  title?: string
  format: DocumentFormat
  cleanedText: string
  contentHash: string
}

interface HtmlNode {
  tag: string
  className: string
  id: string | null
  href: string | null
  macro: string | null
  children: Array<HtmlNode | string>
}

const EXCLUDED = [
  'script', 'style', 'noscript', 'svg', 'nav', 'footer', 'aside', 'template', '[hidden]',
  '#navigation', '.ia-splitter-left', '#likes-and-labels-container', '#comments-section',
  '.page-metadata', '#breadcrumbs', '.aui-header', '#footer', '.confluence-information-macro-icon'
].join(', ')
const HIDDEN_INLINE_STYLE = /(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*hidden)\b/i
const HTML_PROLOG = /^(?:\s*(?:<!--[\s\S]*?-->|<\?xml\b[\s\S]*?\?>))+/i
const VOID_TAGS = new Set('area base br col embed hr img input link meta param source track wbr'.split(' '))
const ENTITY_VALUES: Record<string, string> = {
  amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: '\u00a0', Tab: '\t', NewLine: '\n',
  ensp: '\u2002', emsp: '\u2003', ndash: '\u2013', mdash: '\u2014',
  lsquo: '\u2018', rsquo: '\u2019', ldquo: '\u201c', rdquo: '\u201d',
  hellip: '\u2026', bull: '\u2022', middot: '\u00b7', copy: '\u00a9',
  reg: '\u00ae', trade: '\u2122', laquo: '\u00ab', raquo: '\u00bb',
  times: '\u00d7', minus: '\u2212', rarr: '\u2192', larr: '\u2190'
}

function decodeEntities(value: string): string {
  return value.replace(/&(#(?:x[0-9a-f]+|[0-9]+)|[a-z][a-z0-9]*);/gi, (original, entity: string) => {
    if (!entity.startsWith('#')) return Object.hasOwn(ENTITY_VALUES, entity) ? ENTITY_VALUES[entity]! : original
    const hex = entity[1]?.toLowerCase() === 'x'
    const code = Number.parseInt(entity.slice(hex ? 2 : 1), hex ? 16 : 10)
    return code === 0 || code > 0x10ffff || (code >= 0xd800 && code <= 0xdfff)
      ? '\ufffd'
      : String.fromCodePoint(code)
  })
}

function hasClass(node: HtmlNode, name: string): boolean {
  return node.className.split(/\s+/).includes(name)
}

function findNode(node: HtmlNode, predicate: (node: HtmlNode) => boolean): HtmlNode | undefined {
  if (predicate(node)) return node
  for (const child of node.children) {
    if (typeof child === 'string') continue
    const match = findNode(child, predicate)
    if (match) return match
  }
}

function textContent(node: HtmlNode): string {
  return node.children.map(child => typeof child === 'string'
    ? decodeEntities(child)
    : child.tag === 'br' ? '\n' : textContent(child)).join('')
}

function inlineText(value: string): string {
  return value.replace(/[\s\u00a0]+/g, ' ').trim()
}

function codeDelimiter(text: string, minimum: number): string {
  const ticks = text.match(/`+/g) ?? []
  return '`'.repeat(ticks.reduce((length, run) => Math.max(length, run.length + 1), minimum))
}

function childElements(node: HtmlNode): HtmlNode[] {
  return node.children.filter((child): child is HtmlNode => typeof child !== 'string')
}

function renderTable(node: HtmlNode): string {
  const rows = childElements(node).flatMap(child =>
    child.tag === 'tr' ? [child]
      : ['thead', 'tbody', 'tfoot'].includes(child.tag) ? childElements(child).filter(row => row.tag === 'tr') : []
  ).map(row => childElements(row).filter(cell => cell.tag === 'td' || cell.tag === 'th')
    .map(cell => renderChildren(cell).trim().replace(/\|/g, '\\|').replace(/\n+/g, '<br>')))
    .filter(row => row.length)
  if (!rows.length) return ''
  const width = rows.reduce((max, row) => Math.max(max, row.length), 0)
  const pipeRow = (cells: string[]): string => '| ' + Array.from({ length: width }, (_, index) => cells[index] ?? '').join(' | ') + ' |'
  return ['\n', pipeRow(rows[0]!), pipeRow(Array<string>(width).fill('---')), ...rows.slice(1).map(pipeRow), '\n'].join('\n')
}

function panelLabel(node: HtmlNode): string | undefined {
  const panelTypes = ['warning', 'note', 'info', 'tip', 'success', 'error']
  return panelTypes.find(type => node.macro === type || hasClass(node, `confluence-information-macro-${type}`)
    || hasClass(node, `aui-message-${type}`))
    ?? (hasClass(node, 'confluence-information-macro') ? 'info' : undefined)
}

function renderChildren(node: HtmlNode): string {
  return node.children.map(child => typeof child === 'string'
    ? decodeEntities(child).replace(/\s+/g, ' ')
    : render(child)
  ).join('')
}

function render(node: HtmlNode): string {
  if (node.tag === 'head') return ''
  if (node.tag === 'pre') {
    const code = textContent(node).replace(/\r\n?/g, '\n')
    const delimiter = codeDelimiter(code, 3)
    return `\n\n${delimiter}\n${code}${code.endsWith('\n') ? '' : '\n'}${delimiter}\n\n`
  }
  if (node.tag === 'code') {
    const code = textContent(node)
    const delimiter = codeDelimiter(code, 1)
    const pad = /^[ `]|[ `]$/.test(code) ? ' ' : ''
    return `${delimiter}${pad}${code}${pad}${delimiter}`
  }
  if (node.tag === 'table') return renderTable(node)
  if (node.tag === 'br') return '\n'
  if (node.tag === 'hr') return '\n\n---\n\n'

  const content = renderChildren(node)
  if (/^h[1-6]$/.test(node.tag)) return `\n\n${'#'.repeat(Number(node.tag[1]))} ${inlineText(content)}\n\n`
  if (node.tag === 'a') {
    const href = node.href ? decodeEntities(node.href).trim() : undefined
    if (!href || /^javascript:/i.test(href.replace(/[\u0000-\u0020]/g, ''))) return content
    return `[${inlineText(content) || href}](<${href.replace(/[<>\n\r]/g, encodeURIComponent)}>)`
  }
  if (node.tag === 'ol' || node.tag === 'ul') {
    const items = childElements(node).filter(child => child.tag === 'li')
    return '\n\n' + items.map((item, index) => {
      const prefix = node.tag === 'ol' ? `${index + 1}. ` : '- '
      return prefix + renderChildren(item).trim().replace(/\n/g, '\n' + ' '.repeat(prefix.length))
    }).join('\n') + '\n\n'
  }
  const panel = panelLabel(node)
  if (panel) return `\n\n**${panel.toUpperCase()}**\n\n${content.trim()}\n\n`
  if (node.tag === 'blockquote') return '\n\n' + content.trim().split('\n').map(line => '> ' + line).join('\n') + '\n\n'
  return ['p', 'div', 'section', 'header', 'li', 'summary'].includes(node.tag)
    ? `\n\n${content.trim()}\n\n`
    : content
}

function compactMarkdown(markdown: string): string {
  const lines: string[] = []
  let fence: string | undefined
  for (const raw of markdown.split('\n')) {
    if (fence) {
      lines.push(raw)
      if (raw.trim() === fence) fence = undefined
      continue
    }
    const line = raw.trimEnd()
    if (!line && (!lines.length || !lines[lines.length - 1])) continue
    lines.push(line)
    fence = /^\s*(`{3,})\s*$/.exec(line)?.[1]
  }
  return lines.join('\n').trimEnd()
}

const TABLE_SECTIONS = ['thead', 'tbody', 'tfoot']
const CLOSE_TABLE_SECTION = { tags: TABLE_SECTIONS, boundary: ['table'] }
const IMPLICIT_CLOSE: Record<string, { tags: string[]; boundary: string[] }> = {
  li: { tags: ['li'], boundary: ['ol', 'ul'] },
  thead: CLOSE_TABLE_SECTION,
  tbody: CLOSE_TABLE_SECTION,
  tfoot: CLOSE_TABLE_SECTION,
  tr: { tags: ['tr'], boundary: ['table'] },
  td: { tags: ['td', 'th'], boundary: ['tr', 'table'] },
  th: { tags: ['td', 'th'], boundary: ['tr', 'table'] }
}

function closeImplicitElements(stack: HtmlNode[], tag: string): void {
  if (!Object.hasOwn(IMPLICIT_CLOSE, tag)) return
  const { tags, boundary } = IMPLICIT_CLOSE[tag]!
  for (let index = stack.length - 1; index > 0; index--) {
    const activeTag = stack[index]!.tag
    if (boundary.includes(activeTag)) return
    if (tags.includes(activeTag)) {
      stack.length = index
      return
    }
  }
}

async function normalizeHtml(html: string): Promise<{ text: string; title?: string }> {
  const root: HtmlNode = { tag: '', className: '', id: null, href: null, macro: null, children: [] }
  const stack = [root]
  let pendingText = ''
  const cleaned = new HTMLRewriter()
    .on(EXCLUDED, { element: element => { element.remove() } })
    .on('[aria-hidden], [style]', {
      element(element) {
        const hidden = decodeEntities(element.getAttribute('aria-hidden') ?? '').trim().toLowerCase()
        const style = decodeEntities(element.getAttribute('style') ?? '')
        if (hidden === 'true' || HIDDEN_INLINE_STYLE.test(style)) element.remove()
      }
    })
    .transform(new Response(html))
  const rewriter = new HTMLRewriter()
    .on('*', {
      element(element) {
        if (element.removed) return
        const tag = element.tagName.toLowerCase()
        closeImplicitElements(stack, tag)
        const node: HtmlNode = {
          tag,
          className: element.getAttribute('class') ?? '',
          id: element.getAttribute('id'),
          href: element.getAttribute('href'),
          macro: element.getAttribute('data-macro-name') ?? element.getAttribute('data-panel-type'),
          children: []
        }
        stack[stack.length - 1]!.children.push(node)
        if (!element.selfClosing && !VOID_TAGS.has(tag)) {
          stack.push(node)
          element.onEndTag(() => {
            const index = stack.lastIndexOf(node)
            if (index > 0) stack.length = index
          })
        }
      }
    })
    .onDocument({
      text(text) {
        pendingText += text.text
        if (text.lastInTextNode) {
          if (pendingText) stack[stack.length - 1]!.children.push(pendingText)
          pendingText = ''
        }
      }
    })
  // Consuming the transformed response runs the handlers.
  await rewriter.transform(cleaned).arrayBuffer()
  const content = findNode(root, node => node.id === 'main-content')
    ?? findNode(root, node => hasClass(node, 'wiki-content'))
    ?? findNode(root, node => node.tag === 'article' || node.tag === 'main')
  const main = content ?? findNode(root, node => node.tag === 'body') ?? root
  if (!content) {
    main.children = main.children.filter(child => typeof child === 'string' || child.tag !== 'header')
  }
  const titleNode = findNode(root, node => node.tag === 'title')
  const heading = findNode(main, node => node.tag === 'h1')
  const title = (titleNode && inlineText(textContent(titleNode))) || (heading && inlineText(textContent(heading)))
  return { text: compactMarkdown(renderChildren(main)), title }
}

function detectFormat(content: string, filename?: string): DocumentFormat {
  if (/\.html?$/i.test(filename ?? '') || /^\s*(?:<!doctype\s+html|<(?:html|head|body|article|main|div|section|h[1-6]|p|pre|table|nav|ol|ul)\b)/i.test(content.replace(HTML_PROLOG, ''))) return 'html'
  if (/\.(?:md|markdown)$/i.test(filename ?? '') || /^(?:#{1,6}\s|```|~~~|[-*+]\s)/m.test(content)) return 'markdown'
  return 'text'
}

export async function normalizeDocument(input: {
  content: string
  filename?: string
  title?: string
  format?: DocumentFormatInput
  secrets?: readonly (string | undefined)[]
}): Promise<NormalizedDocument> {
  const format = !input.format || input.format === 'auto' ? detectFormat(input.content, input.filename) : input.format
  const document = format === 'html' ? await normalizeHtml(input.content) : { text: input.content, title: undefined }
  const normalizedText = document.text.replace(/\r\n?/g, '\n').trimEnd().replace(/^(?:[ \t]*\n)+/, '')
  const title = input.title?.trim() || document.title || /^#\s+(.+?)\s*#*\s*$/m.exec(normalizedText)?.[1]
  const cleanedText = prepareTeamDocumentText(normalizedText, input.secrets)
  return { title: title && redactSecrets(title, input.secrets), format, cleanedText, contentHash: createHash('sha256').update(cleanedText).digest('hex') }
}
