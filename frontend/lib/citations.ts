/**
 * Citation markers in answers. Models are asked for [1] and [1][2], but also
 * write [1-3], [1, 2] and, in the case of GPT-OSS, 【1†L31-L38】.
 */

const ID_LIST = String.raw`\d{1,2}(?:\s*[-–—,;]\s*\d{1,2})*`
const MARKER = new RegExp(String.raw`\[\^?(${ID_LIST})(?:†[^\]\n]*)?\]|【(${ID_LIST})(?:†[^】\n]*)?】`, 'g')

/** "1-3, 5" -> [1, 2, 3, 5] */
function expandIds(list: string): number[] {
  const ids: number[] = []
  for (const part of list.split(/[,;]/)) {
    const [first, last = first] = part.split(/[-–—]/).map((n) => Number(n.trim()))
    for (let id = first; id <= last; id++) if (!ids.includes(id)) ids.push(id)
  }
  return ids
}

export type AnswerPart = { type: 'text'; text: string } | { type: 'citation'; ids: number[] }

/** Split text at its citation markers. Markers that match no source stay as text. */
export function splitCitations(text: string, sourceIds: ReadonlySet<number>): AnswerPart[] {
  const parts: AnswerPart[] = []
  let end = 0
  for (const match of text.matchAll(MARKER)) {
    const ids = expandIds(match[1] ?? match[2]).filter((id) => sourceIds.has(id))
    if (!ids.length) continue
    if (match.index > end) parts.push({ type: 'text', text: text.slice(end, match.index) })
    parts.push({ type: 'citation', ids })
    end = match.index + match[0].length
  }
  if (end < text.length) parts.push({ type: 'text', text: text.slice(end) })
  return parts
}

/** The statement a marker belongs to: the sentence that ends where the marker stands. */
export function claimBefore(text: string): string {
  const trimmed = text.replace(/[\s.!?:;,]+$/, '')
  // A full stop only ends a sentence before a space, so "18.6" and "p.m" stay whole.
  const start = Math.max(...['. ', '! ', '? ', '\n'].map((stop) => trimmed.lastIndexOf(stop)))
  return trimmed.slice(start + 1).trim()
}

// The few parts of a Markdown tree the plugin needs.
interface Node {
  type: string
  value?: string
  url?: string
  children?: Node[]
  data?: { hProperties: Record<string, string> }
}

// Each of these is read as one statement; a table row makes sense only as a whole.
const BLOCKS = new Set(['paragraph', 'heading', 'tableRow'])
const SKIPPED = new Set(['link', 'linkReference', 'code', 'inlineCode', 'html'])

/** Remark plugin that turns markers into links carrying dataCite and dataClaim. */
export function remarkCitations({ sourceIds }: { sourceIds: ReadonlySet<number> }) {
  return (tree: unknown) => {
    // What the current block says so far, without markers, and where the last marker stood.
    let said = ''
    let cited = 0
    const claim = () => {
      // "Sales rose [1], and costs fell [2]" makes two claims; "Sales rose [1][2]" makes one.
      const since = claimBefore(said.slice(cited))
      cited = said.length
      return since.split(/\s+/).length >= 3 ? since : claimBefore(said)
    }
    const visit = (node: Node, row: string | null, sides?: string[]) => {
      if (!node.children) return
      const next: Node[] = []
      let cell = 0
      for (const child of node.children) {
        if (child.type === 'text' && child.value) {
          for (const part of splitCitations(child.value, sourceIds)) {
            if (part.type === 'text') {
              said += part.text
              next.push({ type: 'text', value: part.text })
              continue
            }
            const statement = row ?? claim()
            for (const id of part.ids) {
              next.push({
                type: 'link',
                url: `#source-${id}`,
                children: [{ type: 'text', value: String(id) }],
                data: { hProperties: { dataCite: String(id), dataClaim: statement } },
              })
            }
          }
          continue
        }
        if (SKIPPED.has(child.type)) said += plainText(child)
        else if (child.type === 'break') said += '\n'
        else {
          if (BLOCKS.has(child.type)) {
            said = ''
            cited = 0
          }
          if (child.type === 'tableRow') visit(child, withoutMarkers(plainText(child), sourceIds), sidesOf(child, sourceIds))
          else visit(child, sides?.[cell++] ?? row)
        }
        next.push(child)
      }
      node.children = next
    }
    visit(tree as Node, null)
  }
}

/**
 * In a row that compares sources ("Rent | 845 € [1] | 910 € [2]"), each cell cites its
 * own source, so its claim is the row's label and that cell. Undefined for other rows.
 */
function sidesOf(row: Node, sourceIds: ReadonlySet<number>): string[] | undefined {
  const cells = (row.children ?? []).map(plainText)
  const cited = cells.filter((cell) => splitCitations(cell, sourceIds).some((part) => part.type === 'citation'))
  if (cited.length < 2) return undefined
  const [label, ...values] = cells.map((cell) => withoutMarkers(cell, sourceIds))
  return [label, ...values.map((value) => `${label} ${value}`)]
}

function plainText(node: Node): string {
  if (node.value) return node.value
  return (node.children ?? []).map(plainText).join(node.type === 'tableRow' ? ' ' : '')
}

const withoutMarkers = (text: string, sourceIds: ReadonlySet<number>) =>
  splitCitations(text, sourceIds)
    .map((part) => (part.type === 'text' ? part.text : ''))
    .join('')
    .trim()
