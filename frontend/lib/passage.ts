/**
 * Finds a cited passage in the text of a PDF page.
 *
 * The passage comes from the parser as Markdown, and the page text from the
 * PDF itself, so spacing, hyphenation, ligatures and symbols differ. Both are
 * reduced to plain letters and digits before they're compared.
 */

export interface Range {
  start: number
  /** Exclusive. */
  end: number
}

interface Folded {
  text: string
  /** Position in the original string of each folded character. */
  at: number[]
}

function fold(text: string): Folded {
  let out = ''
  const at: number[] = []
  let index = 0
  for (const char of text) {
    // NFKD splits ligatures and accents ("ﬁ" -> "fi", "é" -> "e" + accent).
    for (const c of char.normalize('NFKD').toLowerCase()) {
      if (!/[\p{L}\p{N}]/u.test(c)) continue
      out += c
      for (let i = 0; i < c.length; i++) at.push(index)
    }
    index += char.length
  }
  return { text: out, at }
}

function stripMarkdown(text: string): string {
  return text
    .replace(/<[^>\n]+>/g, ' ')
    .replace(/!?\[([^\]\n]*)\]\([^)\n]*\)/g, '$1')
    .replace(/^[ \t]*(?:#{1,6}|>|[-*+]|\|?[ \t:|-]*-{3,}[ \t:|-]*$)/gm, '')
}

/** Put sentences back together that the parser broke at the end of a printed line. */
function joinWrappedLines(text: string): string {
  const lines: string[] = []
  for (const line of text.split('\n')) {
    const last = lines[lines.length - 1] ?? ''
    // Short lines are usually headings or form fields, which stand on their own.
    const wrapped = last.length > 40 && !/[.!?:|]["”)]?\s*$/.test(last) && /^\s*[\p{L}\p{N}$€£("“]/u.test(line)
    if (wrapped && !/^\s*\d+[.)]\s/.test(line)) lines[lines.length - 1] = `${last.trimEnd()} ${line.trimStart()}`
    else lines.push(line)
  }
  return lines.join('\n')
}

/** Lines, and the sentences inside long lines. */
export function splitPassage(passage: string): string[] {
  // Joined before Markdown is removed, while list items and headings can still be told apart.
  return stripMarkdown(joinWrappedLines(passage))
    .split('\n')
    .flatMap((line) => line.split(/(?<=[.!?]["”)]?)\s+(?=[\p{Lu}\p{N}"“(])/u))
    .map((segment) => segment.trim())
    .filter((segment) => fold(segment).text.length > 1)
}

const words = (text: string) =>
  new Set(
    (text.toLowerCase().match(/\p{N}+(?:[.,]\p{N}+)*|[\p{L}\p{M}]+/gu) ?? []).filter(
      (word) => /\p{N}/u.test(word) || word.length > 2
    )
  )

/** An amount or number of three digits or more. Years are too common to point at one place. */
const isFigure = (word: string) => word.replace(/\P{N}/gu, '').length >= 3 && !/^(?:19|20)\d\d$/.test(word)

/**
 * The parts of a passage that back a claim. Falls back to every part when none
 * stands out, for example when the answer is in another language.
 */
export function relevantSegments(passage: string, claim: string): string[] {
  const segments = splitPassage(passage)
  const claimWords = words(claim)
  if (segments.length < 2 || !claimWords.size) return segments

  const segmentWords = segments.map(words)
  // Words found in many segments say little about which one is meant.
  const weight = (word: string) => {
    const count = segmentWords.filter((set) => set.has(word)).length
    return count ? Math.log(1 + segments.length / count) * (/\p{N}/u.test(word) ? 2 : 1) : 0
  }
  const weights = new Map([...claimWords].map((word) => [word, weight(word)]))
  const total = [...weights.values()].reduce((sum, w) => sum + w, 0)
  const scores = segmentWords.map((set) => [...set].reduce((sum, word) => sum + (weights.get(word) ?? 0), 0))
  const best = Math.max(...scores)
  // Little of the claim appears in the passage, or no part has much of it.
  const known = [...weights.values()].filter((w) => w > 0).length
  // An exact figure found in one place is enough by itself, even if the answer is in another language.
  const exact = [...weights.keys()].some((word) => isFigure(word) && segmentWords.filter((set) => set.has(word)).length === 1)
  if (exact) return segments.filter((_, i) => scores[i] >= best * 0.6)
  if (best === 0 || known < Math.min(2, claimWords.size) || best < total * 0.25) return segments
  return segments.filter((_, i) => scores[i] >= best * 0.6)
}

const MATCH = 2
const MISS = -1
// Share of a segment's characters that must be on the page.
const MIN_COVERAGE = 0.7

/** Best approximate position of needle in haystack (Smith-Waterman local alignment). */
function align(needle: string, haystack: string): Range | null {
  const rows = needle.length
  const cols = haystack.length
  if (!rows || !cols || rows * cols > 12_000_000) return null
  let previous = new Int32Array(cols + 1)
  let current = new Int32Array(cols + 1)
  // Where the alignment ending in each cell starts, and how many characters it matched.
  let previousStart = new Int32Array(cols + 1)
  let currentStart = new Int32Array(cols + 1)
  let previousHits = new Int32Array(cols + 1)
  let currentHits = new Int32Array(cols + 1)
  let best = { score: 0, start: 0, end: 0, hits: 0 }

  for (let i = 1; i <= rows; i++) {
    for (let j = 1; j <= cols; j++) {
      const same = needle[i - 1] === haystack[j - 1]
      const diagonal = previous[j - 1] + (same ? MATCH : MISS)
      const up = previous[j] + MISS
      const left = current[j - 1] + MISS
      const score = Math.max(0, diagonal, up, left)
      current[j] = score
      if (score === 0) {
        currentStart[j] = j
        currentHits[j] = 0
      } else if (score === diagonal) {
        currentStart[j] = previous[j - 1] === 0 ? j - 1 : previousStart[j - 1]
        currentHits[j] = (previous[j - 1] === 0 ? 0 : previousHits[j - 1]) + (same ? 1 : 0)
      } else if (score === up) {
        currentStart[j] = previousStart[j]
        currentHits[j] = previousHits[j]
      } else {
        currentStart[j] = currentStart[j - 1]
        currentHits[j] = currentHits[j - 1]
      }
      if (score > best.score) best = { score, start: currentStart[j], end: j, hits: currentHits[j] }
    }
    ;[previous, current] = [current, previous]
    ;[previousStart, currentStart] = [currentStart, previousStart]
    ;[previousHits, currentHits] = [currentHits, previousHits]
  }
  return best.hits >= rows * MIN_COVERAGE ? { start: best.start, end: best.end } : null
}

function occurrences(needle: string, haystack: string): number[] {
  const found: number[] = []
  for (let i = haystack.indexOf(needle); i !== -1; i = haystack.indexOf(needle, i + 1)) found.push(i)
  return found
}

/** Include symbols that folding dropped, such as "$" before a number or "%" and "." after one. */
function withSymbols(text: string, start: number, end: number): Range {
  const before = text.slice(0, start).match(/[^\s\p{L}\p{N}]*$/u)?.[0].length ?? 0
  const after = text.slice(end).match(/^[^\s\p{L}\p{N}]*/u)?.[0].length ?? 0
  return { start: start - before, end: end + after }
}

/** Ranges of pageText that hold the segments. Overlapping and touching ranges are joined. */
export function locateSegments(pageText: string, passage: string, segments: string[]): Range[] {
  const page = fold(pageText)
  if (!page.text) return []

  // Short segments such as "Total" can appear several times on a page. Estimate
  // where each should be from the longest segment found in exactly one place.
  const all = splitPassage(passage).map((segment) => fold(segment).text)
  const offsets = new Map<string, number>()
  let offset = 0
  let anchor: { length: number; shift: number } | null = null
  for (const text of all) {
    if (!offsets.has(text)) offsets.set(text, offset)
    const places = occurrences(text, page.text)
    if (places.length === 1 && text.length > (anchor?.length ?? 0)) {
      anchor = { length: text.length, shift: places[0] - offset }
    }
    offset += text.length
  }

  const ranges: Range[] = []
  for (const segment of segments) {
    const { text } = fold(segment)
    const places = occurrences(text, page.text)
    let found: Range | null = null
    if (places.length) {
      const expected = (offsets.get(text) ?? 0) + (anchor?.shift ?? 0)
      const start = places.reduce((a, b) => (Math.abs(b - expected) < Math.abs(a - expected) ? b : a))
      found = { start, end: start + text.length }
    } else if (text.length >= 8) {
      found = align(text, page.text)
    }
    if (found) ranges.push(withSymbols(pageText, page.at[found.start], page.at[found.end - 1] + 1))
  }

  ranges.sort((a, b) => a.start - b.start)
  const joined: Range[] = []
  for (const range of ranges) {
    const last = joined[joined.length - 1]
    if (last && !fold(pageText.slice(last.end, range.start)).text) last.end = Math.max(last.end, range.end)
    else joined.push({ ...range })
  }
  return joined
}

export interface Region {
  /** Text of the region; figures have an id instead. */
  text?: string
  figure_id?: string
  /** Left, top, width and height as fractions of the page. */
  box: [number, number, number, number]
}

/** Regions of a scanned page that hold the segments, matched by the parser's own text. */
export function matchRegions(regions: Region[], passage: string, segments: string[]): Region[] {
  const texts = regions.map((region) => stripMarkdown(region.text ?? ''))
  let pageText = ''
  const spans = texts.map((text) => {
    const start = pageText.length
    pageText += `${text}\n`
    return { start, end: start + text.length }
  })
  const ranges = locateSegments(pageText, passage, segments)
  return regions.filter((_, i) => ranges.some((r) => r.start < spans[i].end && r.end > spans[i].start))
}
