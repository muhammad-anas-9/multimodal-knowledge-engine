import assert from 'node:assert/strict'
import { test } from 'node:test'
import { locateSegments, matchRegions, relevantSegments } from '../lib/passage.ts'

const PASSAGE = `## Summary

Harbor & Bean is a roaster with 14 cafés in Lisbon. Revenue in 2026 was $18.6 million, up 31% from $14.3 million in 2025.

| Channel | Revenue ($M) | Share |
|---|---|---|
| Cafés | 9.7 | 52% |
| Total | 18.6 | 100% |`

// The PDF breaks lines, hyphenates, uses a ligature and has no Markdown.
const PAGE = `Total of things
Summary Harbor & Bean is a roas-
ter with 14 cafés in Lisbon. Revenue in 2026 was $18.6 mil-
lion, up 31% from $14.3 million in 2025.
Channel Revenue ($M) Share Cafés 9.7 52% Total 18.6 100%`

const find = (claim: string, page = PAGE, passage = PASSAGE) =>
  locateSegments(page, passage, relevantSegments(passage, claim)).map((r) => page.slice(r.start, r.end))

test('highlights the sentence behind the claim, across line breaks', () => {
  const [hit, ...rest] = find('Revenue reached $18.6 million in 2026, up 31%')
  assert.match(hit, /^Revenue in 2026 was[\s\S]+in 2025\.$/)
  assert.equal(rest.length, 0)
})

test('highlights a table row', () => {
  assert.deepEqual(find('Cafés brought in 9.7, a 52% share'), ['Cafés 9.7 52%'])
})

test('highlights the whole passage when no part stands out', () => {
  assert.equal(find('Ein völlig anderer Satz').join('').includes('Harbor'), true)
  assert.equal(find('Ein völlig anderer Satz').join('').includes('100%'), true)
})

test('tolerates small differences, but not a different text', () => {
  const page = 'Intro. The warranty lasts 24 months after de1ivery. End.'
  assert.deepEqual(find('', page, 'The warranty lasts 24 months after delivery.').length, 1)
  assert.deepEqual(find('', 'Something else entirely is printed here.', 'The warranty lasts 24 months.'), [])
  assert.deepEqual(find('', '', 'The warranty lasts 24 months.'), [])
})

test('picks the occurrence that belongs to the passage', () => {
  const page = 'Total 5. First table ends. A long unique sentence comes here. Total 5.'
  const [range] = locateSegments(page, 'A long unique sentence comes here.\nTotal 5', ['Total 5'])
  assert.equal(range.start, page.lastIndexOf('Total'))
})

test('matches regions on scanned pages', () => {
  const regions = [
    { text: '# Anmeldung der Abschlussarbeit', box: [0.1, 0.1, 0.5, 0.05] as [number, number, number, number] },
    { text: 'Max Mustermann', box: [0.1, 0.8, 0.2, 0.05] as [number, number, number, number] },
  ]
  const passage = '# Anmeldung der Abschlussarbeit\n\nMax Mustermann'
  const hits = matchRegions(regions, passage, relevantSegments(passage, 'The signature reads “Max Mustermann”'))
  assert.deepEqual(hits, [regions[1]])
})

test('keeps a sentence whole when the parser broke it into lines', () => {
  const passage = 'Quarterly performance\nEvery quarter of 2026 beat 2025. The strongest quarter was Q4, driven by\nholiday gift subscriptions.\n- One\n- Two'
  assert.deepEqual(relevantSegments(passage, 'Q4 was the strongest quarter'), [
    'The strongest quarter was Q4, driven by holiday gift subscriptions.',
  ])
})

test('an exact figure points at its row, even in another language', () => {
  const passage = '## § 3 Miete\n\n| Position | Betrag |\n|---|---|\n| Grundmiete | 910,00 € |\n| Heizung | 95,00 € |\n| Gesamtbetrag | 1.125,00 € |'
  const found = relevantSegments(passage, 'Base rent 910,00 €')
  assert.equal(found.length, 1)
  assert.match(found[0], /Grundmiete/)
})
