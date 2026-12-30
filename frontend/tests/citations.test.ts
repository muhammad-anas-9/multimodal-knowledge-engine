import assert from 'node:assert/strict'
import { test } from 'node:test'
import { claimBefore, remarkCitations, splitCitations } from '../lib/citations.ts'

const ids = new Set([1, 2, 3, 4, 5])
const cited = (text: string) => splitCitations(text, ids).flatMap((p) => (p.type === 'citation' ? [p.ids] : []))

test('reads every marker style models use', () => {
  assert.deepEqual(cited('A [1]. B [1][2].'), [[1], [1], [2]])
  assert.deepEqual(cited('A [1-3], B [2–4], C [1, 3]'), [[1, 2, 3], [2, 3, 4], [1, 3]])
  assert.deepEqual(cited('A 【1†L31-L38】 B 【2】 C [3†source]'), [[1], [2], [3]])
})

test('leaves other brackets alone', () => {
  assert.deepEqual(cited('In [2024] and [9], see [a] or [x] and items[0]'), [])
  assert.deepEqual(splitCitations('no markers', ids), [{ type: 'text', text: 'no markers' }])
  assert.deepEqual(splitCitations('[1]', new Set()), [{ type: 'text', text: '[1]' }])
})

test('the claim is the sentence before the marker', () => {
  assert.equal(claimBefore('First one. Revenue was $18.6 million '), 'Revenue was $18.6 million')
  assert.equal(claimBefore('First one. It ends before the marker.'), 'It ends before the marker')
})

test('markers become links with their claim', () => {
  const tree = {
    type: 'root',
    children: [
      {
        type: 'paragraph',
        children: [
          { type: 'text', value: 'Signed by ' },
          { type: 'strong', children: [{ type: 'text', value: 'Max Mustermann' }] },
          { type: 'text', value: '[3]. Next.' },
        ],
      },
      {
        type: 'tableRow',
        children: [
          { type: 'tableCell', children: [{ type: 'text', value: 'Cafés' }] },
          { type: 'tableCell', children: [{ type: 'text', value: '9.7 [1]' }] },
        ],
      },
    ],
  }
  remarkCitations({ sourceIds: ids })(tree)
  const paragraph = tree.children[0].children as any[]
  assert.deepEqual(paragraph[2].data.hProperties, { dataCite: '3', dataClaim: 'Signed by Max Mustermann' })
  assert.equal(paragraph[3].value, '. Next.')
  const cell = (tree.children[1].children[1] as any).children
  assert.equal(cell[1].data.hProperties.dataClaim, 'Cafés 9.7')
})

test('each marker in a sentence gets its own claim', () => {
  const text = { type: 'text', value: 'Q4 was strongest [3], and three cafés are planned [1][2].' }
  const tree = { type: 'root', children: [{ type: 'paragraph', children: [text] }] }
  remarkCitations({ sourceIds: ids })(tree)
  const claims = (tree.children[0].children as any[]).flatMap((n) => n.data?.hProperties.dataClaim ?? [])
  assert.equal(claims[0], 'Q4 was strongest')
  assert.match(claims[1], /^, and three cafés are planned$/)
  assert.match(claims[2], /three cafés are planned$/)
})

test('in a comparison table, each side has its own claim', () => {
  const cell = (value: string) => ({ type: 'tableCell', children: [{ type: 'text', value }] })
  const tree = { type: 'root', children: [{ type: 'tableRow', children: [cell('Rent'), cell('845 € [1]'), cell('910 € [2]')] }] }
  remarkCitations({ sourceIds: ids })(tree)
  const claims = tree.children[0].children.flatMap((c) => (c.children as any[]).flatMap((n) => n.data?.hProperties.dataClaim ?? []))
  assert.deepEqual(claims, ['Rent 845 €', 'Rent 910 €'])
})
