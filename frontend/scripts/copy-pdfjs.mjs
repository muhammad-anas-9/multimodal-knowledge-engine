// Copies the files pdf.js loads on demand (image decoders for scans, character
// maps and fonts) to public/, so the PDF viewer needs no outside server.
import { cp, rm } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'

const from = new URL('../node_modules/pdfjs-dist/', import.meta.url)
const to = new URL('../public/pdfjs/', import.meta.url)

await rm(to, { recursive: true, force: true })
for (const folder of ['wasm', 'cmaps', 'standard_fonts', 'iccs']) {
  await cp(fileURLToPath(new URL(folder, from)), fileURLToPath(new URL(folder, to)), { recursive: true })
}
