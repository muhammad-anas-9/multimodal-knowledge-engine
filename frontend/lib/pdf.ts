import type { PDFDocumentProxy } from 'pdfjs-dist'
import { getDocumentFile } from '@/lib/api'

// The legacy build also runs in browsers that are a few years old.
// Loaded on first use, so visitors who never open a citation don't download it.
export const loadPdfJs = () =>
  import('pdfjs-dist/legacy/build/pdf.mjs').then((pdfjs) => {
    pdfjs.GlobalWorkerOptions.workerSrc = new URL('pdfjs-dist/legacy/build/pdf.worker.min.mjs', import.meta.url).toString()
    return pdfjs
  })

// Only the last document is kept: PDFs can be large, and people usually open
// several citations of the same one.
let current: { docId: string; document: Promise<PDFDocumentProxy> } | null = null

async function load(docId: string): Promise<PDFDocumentProxy> {
  const [pdfjs, data] = await Promise.all([loadPdfJs(), getDocumentFile(docId)])
  const files = `${window.location.origin}/pdfjs`
  return pdfjs.getDocument({
    data,
    wasmUrl: `${files}/wasm/`,
    cMapUrl: `${files}/cmaps/`,
    cMapPacked: true,
    standardFontDataUrl: `${files}/standard_fonts/`,
    iccUrl: `${files}/iccs/`,
  }).promise
}

export function openPdf(docId: string): Promise<PDFDocumentProxy> {
  if (current?.docId === docId) return current.document
  closePdf()
  const entry = { docId, document: load(docId) }
  current = entry
  // Allow another try after a failure.
  entry.document.catch(() => {
    if (current === entry) current = null
  })
  return entry.document
}

/** Free the open document, for example after it's deleted. */
export function closePdf(docId?: string) {
  if (!current || (docId && current.docId !== docId)) return
  current.document.then((document) => document.loadingTask.destroy()).catch(() => {})
  current = null
}
