'use client'

import { useEffect, useRef, useState } from 'react'
import type { PDFDocumentProxy } from 'pdfjs-dist'
import { ChevronLeft, ChevronRight, Loader2, X, ZoomIn, ZoomOut } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { ApiError, getPageRegions, type Source } from '@/lib/api'
import { locateSegments, matchRegions, relevantSegments, type Range, type Region } from '@/lib/passage'
import { loadPdfJs, openPdf } from '@/lib/pdf'

export interface CitationTarget {
  source: Source
  /** The statement the source was cited for; empty to show the whole excerpt. */
  claim: string
}

/** Position on the page, as fractions of its width and height. */
type Box = Region['box']

interface RenderedPage {
  number: number
  /** Page text, and the element that shows each part of it. */
  text: string
  parts: { start: number; element: HTMLElement }[]
}

const ZOOMS = [1, 1.5, 2, 3]
// Phones refuse to draw canvases much larger than this.
const MAX_CANVAS_PIXELS = 12_000_000

export const isPdf = (source: Source) => Boolean(source.doc_id && source.file_name?.toLowerCase().endsWith('.pdf'))

const passageOf = (source: Source) => source.passage || source.text.replace(/…$/, '')

/** Boxes around ranges of the page text, one per line and part. */
function textBoxes(page: RenderedPage, ranges: Range[], frame: DOMRect): Box[] {
  const boxes: Box[] = []
  for (const { start, element } of page.parts) {
    const node = element.firstChild
    if (!(node instanceof Text)) continue
    for (const range of ranges) {
      const from = Math.max(range.start - start, 0)
      const to = Math.min(range.end - start, node.length)
      if (from >= to) continue
      const selection = document.createRange()
      selection.setStart(node, from)
      selection.setEnd(node, to)
      const rect = selection.getBoundingClientRect()
      if (!rect.width) continue
      boxes.push([
        (rect.left - frame.left) / frame.width,
        (rect.top - frame.top) / frame.height,
        rect.width / frame.width,
        rect.height / frame.height,
      ])
    }
  }
  return boxes
}

/** Where the cited passage or figure is on the page. Empty if it can't be told. */
async function findHighlight({ source, claim }: CitationTarget, page: RenderedPage, frame: HTMLElement): Promise<Box[]> {
  const passage = passageOf(source)
  const segments = relevantSegments(passage, claim)
  if (source.kind !== 'figure') {
    const boxes = textBoxes(page, locateSegments(page.text, passage, segments), frame.getBoundingClientRect())
    if (boxes.length) return boxes
  }
  // Scans have no text of their own, so use the positions found when the document was read.
  const regions = await getPageRegions(source.doc_id!, page.number).catch(() => [])
  const matches =
    source.kind === 'figure'
      ? regions.filter((region) => region.figure_id && region.figure_id === source.figure_id)
      : matchRegions(regions.filter((region) => region.text), passage, segments)
  // A box around the entire page points at nothing.
  return matches.map((region) => region.box).filter(([, , width, height]) => width * height < 0.85)
}

/** Side panel with the cited page and the passage highlighted. Covers the screen when it's small. */
export function PdfViewer({ target, onClose }: { target: CitationTarget; onClose: () => void }) {
  const { source } = target
  const pdf = isPdf(source)
  const [doc, setDoc] = useState<PDFDocumentProxy | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [pageNumber, setPageNumber] = useState(source.page ?? 1)
  const [zoom, setZoom] = useState(0)
  const [width, setWidth] = useState(0)
  const [page, setPage] = useState<RenderedPage | null>(null)
  // Null while searching.
  const [boxes, setBoxes] = useState<Box[] | null>(null)
  const panelRef = useRef<HTMLElement>(null)
  const scrollRef = useRef<HTMLDivElement>(null)
  const frameRef = useRef<HTMLDivElement>(null)

  // Move focus into the panel, and back to the citation when it closes.
  useEffect(() => {
    const opener = document.activeElement
    panelRef.current?.focus()
    return () => {
      if (opener instanceof HTMLElement) opener.focus({ preventScroll: true })
    }
  }, [])

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    document.addEventListener('keydown', onKeyDown)
    return () => document.removeEventListener('keydown', onKeyDown)
  }, [onClose])

  useEffect(() => {
    setPageNumber(target.source.page ?? 1)
  }, [target])

  useEffect(() => {
    setDoc(null)
    setPage(null)
    setError(null)
    if (!pdf) return
    let cancelled = false
    openPdf(source.doc_id!)
      .then((opened) => !cancelled && setDoc(opened))
      .catch((err: unknown) => {
        if (cancelled) return
        console.error('Could not open the PDF:', err)
        setError(
          err instanceof ApiError && err.status === 404
            ? "The original PDF isn't stored for this document. Upload the same file again to open its pages here."
            : err instanceof ApiError && err.status === 429
              ? err.message
              : "The PDF couldn't be opened. Close this panel and try again."
        )
      })
    return () => {
      cancelled = true
    }
  }, [pdf, source.doc_id])

  const showsPage = pdf && !error
  useEffect(() => {
    const element = scrollRef.current
    if (!element || !showsPage) return
    const observer = new ResizeObserver(() => setWidth(element.clientWidth))
    observer.observe(element)
    return () => observer.disconnect()
  }, [showsPage])

  // Draw the page, with its text on top so it can be selected and measured.
  useEffect(() => {
    const frame = frameRef.current
    if (!doc || !width || !frame) return
    let cancelled = false
    let cleanup = () => {}
    const number = Math.min(Math.max(pageNumber, 1), doc.numPages)

    const draw = async () => {
      const [pdfjs, proxy] = await Promise.all([loadPdfJs(), doc.getPage(number)])
      const textContent = await proxy.getTextContent()
      if (cancelled) return
      const padding = 32
      const scale = (Math.max(width - padding, 200) / proxy.getViewport({ scale: 1 }).width) * ZOOMS[zoom]
      const viewport = proxy.getViewport({ scale })
      const density = Math.min(window.devicePixelRatio || 1, Math.sqrt(MAX_CANVAS_PIXELS / (viewport.width * viewport.height)))

      const canvas = document.createElement('canvas')
      canvas.width = Math.floor(viewport.width * density)
      canvas.height = Math.floor(viewport.height * density)
      canvas.className = 'block size-full'
      const textElement = document.createElement('div')
      textElement.className = 'pdf-text-layer'
      const drawing = proxy.render({ canvas, viewport, transform: [density, 0, 0, density, 0, 0] })
      const textLayer = new pdfjs.TextLayer({ textContentSource: textContent, container: textElement, viewport })
      cleanup = () => {
        drawing.cancel()
        textLayer.cancel()
      }
      await Promise.all([drawing.promise, textLayer.render()])
      if (cancelled) return

      frame.style.width = `${viewport.width}px`
      frame.style.height = `${viewport.height}px`
      frame.style.setProperty('--total-scale-factor', String(scale))
      frame.replaceChildren(canvas, textElement)

      let text = ''
      const parts = textLayer.textDivs.map((element, i) => {
        const start = text.length
        text += `${textLayer.textContentItemsStr[i]}\n`
        return { start, element }
      })
      setPage({ number, text, parts })
    }

    draw().catch((err: unknown) => {
      if (cancelled) return
      console.error('Could not show the page:', err)
      setError("This page couldn't be shown.")
    })
    return () => {
      cancelled = true
      cleanup()
    }
  }, [doc, pageNumber, width, zoom])

  useEffect(() => {
    const frame = frameRef.current
    setBoxes(null)
    if (!page || !frame || page.number !== (target.source.page ?? 1)) return
    let cancelled = false
    void findHighlight(target, page, frame).then((found) => !cancelled && setBoxes(found))
    return () => {
      cancelled = true
    }
  }, [page, target])

  // Bring the highlight into view.
  useEffect(() => {
    const scroller = scrollRef.current
    const frame = frameRef.current
    if (!scroller || !frame || !boxes) return
    const top = boxes.length ? Math.min(...boxes.map((box) => box[1])) * frame.offsetHeight : 0
    const left = boxes.length ? Math.min(...boxes.map((box) => box[0])) * frame.offsetWidth : 0
    const smooth = !window.matchMedia('(prefers-reduced-motion: reduce)').matches
    scroller.scrollTo({
      top: Math.max(top - scroller.clientHeight / 4, 0),
      left: Math.max(left - 24, 0),
      behavior: smooth ? 'smooth' : 'auto',
    })
  }, [boxes])

  const citedPage = source.page ?? 1
  const onCitedPage = page?.number === citedPage && pageNumber === citedPage
  const status = !showsPage
    ? null
    : !onCitedPage
      ? page && `The cited passage is on page ${citedPage}.`
      : boxes && !boxes.length
        ? source.kind === 'figure'
          ? 'The cited image is on this page.'
          : "The cited passage is on this page, but its exact position couldn't be found."
        : null

  return (
    <aside
      ref={panelRef}
      role="dialog"
      aria-label={`Source ${source.id}: ${source.file_name ?? 'Document'}`}
      tabIndex={-1}
      className="fixed inset-0 z-50 flex flex-col border-l border-border bg-background focus:outline-none xl:left-auto xl:z-20 xl:w-[min(44rem,45vw)]"
    >
      <header className="flex items-center gap-2 border-b border-border px-4 py-3">
        <div className="min-w-0 flex-1">
          <p className="truncate text-sm font-medium text-foreground" title={source.file_name ?? undefined}>
            {source.file_name ?? 'Document'}
          </p>
          <p className="text-xs text-muted-foreground" role="status">
            Source {source.id}
            {source.page != null && `, page ${source.page}`}
          </p>
        </div>
        {showsPage && doc && (
          <>
            {doc.numPages > 1 && (
              <div className="flex items-center">
                <Button
                  variant="ghost"
                  size="icon-sm"
                  onClick={() => setPageNumber(pageNumber - 1)}
                  disabled={pageNumber <= 1}
                  aria-label="Previous page"
                >
                  <ChevronLeft />
                </Button>
                <span className="font-mono text-xs text-muted-foreground">
                  {pageNumber}/{doc.numPages}
                </span>
                <Button
                  variant="ghost"
                  size="icon-sm"
                  onClick={() => setPageNumber(pageNumber + 1)}
                  disabled={pageNumber >= doc.numPages}
                  aria-label="Next page"
                >
                  <ChevronRight />
                </Button>
              </div>
            )}
            <Button variant="ghost" size="icon-sm" onClick={() => setZoom(zoom - 1)} disabled={zoom === 0} aria-label="Zoom out">
              <ZoomOut />
            </Button>
            <Button
              variant="ghost"
              size="icon-sm"
              onClick={() => setZoom(zoom + 1)}
              disabled={zoom === ZOOMS.length - 1}
              aria-label="Zoom in"
            >
              <ZoomIn />
            </Button>
          </>
        )}
        <Button variant="ghost" size="icon-sm" onClick={onClose} aria-label="Close source">
          <X />
        </Button>
      </header>

      {status && (
        <div className="flex items-center justify-between gap-3 border-b border-border bg-muted/40 px-4 py-2 text-xs text-muted-foreground">
          <p>{status}</p>
          {!onCitedPage && (
            <button type="button" onClick={() => setPageNumber(citedPage)} className="shrink-0 font-medium text-primary hover:underline">
              Go to page {citedPage}
            </button>
          )}
        </div>
      )}

      {showsPage ? (
        <div ref={scrollRef} className="relative flex-1 overflow-auto bg-muted/30">
          {!page && (
            <div className="absolute inset-0 flex items-center justify-center gap-2 text-sm text-muted-foreground" role="status">
              <Loader2 className="size-4 animate-spin" />
              Opening the page...
            </div>
          )}
          <div className="w-fit min-w-full p-4">
            <div className="relative mx-auto w-fit shadow-lg">
              {/* Filled by pdf.js, so React must not render anything inside. */}
              <div ref={frameRef} className="relative bg-white" />
              {onCitedPage &&
                boxes?.map(([left, top, w, h], i) => (
                  <div
                    key={i}
                    aria-hidden="true"
                    data-highlight
                    className={
                      source.kind === 'figure'
                        ? 'pointer-events-none absolute rounded-sm ring-4 ring-amber-400'
                        : 'pointer-events-none absolute rounded-[2px] bg-yellow-300/50 mix-blend-multiply'
                    }
                    style={{ left: `${left * 100}%`, top: `${top * 100}%`, width: `${w * 100}%`, height: `${h * 100}%` }}
                  />
                ))}
            </div>
          </div>
        </div>
      ) : (
        <div className="flex-1 space-y-4 overflow-y-auto px-4 py-4">
          <p className="text-xs text-muted-foreground" role={error ? 'alert' : undefined}>
            {error ?? 'Pages can be shown for PDFs only.'} This is the excerpt the answer used:
          </p>
          {source.image && (
            // eslint-disable-next-line @next/next/no-img-element -- data URL thumbnail
            <img src={source.image} alt="The cited image" className="max-h-72 rounded-md border border-border object-contain" />
          )}
          <p className="whitespace-pre-wrap text-sm leading-relaxed text-foreground">{passageOf(source)}</p>
        </div>
      )}
    </aside>
  )
}
