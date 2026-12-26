'use client'

import { memo, useMemo, type ComponentProps } from 'react'
import ReactMarkdown, { type Components } from 'react-markdown'
import remarkGfm from 'remark-gfm'
import type { Source } from '@/lib/api'
import { remarkCitations } from '@/lib/citations'

/** Opens a source. The claim is the sentence it was cited for, or empty. */
export type OpenCitation = (source: Source, claim: string) => void

interface CitedMarkdownProps {
  children: string
  sources: Source[]
  onOpen: OpenCitation
}

/** An answer in Markdown, with its citation markers as buttons. */
export const CitedMarkdown = memo(function CitedMarkdown({ children, sources, onOpen }: CitedMarkdownProps) {
  const plugins = useMemo<ComponentProps<typeof ReactMarkdown>['remarkPlugins']>(
    () => [remarkGfm, [remarkCitations, { sourceIds: new Set(sources.map((source) => source.id)) }]],
    [sources]
  )
  const components = useMemo<Components>(
    () => ({
      a({ node, children, ...props }) {
        const cite = node?.properties.dataCite
        const source = cite ? sources.find((s) => s.id === Number(cite)) : undefined
        if (!source) {
          return (
            <a {...props} target="_blank" rel="noopener noreferrer">
              {children}
            </a>
          )
        }
        const place = `${source.file_name ?? 'Document'}${source.page != null ? `, page ${source.page}` : ''}`
        return (
          <button
            type="button"
            onClick={() => onOpen(source, String(node?.properties.dataClaim ?? ''))}
            title={place}
            aria-label={`Source ${source.id}: ${place}`}
            className="mx-0.5 inline-flex h-[1.125rem] min-w-[1.125rem] cursor-pointer items-center justify-center rounded bg-primary/15 px-1 align-[0.1em] text-[0.6875rem] font-medium leading-none text-primary transition-colors hover:bg-primary hover:text-primary-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          >
            {children}
          </button>
        )
      },
    }),
    [sources, onOpen]
  )
  return (
    <ReactMarkdown remarkPlugins={plugins} components={components}>
      {children}
    </ReactMarkdown>
  )
})
