import { FileText } from 'lucide-react'
import type { IndexedDocument } from '@/lib/api'

export interface DocumentOverview {
  docId: string
  fileName: string
  summary: string
  questions: string[]
}

/** The summary and suggested questions of a document, or null if it has none. */
export function overviewOf(doc: IndexedDocument): DocumentOverview | null {
  if (!doc.summary) return null
  return { docId: doc.doc_id, fileName: doc.file_name, summary: doc.summary, questions: doc.questions ?? [] }
}

/** Shown in the chat after an upload. */
export function DocumentOverviewCard({
  overview,
  disabled,
  hint,
  onAsk,
}: {
  overview: DocumentOverview
  disabled: boolean
  /** Why the questions can't be asked, when that isn't obvious. */
  hint: string | null
  onAsk: (question: string) => void
}) {
  return (
    <section aria-label={`Summary of ${overview.fileName}`} className="w-full min-w-0 rounded-xl border border-border bg-card p-4">
      <p className="flex items-center gap-2 text-xs text-muted-foreground">
        <FileText className="size-3.5 shrink-0 text-primary" aria-hidden="true" />
        <span className="truncate font-medium text-foreground" title={overview.fileName}>
          {overview.fileName}
        </span>
        <span className="shrink-0">Summary</span>
      </p>
      <p className="mt-2 break-words text-[15px] leading-7 text-foreground/90">{overview.summary}</p>
      {overview.questions.length > 0 && (
        <>
          <p className="mt-4 text-xs text-muted-foreground">{hint ?? 'Questions you could ask'}</p>
          <ul className="mt-2 space-y-2">
            {overview.questions.map((question) => (
              <li key={question}>
                <button
                  type="button"
                  onClick={() => onAsk(question)}
                  disabled={disabled || hint !== null}
                  className="w-full break-words rounded-lg border border-border px-3 py-2 text-left text-sm text-card-foreground transition-colors hover:border-primary/50 hover:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {question}
                </button>
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  )
}
