'use client'

import { useState } from 'react'
import { ArrowUpDown, GitCompareArrows } from 'lucide-react'
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from '@/components/ui/alert-dialog'
import { Button } from '@/components/ui/button'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import type { IndexedDocument } from '@/lib/api'

interface CompareDialogProps {
  /** At least two, oldest first. */
  documents: IndexedDocument[]
  disabled: boolean
  onCompare: (message: string, documentIds: [string, string]) => void
}

/** Button and dialog to pick two documents and see what differs between them. */
export function CompareDialog({ documents, disabled, onCompare }: CompareDialogProps) {
  const [picked, setPicked] = useState<[string, string]>(['', ''])
  const [topic, setTopic] = useState('')
  const [first, second] = picked.map((id) => documents.find((doc) => doc.doc_id === id))
  const ready = first && second && first !== second

  // The two newest documents are the likeliest pair. Older first, so changes read forward.
  const reset = (open: boolean) => {
    if (!open) return
    const [a, b] = documents.slice(-2)
    setPicked([a.doc_id, b.doc_id])
    setTopic('')
  }

  // Choosing the document that's already on the other side swaps the two.
  const pick = (side: 0 | 1, id: string) =>
    setPicked(([a, b]) => (side === 0 ? [id, id === b ? a : b] : [id === a ? b : a, id]))

  const compare = () => {
    if (!ready) return
    const names = `"${first.file_name}" and "${second.file_name}"`
    const about = topic.trim()
    onCompare(about ? `Compare ${names}: ${about}` : `What are the differences between ${names}?`, [first.doc_id, second.doc_id])
  }

  return (
    <AlertDialog onOpenChange={reset}>
      <AlertDialogTrigger asChild>
        <Button
          variant="ghost"
          size="icon"
          disabled={disabled}
          className="size-9 shrink-0"
          aria-label="Compare two documents"
          title="Compare two documents"
        >
          <GitCompareArrows className="size-4" />
        </Button>
      </AlertDialogTrigger>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>Compare two documents</AlertDialogTitle>
          <AlertDialogDescription>You get a table of what differs, with a link to the source on each side.</AlertDialogDescription>
        </AlertDialogHeader>
        <form
          id="compare-form"
          className="min-w-0 space-y-4"
          onSubmit={(e) => {
            e.preventDefault()
            // The confirm button closes the dialog, so Enter goes through it too.
            document.getElementById('compare-confirm')?.click()
          }}
        >
          <div className="flex min-w-0 flex-col gap-1">
            {([0, 1] as const).map((side) => (
              <div key={side} className="contents">
                {side === 1 && (
                  <Button
                    type="button"
                    variant="ghost"
                    size="icon"
                    onClick={() => setPicked(([a, b]) => [b, a])}
                    className="size-8 shrink-0 self-center text-muted-foreground"
                    aria-label="Swap the two documents"
                    title="Swap"
                  >
                    <ArrowUpDown className="size-4" />
                  </Button>
                )}
                <div className="min-w-0">
                  <Select value={picked[side]} onValueChange={(id) => pick(side, id)}>
                    <SelectTrigger className="w-full min-w-0 [&>span]:truncate" aria-label={side ? 'Second document' : 'First document'}>
                      <SelectValue placeholder="Pick a document" />
                    </SelectTrigger>
                    <SelectContent>
                      {documents.map((doc) => (
                        <SelectItem key={doc.doc_id} value={doc.doc_id}>
                          {doc.file_name}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>
              </div>
            ))}
          </div>
          <div className="space-y-1.5">
            <label htmlFor="compare-topic" className="text-sm font-medium text-foreground">
              Anything specific? <span className="font-normal text-muted-foreground">(optional)</span>
            </label>
            <input
              id="compare-topic"
              value={topic}
              onChange={(e) => setTopic(e.target.value)}
              maxLength={300}
              placeholder="For example: price and notice period"
              className="w-full rounded-md border border-border bg-transparent px-3 py-2 text-sm text-foreground placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            />
          </div>
        </form>
        <AlertDialogFooter>
          <AlertDialogCancel>Cancel</AlertDialogCancel>
          <AlertDialogAction id="compare-confirm" onClick={compare} disabled={!ready}>
            Compare
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}
