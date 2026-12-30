'use client'

import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
  type Dispatch,
  type DragEvent,
  type SetStateAction,
} from 'react'
import {
  AlertTriangle,
  ArrowLeftRight,
  Brain,
  ChevronDown,
  ChevronUp,
  FileText,
  GitCompareArrows,
  Loader2,
  Mail,
  Menu,
  Mic,
  Send,
  Sparkles,
  Square,
  Trash2,
  UploadCloud,
  X,
} from 'lucide-react'
import { CitedMarkdown, type OpenCitation } from '@/components/cited-markdown'
import { CompareDialog } from '@/components/compare-dialog'
import { DocumentOverviewCard, overviewOf, type DocumentOverview } from '@/components/document-overview'
import { isPdf, PdfViewer, type CitationTarget } from '@/components/pdf-viewer'
import { Button } from '@/components/ui/button'
import { Progress } from '@/components/ui/progress'
import { Switch } from '@/components/ui/switch'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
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
import { SAMPLE_DOCUMENT, type KnowledgeBase } from '@/hooks/use-knowledge-base'
import { useVoiceInput } from '@/hooks/use-voice-input'
import { ApiError, checkReady, getUsage, streamChatMessage, type Comparison, type HistoryTurn, type Source } from '@/lib/api'
import { cn } from '@/lib/utils'

interface Message {
  id: string
  role: 'user' | 'assistant'
  content: string
  thoughtProcess?: string
  sources?: Source[]
  /** Set when another model answered because the chosen one could not. */
  modelSwitch?: { from: string; to: string }
  comparison?: Comparison
  pending?: boolean
  /** The user stopped this answer before it was finished. */
  stopped?: boolean
  /** Set on the card that introduces a new upload. It isn't part of the conversation. */
  overview?: DocumentOverview
}

// How many earlier messages to send so follow-up questions have context.
// The server trims this further to its own budget.
const HISTORY_MESSAGES = 6
// Keep in sync with ALLOWED_UPLOAD_EXTENSIONS on the backend.
const UPLOAD_ACCEPT = '.pdf,.docx,.pptx,.xlsx,.csv,.txt,.md,.html,.png,.jpg,.jpeg,.webp'
// Where the "demo limit reached" message sends visitors. Set NEXT_PUBLIC_CONTACT_URL
// at build time to a mailto:, LinkedIn or calendar link.
const CONTACT_URL = process.env.NEXT_PUBLIC_CONTACT_URL || 'https://github.com/muhammad-anas-9'
const MODEL_LABELS: Record<string, { label: string; dot: string }> = {
  'openai/gpt-oss-120b': { label: 'GPT-OSS 120B (Reasoning)', dot: 'bg-green-500' },
  'qwen/qwen3.8-27b': { label: 'Qwen 3.8 27B', dot: 'bg-amber-500' },
  'openai/gpt-oss-20b': { label: 'GPT-OSS 20B (Fast)', dot: 'bg-blue-500' },
  'allam-2-7b': { label: 'ALLaM 2 7B', dot: 'bg-violet-500' },
}

/** Model name without the hint in brackets, for use in a sentence. */
const modelName = (id: string) => (MODEL_LABELS[id]?.label ?? id).replace(/ \(.*\)$/, '')

const SAMPLE_PROMPTS = [
  'Summarize the Harbor & Bean 2026 annual report',
  'Which quarter had the highest revenue, according to the chart?',
  'How much of the revenue came from subscriptions?',
  'What risks does the company expect in 2027?',
]
const DOCUMENT_PROMPTS = [
  'Summarize my documents in five bullet points',
  'What are the key numbers and dates in my documents?',
  'Describe the charts and images in my documents',
  'What questions can my documents answer?',
]
// Shown first when there are exactly two documents, so it's clear which ones are meant.
const COMPARE_PROMPT = 'What are the differences between my two documents?'
const DIRECT_PROMPTS = [
  'Explain retrieval-augmented generation in simple terms',
  'Compare vector search and keyword search in a table',
  'Write a Python function that splits text into overlapping chunks',
  'What makes a good embedding model?',
]

// Typography for answers (needs @tailwindcss/typography): body text a little larger than
// the controls around it, headings close to body size, and tables with row lines only.
const MARKDOWN_CLASSES = cn(
  'prose prose-invert max-w-none break-words text-[15px] leading-7 text-foreground/90',
  'prose-p:my-3 prose-strong:font-semibold prose-strong:text-foreground prose-a:text-primary prose-hr:my-5 prose-hr:border-border',
  'prose-headings:mb-2 prose-headings:mt-6 prose-headings:font-semibold prose-headings:text-foreground prose-h1:text-lg prose-h2:text-base prose-h3:text-[15px]',
  'prose-ul:my-3 prose-ol:my-3 prose-ul:pl-5 prose-ol:pl-5 prose-li:my-1.5 prose-li:pl-1 prose-li:marker:text-muted-foreground',
  'prose-code:rounded prose-code:bg-muted prose-code:px-1 prose-code:py-0.5 prose-code:font-normal prose-code:before:content-none prose-code:after:content-none',
  'prose-pre:border prose-pre:border-border prose-pre:bg-card [&_pre_code]:bg-transparent [&_pre_code]:p-0',
  '[&_table]:block [&_table]:w-fit [&_table]:max-w-full [&_table]:overflow-x-auto prose-table:my-4 prose-table:text-sm prose-table:leading-6',
  'prose-thead:border-border prose-tr:border-border prose-th:py-2 prose-th:pr-6 prose-th:pl-0 prose-th:text-left prose-th:font-medium prose-th:text-muted-foreground prose-th:[overflow-wrap:anywhere] prose-td:min-w-24 sm:prose-td:min-w-28 prose-td:py-2 prose-td:pr-6 prose-td:pl-0 prose-td:align-top',
  '[&>*:first-child]:mt-0 [&>*:last-child]:mb-0'
)

function newId() {
  return typeof crypto !== 'undefined' && 'randomUUID' in crypto
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(36).slice(2)}`
}

/** Split a streamed answer into visible text and an in-progress <think> block. */
function splitThinking(raw: string): { text: string; thoughts: string } {
  const start = raw.indexOf('<think>')
  if (start === -1) return { text: raw, thoughts: '' }
  const end = raw.indexOf('</think>', start)
  if (end === -1) return { text: raw.slice(0, start), thoughts: raw.slice(start + 7) }
  return {
    text: (raw.slice(0, start) + raw.slice(end + 8)).trimStart(),
    thoughts: raw.slice(start + 7, end),
  }
}

const formatSeconds = (total: number) => `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`

const errorMessage = (error: unknown, fallback: string) => (error instanceof Error ? error.message : fallback)

/** True at the md breakpoint and up, where the sidebar is always shown. */
function useIsDesktop() {
  const [isDesktop, setIsDesktop] = useState(true)
  useEffect(() => {
    const query = window.matchMedia('(min-width: 768px)')
    const update = () => setIsDesktop(query.matches)
    update()
    query.addEventListener('change', update)
    return () => query.removeEventListener('change', update)
  }, [])
  return isDesktop
}

type SetState<T> = Dispatch<SetStateAction<T>>

interface SidebarProps {
  models: string[]
  ragEnabled: boolean
  setRagEnabled: SetState<boolean>
  selectedModel: string
  setSelectedModel: SetState<string>
  currentDeviceTokens: number
  tokenLimit: number
  knowledgeBase: KnowledgeBase
  open: boolean
  onClose: () => void
}

interface ChatAreaProps {
  ragEnabled: boolean
  selectedModel: string
  currentDeviceTokens: number
  setCurrentDeviceTokens: SetState<number>
  tokenLimit: number
  setTokenLimit: SetState<number>
  deviceId: string
  resetSignal: number
  knowledgeBase: KnowledgeBase
  /** Longest voice question in seconds, or null when voice is off. */
  voiceMaxSeconds: number | null
  onOpenSidebar: () => void
}

export function Sidebar({
  models,
  ragEnabled,
  setRagEnabled,
  selectedModel,
  setSelectedModel,
  currentDeviceTokens,
  tokenLimit,
  knowledgeBase,
  open,
  onClose,
}: SidebarProps) {
  const { documents, uploading, uploadStatus, uploadDetail, uploadError, deletingId, clearing } = knowledgeBase
  const [dragging, setDragging] = useState(false)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const isDesktop = useIsDesktop()
  const isDrawer = !isDesktop
  const usagePercentage = tokenLimit > 0 ? currentDeviceTokens / tokenLimit : 0

  // Close the mobile drawer with Escape, and stop the page behind it from scrolling.
  useEffect(() => {
    if (!isDrawer || !open) return
    const onKeyDown = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    document.addEventListener('keydown', onKeyDown)
    const previousOverflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => {
      document.removeEventListener('keydown', onKeyDown)
      document.body.style.overflow = previousOverflow
    }
  }, [isDrawer, open, onClose])

  const handleFileSelect = async (file: File) => {
    await knowledgeBase.upload(file)
    if (fileInputRef.current) fileInputRef.current.value = ''
  }

  const handleFileInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (file) void handleFileSelect(file)
  }

  const handleDrop = (e: DragEvent<HTMLButtonElement>) => {
    e.preventDefault()
    setDragging(false)
    const file = e.dataTransfer.files?.[0]
    if (file) void handleFileSelect(file)
  }

  const uploadLabel = !uploading
    ? dragging
      ? 'Drop to upload'
      : 'Upload document'
    : uploadStatus === 'processing'
      ? 'Reading and indexing...'
      : uploadStatus === 'queued'
        ? 'Waiting to process...'
        : 'Uploading...'

  return (
    <>
      {isDrawer && open && (
        <div className="fixed inset-0 z-30 bg-black/60 md:hidden" onClick={onClose} aria-hidden="true" />
      )}
      <aside
        id="app-sidebar"
        aria-label="Settings and documents"
        inert={isDrawer && !open}
        className={cn(
          'fixed inset-y-0 left-0 z-40 flex h-dvh w-72 max-w-[85vw] flex-col border-r border-sidebar-border bg-sidebar transition-transform duration-200 ease-out motion-reduce:transition-none md:translate-x-0',
          open ? 'translate-x-0 shadow-2xl md:shadow-none' : '-translate-x-full'
        )}
      >
        {/* App Title */}
        <div className="flex items-center gap-3 border-b border-sidebar-border px-5 py-5">
          <div className="flex size-9 items-center justify-center rounded-lg bg-primary/10">
            <Sparkles className="size-5 text-primary" />
          </div>
          <div className="min-w-0 flex-1">
            <h1 className="text-sm font-semibold text-sidebar-foreground">Multimodal RAG Assistant</h1>
            <p className="text-xs text-muted-foreground">Built by Anas</p>
          </div>
          <Button variant="ghost" size="icon-sm" onClick={onClose} className="md:hidden" aria-label="Close menu">
            <X />
          </Button>
        </div>

        {/* Controls Section */}
        <div className="flex-1 space-y-6 overflow-y-auto px-5 py-5">
          {/* Model Switcher */}
          <div className="space-y-2">
            <label htmlFor="model-select" className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
              Model
            </label>
            <Select value={selectedModel} onValueChange={setSelectedModel}>
              <SelectTrigger id="model-select" className="w-full bg-sidebar-accent border-sidebar-border">
                <SelectValue placeholder="Select model" />
              </SelectTrigger>
              <SelectContent>
                {models.map((id) => (
                  <SelectItem key={id} value={id}>
                    <div className="flex items-center gap-2">
                      <div className={`size-2 rounded-full ${MODEL_LABELS[id]?.dot ?? 'bg-muted-foreground'}`} />
                      {MODEL_LABELS[id]?.label ?? id}
                    </div>
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>

          {/* RAG Mode Toggle */}
          <div className="space-y-2">
            <span className="text-xs font-medium uppercase tracking-wider text-muted-foreground">Knowledge Base</span>
            <div className="flex items-center justify-between rounded-lg border border-sidebar-border bg-sidebar-accent px-4 py-3">
              <label htmlFor="rag-switch" className="flex items-center gap-2">
                <Brain className="size-4 text-primary" />
                <span className="text-sm font-medium text-sidebar-foreground">RAG Mode</span>
              </label>
              <Switch id="rag-switch" checked={ragEnabled} onCheckedChange={setRagEnabled} />
            </div>
            <p className="text-xs text-muted-foreground">
              {ragEnabled ? 'Answers come from your documents, with sources.' : 'Chatting with the model directly.'}
            </p>
          </div>

          {/* File Ingestion */}
          <div className="space-y-2">
            <span className="text-xs font-medium uppercase tracking-wider text-muted-foreground">Documents</span>
            <input
              ref={fileInputRef}
              id="file-upload"
              type="file"
              accept={UPLOAD_ACCEPT}
              onChange={handleFileInputChange}
              className="sr-only"
              tabIndex={-1}
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              onDragOver={(e) => {
                e.preventDefault()
                setDragging(true)
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={handleDrop}
              disabled={uploading}
              aria-describedby="upload-hint"
              className={`group w-full cursor-pointer rounded-lg border-2 border-dashed px-4 py-6 text-center transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary disabled:cursor-wait ${
                dragging
                  ? 'border-primary bg-sidebar-accent'
                  : 'border-sidebar-border bg-sidebar-accent/50 hover:border-primary/50 hover:bg-sidebar-accent'
              }`}
            >
              {uploading ? (
                <Loader2 className="mx-auto size-8 animate-spin text-primary" />
              ) : (
                <UploadCloud className="mx-auto size-8 text-muted-foreground transition-colors group-hover:text-primary" />
              )}
              <p className="mt-2 text-sm font-medium text-sidebar-foreground">{uploadLabel}</p>
              <p id="upload-hint" className="mt-1 text-xs text-muted-foreground">
                {(uploading && uploadDetail) || 'Click or drop a file. PDF, Office, text or image, up to 20 MB.'}
              </p>
            </button>
            {uploadError && (
              <p role="alert" className="text-xs text-destructive">
                {uploadError}
              </p>
            )}
            {documents.length > 0 && (
              <ul className="space-y-1" aria-label="Indexed documents">
                {documents.map((doc) => (
                  <li
                    key={doc.doc_id}
                    className="rounded-md border border-sidebar-border bg-sidebar-accent/50 px-2 py-1.5 text-xs"
                  >
                    <div className="flex items-center gap-2">
                      <FileText className="size-3.5 shrink-0 text-muted-foreground" />
                      <span className="flex-1 truncate text-sidebar-foreground" title={doc.file_name}>
                        {doc.file_name}
                      </span>
                      <button
                        type="button"
                        onClick={() => knowledgeBase.remove(doc)}
                        disabled={deletingId === doc.doc_id}
                        aria-label={`Remove ${doc.file_name}`}
                        className="rounded p-0.5 text-muted-foreground hover:text-destructive disabled:opacity-50"
                      >
                        {deletingId === doc.doc_id ? <Loader2 className="size-3.5 animate-spin" /> : <X className="size-3.5" />}
                      </button>
                    </div>
                    {doc.note && (
                      <p className="mt-1.5 flex gap-1.5 leading-relaxed text-amber-400">
                        <AlertTriangle className="mt-0.5 size-3.5 shrink-0" aria-hidden="true" />
                        <span className="min-w-0">{doc.note}</span>
                      </p>
                    )}
                  </li>
                ))}
              </ul>
            )}
          </div>

          {/* Clear Button, behind a confirmation because it can't be undone */}
          <AlertDialog>
            <AlertDialogTrigger asChild>
              <Button
                variant="outline"
                disabled={clearing}
                className="w-full border-destructive/50 text-destructive hover:bg-destructive/10 hover:text-destructive"
              >
                {clearing ? <Loader2 className="size-4 animate-spin" /> : <Trash2 className="size-4" />}
                {clearing ? 'Clearing...' : 'Clear knowledge base'}
              </Button>
            </AlertDialogTrigger>
            <AlertDialogContent>
              <AlertDialogHeader>
                <AlertDialogTitle>Clear your knowledge base?</AlertDialogTitle>
                <AlertDialogDescription>
                  {documents.length > 0
                    ? `This deletes ${documents.length === 1 ? 'your document' : `all ${documents.length} of your documents`} and your chat history. It can't be undone.`
                    : "This deletes your chat history. It can't be undone."}
                </AlertDialogDescription>
              </AlertDialogHeader>
              <AlertDialogFooter>
                <AlertDialogCancel>Cancel</AlertDialogCancel>
                <AlertDialogAction
                  onClick={() => void knowledgeBase.clear()}
                  className="bg-destructive text-white hover:bg-destructive/90"
                >
                  Clear everything
                </AlertDialogAction>
              </AlertDialogFooter>
            </AlertDialogContent>
          </AlertDialog>
        </div>

        {/* Usage */}
        <div className="border-t border-sidebar-border px-5 py-5">
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium uppercase tracking-wider text-muted-foreground">Device Usage</span>
              <span className="text-xs font-mono text-primary">{Math.round(usagePercentage * 100)}%</span>
            </div>
            <Progress value={Math.min(usagePercentage * 100, 100)} className="h-2" aria-label="Token usage" />
            <p className="text-xs text-muted-foreground">
              <span className="font-mono text-sidebar-foreground">{currentDeviceTokens.toLocaleString()}</span> /{' '}
              {tokenLimit.toLocaleString()} Tokens
            </p>
            {usagePercentage >= 0.85 && usagePercentage < 1.0 && (
              <p className="flex items-center gap-1.5 text-xs font-medium text-amber-400">
                <AlertTriangle className="size-3.5" /> Approaching the demo limit
              </p>
            )}
            {usagePercentage >= 1.0 && (
              <p className="flex items-center gap-1.5 text-xs font-medium text-destructive">
                <AlertTriangle className="size-3.5" /> Demo limit reached
              </p>
            )}
          </div>
        </div>
      </aside>
    </>
  )
}

export function ChatArea({
  ragEnabled,
  selectedModel,
  currentDeviceTokens,
  setCurrentDeviceTokens,
  tokenLimit,
  setTokenLimit,
  deviceId,
  resetSignal,
  knowledgeBase,
  voiceMaxSeconds,
  onOpenSidebar,
}: ChatAreaProps) {
  const [messages, setMessages] = useState<Message[]>([])
  const [inputValue, setInputValue] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [apiReady, setApiReady] = useState<boolean | null>(null)
  const [citation, setCitation] = useState<CitationTarget | null>(null)
  const openCitation = useCallback<OpenCitation>((source, claim) => setCitation({ source, claim }), [])
  const closeCitation = useCallback(() => setCitation(null), [])
  const messagesEndRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)
  const hasInitializedResetRef = useRef(false)
  // Set while an answer is being written, so it can be stopped.
  const answerRef = useRef<AbortController | null>(null)
  const { addedDocument } = knowledgeBase
  // The text lands in the box, not in the chat, so mistakes can be fixed first.
  const voice = useVoiceInput(voiceMaxSeconds, (text) => {
    setInputValue((current) => (current.trim() ? `${current.trimEnd()} ${text}` : text))
    requestAnimationFrame(() => inputRef.current?.focus())
  })
  const recording = voice.state === 'recording'

  useEffect(() => {
    const savedChat = localStorage.getItem('chat_history')
    if (!savedChat) return
    try {
      const parsed = JSON.parse(savedChat) as Message[]
      if (Array.isArray(parsed)) setMessages(parsed.filter((m) => !m.pending))
    } catch {
      localStorage.removeItem('chat_history')
    }
  }, [])

  // Real connection status instead of a hard-coded green dot.
  useEffect(() => {
    let cancelled = false
    const ping = () => checkReady().then((ok) => !cancelled && setApiReady(ok))
    void ping()
    const timer = setInterval(ping, 30000)
    return () => {
      cancelled = true
      clearInterval(timer)
    }
  }, [])

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  useEffect(() => {
    localStorage.setItem('chat_history', JSON.stringify(messages.filter((m) => !m.pending)))
  }, [messages])

  useEffect(() => {
    if (!hasInitializedResetRef.current) {
      hasInitializedResetRef.current = true
      return
    }
    answerRef.current?.abort()
    setMessages([])
    setCitation(null)
  }, [resetSignal])

  const refreshUsage = useCallback(
    () =>
      getUsage()
        .then((usage) => setCurrentDeviceTokens(usage.tokens_used))
        .catch((error) => console.error('Could not load usage:', error)),
    [setCurrentDeviceTokens]
  )

  // Introduce a new upload with its summary and a few questions to ask.
  useEffect(() => {
    if (!addedDocument) return
    void refreshUsage() // reading images and writing the summary used some tokens
    const overview = overviewOf(addedDocument)
    if (!overview) return
    const id = `overview-${overview.docId}`
    setMessages((prev) =>
      prev.some((m) => m.id === id) ? prev : [...prev, { id, role: 'assistant', content: overview.summary, overview }]
    )
  }, [addedDocument, refreshUsage])

  const cancelVoice = voice.cancel
  useEffect(() => {
    if (!recording) return
    const onKeyDown = (e: KeyboardEvent) => e.key === 'Escape' && cancelVoice()
    document.addEventListener('keydown', onKeyDown)
    return () => document.removeEventListener('keydown', onKeyDown)
  }, [recording, cancelVoice])

  // Auto-grow the textarea up to a few lines. Recording controls make it narrower.
  useEffect(() => {
    const el = inputRef.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`
  }, [inputValue, recording])

  const updateMessage = (id: string, patch: (m: Message) => Partial<Message>) =>
    setMessages((prev) => prev.map((m) => (m.id === id ? { ...m, ...patch(m) } : m)))

  const handleSendMessage = async (text: string = inputValue, compare?: [string, string]) => {
    if (loading || !text.trim()) return

    if (currentDeviceTokens >= tokenLimit) {
      setError(`Demo limit reached: this device has used its ${tokenLimit.toLocaleString()} tokens for today. It resets at midnight UTC.`)
      return
    }
    if (!deviceId) {
      setError('Your session is still starting. Please wait a second and try again.')
      return
    }

    const userMessage = text.trim()
    const history: HistoryTurn[] = messages
      .filter((m) => !m.pending && !m.overview && m.content)
      .slice(-HISTORY_MESSAGES)
      .map((m) => ({ role: m.role, content: m.content }))
    const assistantId = newId()
    let raw = ''
    let streamedThoughts = ''
    const answer = new AbortController()
    answerRef.current = answer

    // Comparing from the dialog keeps what's typed in the box.
    if (!compare) setInputValue('')
    setError(null)
    setLoading(true)
    setMessages((prev) => [
      ...prev,
      { id: newId(), role: 'user', content: userMessage },
      { id: assistantId, role: 'assistant', content: '', pending: true },
    ])

    try {
      const response = await streamChatMessage(
        userMessage,
        selectedModel,
        ragEnabled,
        history,
        {
          onSources: (sources) => updateMessage(assistantId, () => ({ sources })),
          onThought: (text) => {
            streamedThoughts += text
            updateMessage(assistantId, () => ({ thoughtProcess: streamedThoughts }))
          },
          onDelta: (text) => {
            raw += text
            const { text: visible, thoughts } = splitThinking(raw)
            updateMessage(assistantId, () => ({
              content: visible,
              thoughtProcess: thoughts || streamedThoughts || undefined,
            }))
          },
        },
        answer.signal,
        compare
      )

      updateMessage(assistantId, () => ({
        content: response.text,
        thoughtProcess: response.thought_process ?? undefined,
        sources: response.sources ?? [],
        modelSwitch:
          response.model_id && response.model_id !== selectedModel
            ? { from: selectedModel, to: response.model_id }
            : undefined,
        comparison: response.comparison,
        pending: false,
      }))
      setCurrentDeviceTokens((prev) => response.tokens_used_total ?? prev + response.tokens_used_this_turn)
      if (response.token_limit) setTokenLimit(response.token_limit)
    } catch (err: unknown) {
      if (answer.signal.aborted) {
        // Stopped on purpose: keep what was written. The server counts it a moment later.
        updateMessage(assistantId, () => ({ pending: false, stopped: true }))
        setTimeout(() => void refreshUsage(), 1500)
        return
      }
      setMessages((prev) => prev.filter((m) => m.id !== assistantId || m.content))
      updateMessage(assistantId, () => ({ pending: false }))
      const message = errorMessage(err, 'Something went wrong. Please try again.')
      setError(message)
      if (err instanceof ApiError && err.status === 403) setCurrentDeviceTokens(tokenLimit)
    } finally {
      answerRef.current = null
      setLoading(false)
      requestAnimationFrame(() => inputRef.current?.focus())
    }
  }

  const isLimitReached = currentDeviceTokens >= tokenLimit
  // Not always the last message: an upload can finish while an answer is being written.
  const pendingMessage = messages.find((m) => m.pending)
  const waitingForFirstToken = loading && pendingMessage && !pendingMessage.content

  const overviewHint = (docId: string) => {
    if (knowledgeBase.documentsLoaded && !knowledgeBase.documents.some((d) => d.doc_id === docId)) {
      return 'This document was removed, so its questions are turned off.'
    }
    return ragEnabled ? null : 'Turn on RAG mode to ask about this document.'
  }

  return (
    <main className={cn('flex h-dvh flex-col md:ml-72', citation && 'xl:mr-[min(44rem,45vw)]')}>
      {/* Header */}
      <header className="flex items-center justify-between gap-3 border-b border-border px-4 py-3 md:px-6 md:py-4">
        <div className="flex min-w-0 items-center gap-2">
          <Button
            variant="ghost"
            size="icon"
            onClick={onOpenSidebar}
            className="-ml-2 md:hidden"
            aria-label="Open menu"
            aria-controls="app-sidebar"
          >
            <Menu className="size-5" />
          </Button>
          <div className="min-w-0">
            <h2 className="truncate text-base font-semibold text-foreground md:text-lg">Multimodal Chat</h2>
            <p className="hidden text-sm text-muted-foreground sm:block">Interact with your documents using AI</p>
          </div>
        </div>
        <div className="flex shrink-0 items-center gap-2" role="status" aria-live="polite">
          <div
            className={`size-2 rounded-full ${
              apiReady === null ? 'bg-muted-foreground' : apiReady ? 'animate-pulse bg-green-500' : 'bg-destructive'
            }`}
          />
          <span className="text-xs text-muted-foreground">
            {apiReady === null ? 'Connecting...' : apiReady ? 'Connected' : 'API unavailable'}
          </span>
        </div>
      </header>

      {/* Error Banner */}
      {error && (
        <div role="alert" className="border-b border-destructive/20 bg-destructive/10 px-4 py-3 text-sm text-destructive md:px-6">
          {error}
        </div>
      )}

      {/* Chat Messages */}
      <div className="flex-1 overflow-y-auto px-4 py-6 md:px-6">
        {messages.length === 0 ? (
          <EmptyState
            ragEnabled={ragEnabled}
            knowledgeBase={knowledgeBase}
            disabled={loading || isLimitReached}
            onPrompt={(prompt) => void handleSendMessage(prompt)}
          />
        ) : (
          <div className="mx-auto max-w-3xl space-y-6" aria-live="polite">
            {messages.map((msg) =>
              msg.role === 'user' ? (
                <div key={msg.id} className="flex justify-end">
                  <div className="max-w-[85%] whitespace-pre-wrap break-words rounded-2xl rounded-br-md bg-secondary px-4 py-3 text-sm leading-relaxed text-secondary-foreground sm:max-w-md">
                    {msg.content}
                  </div>
                </div>
              ) : msg.overview ? (
                <DocumentOverviewCard
                  key={msg.id}
                  overview={msg.overview}
                  disabled={loading || isLimitReached}
                  hint={overviewHint(msg.overview.docId)}
                  onAsk={(question) => void handleSendMessage(question)}
                />
              ) : msg.pending && !msg.content && !msg.thoughtProcess ? null : (
                <div key={msg.id} className="flex justify-start">
                  <AssistantMessage message={msg} onOpenCitation={openCitation} />
                </div>
              )
            )}

            {waitingForFirstToken && !pendingMessage?.thoughtProcess && (
              <div className="flex justify-start">
                <div className="flex items-center gap-2 rounded-lg border border-border bg-card px-3 py-2 text-sm text-muted-foreground">
                  <Loader2 className="size-4 animate-spin" />
                  <span>{ragEnabled ? 'Searching your documents...' : 'Thinking...'}</span>
                </div>
              </div>
            )}

            <div ref={messagesEndRef} />
          </div>
        )}
      </div>

      {/* Input Area */}
      <div className="sticky bottom-0 border-t border-border bg-background px-4 py-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] md:px-6 md:py-4">
        <div className="mx-auto max-w-3xl">
          {isLimitReached && (
            <div className="mb-3 flex flex-col gap-3 rounded-lg border border-primary/30 bg-primary/10 px-4 py-3 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <p className="text-sm font-medium text-foreground">You&apos;ve reached today&apos;s demo limit for this device. It resets at midnight UTC.</p>
                <p className="text-xs text-muted-foreground">Want to see more, or hear how it was built?</p>
              </div>
              <Button asChild size="sm" className="shrink-0">
                <a href={CONTACT_URL} target="_blank" rel="noopener noreferrer">
                  <Mail />
                  Get in touch
                </a>
              </Button>
            </div>
          )}
          <div className="flex items-end gap-3 rounded-xl border border-border bg-card px-4 py-3">
            <label htmlFor="chat-input" className="sr-only">
              Message
            </label>
            <textarea
              id="chat-input"
              ref={inputRef}
              rows={1}
              value={inputValue}
              onChange={(e) => setInputValue(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                  e.preventDefault()
                  void handleSendMessage()
                }
              }}
              placeholder={isLimitReached ? 'Demo limit reached.' : 'Ask about your documents...'}
              disabled={isLimitReached}
              className="max-h-40 flex-1 resize-none bg-transparent py-1.5 text-sm text-foreground placeholder:text-muted-foreground focus:outline-none disabled:opacity-50"
            />
            {recording && (
              <>
                <span className="flex h-9 shrink-0 items-center gap-2 font-mono text-xs text-muted-foreground" aria-hidden="true">
                  <span className="size-2 animate-pulse rounded-full bg-destructive motion-reduce:animate-none" />
                  {formatSeconds(voice.seconds)}
                  <span className="hidden sm:inline">/ {formatSeconds(voiceMaxSeconds ?? 0)}</span>
                </span>
                <Button variant="ghost" size="icon" onClick={voice.cancel} className="size-9 shrink-0" aria-label="Cancel recording">
                  <X className="size-4" />
                </Button>
              </>
            )}
            {ragEnabled && !recording && knowledgeBase.documents.length > 1 && (
              <CompareDialog
                documents={knowledgeBase.documents}
                disabled={loading || isLimitReached || !deviceId}
                onCompare={(message, ids) => void handleSendMessage(message, ids)}
              />
            )}
            {voice.available && (
              <Button
                variant={recording ? 'destructive' : 'ghost'}
                size="icon"
                onClick={() => (recording ? voice.stop() : void voice.start())}
                disabled={!recording && (voice.state !== 'idle' || voice.paused || isLimitReached || !deviceId)}
                className="size-9 shrink-0"
                aria-label={recording ? 'Stop recording' : 'Ask by voice'}
                title={recording ? 'Stop recording' : 'Ask by voice'}
              >
                {recording ? (
                  <Square className="size-4 fill-current" />
                ) : voice.state === 'idle' ? (
                  <Mic className="size-4" />
                ) : (
                  <Loader2 className="size-4 animate-spin" />
                )}
              </Button>
            )}
            <Button
              size="icon"
              onClick={() => (loading ? answerRef.current?.abort() : void handleSendMessage())}
              disabled={!loading && (isLimitReached || !inputValue.trim())}
              className="size-9 shrink-0"
              aria-label={loading ? 'Stop answer' : 'Send message'}
              title={loading ? 'Stop answer' : undefined}
            >
              {loading ? <Square className="size-4 fill-current" /> : <Send className="size-4" />}
            </Button>
          </div>
          <div role="status" className="text-center text-xs">
            {voice.error ? (
              <p className="mt-2 text-amber-400">{voice.error}</p>
            ) : voice.state === 'starting' ? (
              <p className="mt-2 text-muted-foreground">Allow microphone access to start recording.</p>
            ) : recording ? (
              <p className="mt-2 text-muted-foreground">Listening. Your recording is sent to Groq to be turned into text.</p>
            ) : voice.state === 'transcribing' ? (
              <p className="mt-2 text-muted-foreground">Turning your recording into text...</p>
            ) : (
              <p className="mt-2 hidden text-muted-foreground sm:block">Enter to send, Shift+Enter for a new line</p>
            )}
          </div>
        </div>
      </div>

      {citation && <PdfViewer target={citation} onClose={closeCitation} />}
    </main>
  )
}

function AssistantMessage({ message, onOpenCitation }: { message: Message; onOpenCitation: OpenCitation }) {
  // Each message keeps its own open/closed state.
  const [thoughtsOpen, setThoughtsOpen] = useState(false)
  const [sourcesOpen, setSourcesOpen] = useState(false)
  const sources = message.sources ?? []

  return (
    <div className="w-full min-w-0 space-y-3">
      {message.thoughtProcess && (
        <Collapsible open={thoughtsOpen} onOpenChange={setThoughtsOpen}>
          <CollapsibleTrigger asChild>
            <button className="-ml-2 flex items-center gap-2 rounded-lg px-2 py-1 text-xs text-muted-foreground transition-colors hover:bg-muted">
              {message.pending && !message.content ? <Loader2 className="size-3.5 animate-spin" /> : <Brain className="size-3.5" />}
              {message.pending && !message.content ? 'Thinking...' : 'Thought process'}
              {thoughtsOpen ? <ChevronUp className="size-3.5" /> : <ChevronDown className="size-3.5" />}
            </button>
          </CollapsibleTrigger>
          <CollapsibleContent className="mt-2">
            <div className="rounded-lg border border-border bg-muted/50 px-4 py-3">
              <p className="font-mono text-xs text-muted-foreground leading-relaxed whitespace-pre-wrap">
                {message.thoughtProcess}
              </p>
            </div>
          </CollapsibleContent>
        </Collapsible>
      )}
      {message.comparison && (
        <p className="flex items-start gap-2 text-xs text-muted-foreground">
          <GitCompareArrows className="mt-px size-3.5 shrink-0 text-primary" aria-hidden="true" />
          <span className="min-w-0 break-words">Comparing {message.comparison.documents.join(' and ')}</span>
        </p>
      )}
      {message.content && (
        <div className={MARKDOWN_CLASSES}>
          <CitedMarkdown sources={sources} onOpen={onOpenCitation}>
            {message.content}
          </CitedMarkdown>
          {message.pending && <span className="ml-0.5 inline-block h-4 w-1.5 animate-pulse bg-primary align-middle" />}
        </div>
      )}
      {message.modelSwitch && (
        <p className="flex items-start gap-2 px-2 text-xs text-muted-foreground">
          <ArrowLeftRight className="mt-px size-3.5 shrink-0" aria-hidden="true" />
          {modelName(message.modelSwitch.from)} wasn&apos;t available, so {modelName(message.modelSwitch.to)} answered.
        </p>
      )}
      {message.comparison?.note && (
        <p className="flex items-start gap-2 text-xs leading-relaxed text-amber-400">
          <AlertTriangle className="mt-0.5 size-3.5 shrink-0" aria-hidden="true" />
          <span className="min-w-0">{message.comparison.note}</span>
        </p>
      )}
      {message.stopped && <p className="text-xs text-muted-foreground">You stopped this answer.</p>}
      {sources.length > 0 && !message.pending && (
        <Collapsible open={sourcesOpen} onOpenChange={setSourcesOpen}>
          <CollapsibleTrigger asChild>
            <button className="flex items-center gap-2 rounded-lg px-2 py-1 text-xs text-muted-foreground transition-colors hover:bg-muted">
              <FileText className="size-3.5" />
              {sources.length} source{sources.length === 1 ? '' : 's'}
              {sourcesOpen ? <ChevronUp className="size-3.5" /> : <ChevronDown className="size-3.5" />}
            </button>
          </CollapsibleTrigger>
          <CollapsibleContent className="mt-2 space-y-2">
            {sources.map((source) => (
              <div key={source.id} className="rounded-lg border border-border bg-muted/40 px-3 py-2">
                <div className="mb-1 flex items-center justify-between gap-2 text-xs text-muted-foreground">
                  <span className="font-medium text-foreground">
                    [{source.id}] {source.kind === 'figure' && 'Image in '}
                    {source.file_name ?? 'Document'}
                    {source.page != null && `, page ${source.page}`}
                  </span>
                  <button
                    type="button"
                    onClick={() => onOpenCitation(source, '')}
                    className="shrink-0 rounded px-1.5 py-0.5 font-medium text-primary hover:bg-primary/10 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  >
                    {isPdf(source) ? 'Open page' : 'Open excerpt'}
                  </button>
                </div>
                {source.image && (
                  // eslint-disable-next-line @next/next/no-img-element -- data URL thumbnail
                  <img
                    src={source.image}
                    alt={`Image from ${source.file_name ?? 'the document'}${source.page != null ? `, page ${source.page}` : ''}`}
                    className="mb-2 max-h-48 rounded-md border border-border object-contain"
                  />
                )}
                <p className="whitespace-pre-wrap text-xs leading-relaxed text-muted-foreground">{source.text}</p>
              </div>
            ))}
          </CollapsibleContent>
        </Collapsible>
      )}
    </div>
  )
}

function EmptyState({
  ragEnabled,
  knowledgeBase,
  disabled,
  onPrompt,
}: {
  ragEnabled: boolean
  knowledgeBase: KnowledgeBase
  disabled: boolean
  onPrompt: (prompt: string) => void
}) {
  const { documents, uploading, uploadingName } = knowledgeBase
  const hasSample = documents.some((doc) => doc.file_name === SAMPLE_DOCUMENT.fileName)
  const loadingSample = uploading && uploadingName === SAMPLE_DOCUMENT.fileName
  const needsDocument = ragEnabled && documents.length === 0
  // Questions written for the newest documents, when there are any.
  const ownQuestions = [...documents].reverse().flatMap((doc) => doc.questions ?? []).slice(0, 4)
  const documentPrompts = hasSample ? SAMPLE_PROMPTS : ownQuestions.length > 0 ? ownQuestions : DOCUMENT_PROMPTS
  const ragPrompts = documents.length === 2 ? [COMPARE_PROMPT, ...documentPrompts.slice(0, 3)] : documentPrompts
  const prompts = ragEnabled ? ragPrompts : DIRECT_PROMPTS

  return (
    <div className="flex min-h-full items-center justify-center">
      <div className="w-full max-w-2xl py-6 text-center">
        <div className="mx-auto mb-4 flex size-12 items-center justify-center rounded-xl bg-primary/10">
          <Sparkles className="size-6 text-primary" />
        </div>
        <h3 className="text-xl font-semibold text-foreground">
          {ragEnabled ? 'Ask questions about your documents' : 'Chat with the model'}
        </h3>
        <p className="mx-auto mt-2 max-w-md text-sm text-muted-foreground">
          {ragEnabled
            ? 'Upload a PDF, Office file or image and get answers grounded in it, with page numbers and the images it used.'
            : 'RAG mode is off, so answers come straight from the model without your documents.'}
        </p>

        {needsDocument ? (
          <div className="mx-auto mt-6 max-w-md rounded-xl border border-border bg-card p-5 text-left">
            <div className="flex items-start gap-3">
              <div className="flex size-9 shrink-0 items-center justify-center rounded-lg bg-primary/10">
                <FileText className="size-4 text-primary" />
              </div>
              <div className="min-w-0">
                <p className="text-sm font-medium text-foreground">No document handy?</p>
                <p className="mt-1 text-xs text-muted-foreground">
                  Try a short sample: a fictional coffee company&apos;s annual report with a table and a revenue chart.
                </p>
              </div>
            </div>
            <div className="mt-4 flex flex-col gap-2 sm:flex-row">
              <Button onClick={() => void knowledgeBase.uploadSample()} disabled={uploading} className="flex-1">
                {loadingSample ? <Loader2 className="animate-spin" /> : <Sparkles />}
                {loadingSample ? 'Indexing the sample...' : 'Try the sample report'}
              </Button>
              <Button variant="outline" asChild className="flex-1">
                <a href={SAMPLE_DOCUMENT.url} target="_blank" rel="noopener noreferrer">
                  <FileText />
                  Preview it
                </a>
              </Button>
            </div>
            <p className="mt-3 text-xs text-muted-foreground">
              Or upload your own from the <span className="hidden md:inline">sidebar</span>
              <span className="md:hidden">menu</span>.
            </p>
          </div>
        ) : (
          <div className="mt-6 grid gap-2 text-left sm:grid-cols-2">
            {prompts.map((prompt) => (
              <button
                key={prompt}
                type="button"
                onClick={() => onPrompt(prompt)}
                disabled={disabled}
                className="rounded-xl border border-border bg-card px-4 py-3 text-left text-sm text-card-foreground transition-colors hover:border-primary/50 hover:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-50"
              >
                {prompt}
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
