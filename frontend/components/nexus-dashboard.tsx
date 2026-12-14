'use client'

import {
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
  type Dispatch,
  type DragEvent,
  type SetStateAction,
} from 'react'
import { Brain, ChevronDown, ChevronUp, FileText, UploadCloud, Trash2, Sparkles, Send, Loader2, X } from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import { toast } from 'sonner'
import { Button } from '@/components/ui/button'
import { Progress } from '@/components/ui/progress'
import { Switch } from '@/components/ui/switch'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import {
  ApiError,
  checkReady,
  clearKnowledgeBase,
  deleteDocument,
  listDocuments,
  streamChatMessage,
  uploadDocument,
  type HistoryTurn,
  type IndexedDocument,
  type Source,
  type UploadJob,
} from '@/lib/api'

interface Message {
  id: string
  role: 'user' | 'assistant'
  content: string
  thoughtProcess?: string
  sources?: Source[]
  pending?: boolean
}

// How many earlier messages to send so follow-up questions have context.
// The server trims this further to its own budget.
const HISTORY_MESSAGES = 6
// Keep in sync with ALLOWED_UPLOAD_EXTENSIONS on the backend.
const UPLOAD_ACCEPT = '.pdf,.docx,.pptx,.xlsx,.csv,.txt,.md,.html,.png,.jpg,.jpeg,.webp'
const MODEL_LABELS: Record<string, { label: string; dot: string }> = {
  'openai/gpt-oss-120b': { label: 'GPT-OSS 120B (Reasoning)', dot: 'bg-green-500' },
  'qwen/qwen3.8-27b': { label: 'Qwen 3.8 27B', dot: 'bg-amber-500' },
  'openai/gpt-oss-20b': { label: 'GPT-OSS 20B (Fast)', dot: 'bg-blue-500' },
  'allam-2-7b': { label: 'ALLaM 2 7B', dot: 'bg-violet-500' },
}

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

const errorMessage = (error: unknown, fallback: string) => (error instanceof Error ? error.message : fallback)

type SetState<T> = Dispatch<SetStateAction<T>>

interface SidebarProps {
  models: string[]
  ragEnabled: boolean
  setRagEnabled: SetState<boolean>
  selectedModel: string
  setSelectedModel: SetState<string>
  currentDeviceTokens: number
  tokenLimit: number
  deviceId: string
  onKnowledgeBaseCleared: () => void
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
}

export function Sidebar({
  models,
  ragEnabled,
  setRagEnabled,
  selectedModel,
  setSelectedModel,
  currentDeviceTokens,
  tokenLimit,
  deviceId,
  onKnowledgeBaseCleared,
}: SidebarProps) {
  const [uploading, setUploading] = useState(false)
  const [uploadStatus, setUploadStatus] = useState<UploadJob['status'] | null>(null)
  const [dragging, setDragging] = useState(false)
  const [clearing, setClearing] = useState(false)
  const [documents, setDocuments] = useState<IndexedDocument[]>([])
  const [deletingId, setDeletingId] = useState<string | null>(null)
  const [uploadError, setUploadError] = useState<string | null>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const usagePercentage = tokenLimit > 0 ? currentDeviceTokens / tokenLimit : 0

  useEffect(() => {
    if (!deviceId) return
    listDocuments()
      .then(setDocuments)
      .catch((error) => console.error('Could not load documents:', error))
  }, [deviceId])

  const handleFileSelect = async (file: File) => {
    if (uploading) return
    setUploading(true)
    setUploadError(null)
    try {
      if (!deviceId) throw new Error('Your session is still starting. Please try again in a moment.')
      const result = await uploadDocument(file, setUploadStatus)
      if (result.status === 'duplicate') {
        toast.info(`${result.document.file_name} is already in your knowledge base.`)
      } else {
        toast.success(`${result.document.file_name} is indexed and ready.`)
      }
      setDocuments(await listDocuments())
    } catch (error) {
      const message = errorMessage(error, 'Upload failed. Please try again.')
      setUploadError(message)
      toast.error(message)
    } finally {
      setUploading(false)
      setUploadStatus(null)
      if (fileInputRef.current) fileInputRef.current.value = ''
    }
  }

  const handleClearKnowledgeBase = async () => {
    setClearing(true)
    setUploadError(null)
    try {
      if (!deviceId) throw new Error('Your session is still starting. Please try again in a moment.')
      await clearKnowledgeBase()
      localStorage.removeItem('chat_history')
      setDocuments([])
      onKnowledgeBaseCleared()
      toast.success('Knowledge base cleared.')
    } catch (error) {
      toast.error(errorMessage(error, 'Could not clear the knowledge base.'))
    } finally {
      setClearing(false)
    }
  }

  const handleDeleteDocument = async (doc: IndexedDocument) => {
    setDeletingId(doc.doc_id)
    try {
      await deleteDocument(doc.doc_id)
      setDocuments((prev) => prev.filter((d) => d.doc_id !== doc.doc_id))
      toast.success(`Removed ${doc.file_name}.`)
    } catch (error) {
      toast.error(errorMessage(error, 'Could not remove the document.'))
    } finally {
      setDeletingId(null)
    }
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
      : 'Upload Document'
    : uploadStatus === 'processing'
      ? 'Reading and indexing...'
      : uploadStatus === 'queued'
        ? 'Waiting to process...'
        : 'Uploading...'

  return (
    <aside className="fixed left-0 top-0 z-40 flex h-screen w-72 flex-col border-r border-sidebar-border bg-sidebar">
      {/* App Title */}
      <div className="flex items-center gap-3 border-b border-sidebar-border px-5 py-5">
        <div className="flex size-9 items-center justify-center rounded-lg bg-primary/10">
          <Sparkles className="size-5 text-primary" />
        </div>
        <div>
          <h1 className="text-sm font-semibold text-sidebar-foreground">Multimodal RAG Assistant</h1>
          <p className="text-xs text-muted-foreground">Built by Anas</p>
        </div>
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
              Click or drop a file. PDF, Office, text or image, up to 20 MB.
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
                  className="flex items-center gap-2 rounded-md border border-sidebar-border bg-sidebar-accent/50 px-2 py-1.5 text-xs"
                >
                  <FileText className="size-3.5 shrink-0 text-muted-foreground" />
                  <span className="flex-1 truncate text-sidebar-foreground" title={doc.file_name}>
                    {doc.file_name}
                  </span>
                  <button
                    type="button"
                    onClick={() => handleDeleteDocument(doc)}
                    disabled={deletingId === doc.doc_id}
                    aria-label={`Remove ${doc.file_name}`}
                    className="rounded p-0.5 text-muted-foreground hover:text-destructive disabled:opacity-50"
                  >
                    {deletingId === doc.doc_id ? <Loader2 className="size-3.5 animate-spin" /> : <X className="size-3.5" />}
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>

        {/* Clear Button */}
        <Button
          variant="outline"
          onClick={handleClearKnowledgeBase}
          disabled={clearing}
          className="w-full border-destructive/50 text-destructive hover:bg-destructive/10 hover:text-destructive"
        >
          {clearing ? <Loader2 className="size-4 animate-spin mr-2" /> : <Trash2 className="size-4" />}
          {clearing ? 'Clearing...' : 'Clear Knowledge Base'}
        </Button>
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
            <p className="text-xs text-amber-600 font-medium">⚠️ Approaching limit</p>
          )}
          {usagePercentage >= 1.0 && <p className="text-xs text-destructive font-medium">🚨 Limit reached</p>}
        </div>
      </div>
    </aside>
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
}: ChatAreaProps) {
  const [messages, setMessages] = useState<Message[]>([])
  const [inputValue, setInputValue] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [apiReady, setApiReady] = useState<boolean | null>(null)
  const messagesEndRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)
  const hasInitializedResetRef = useRef(false)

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
    setMessages([])
  }, [resetSignal])

  // Auto-grow the textarea up to a few lines.
  useEffect(() => {
    const el = inputRef.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`
  }, [inputValue])

  const updateMessage = (id: string, patch: (m: Message) => Partial<Message>) =>
    setMessages((prev) => prev.map((m) => (m.id === id ? { ...m, ...patch(m) } : m)))

  const handleSendMessage = async () => {
    if (loading || !inputValue.trim()) return

    if (currentDeviceTokens >= tokenLimit) {
      setError(`🚨 Demo limit reached! You have used the ${tokenLimit.toLocaleString()} token limit for this device.`)
      return
    }
    if (!deviceId) {
      setError('Your session is still starting. Please wait a second and try again.')
      return
    }

    const userMessage = inputValue.trim()
    const history: HistoryTurn[] = messages
      .filter((m) => !m.pending && m.content)
      .slice(-HISTORY_MESSAGES)
      .map((m) => ({ role: m.role, content: m.content }))
    const assistantId = newId()
    let raw = ''
    let streamedThoughts = ''

    setInputValue('')
    setError(null)
    setLoading(true)
    setMessages((prev) => [
      ...prev,
      { id: newId(), role: 'user', content: userMessage },
      { id: assistantId, role: 'assistant', content: '', pending: true },
    ])

    try {
      const response = await streamChatMessage(userMessage, selectedModel, ragEnabled, history, {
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
      })

      updateMessage(assistantId, () => ({
        content: response.text,
        thoughtProcess: response.thought_process ?? undefined,
        sources: response.sources ?? [],
        pending: false,
      }))
      setCurrentDeviceTokens((prev) => response.tokens_used_total ?? prev + response.tokens_used_this_turn)
      if (response.token_limit) setTokenLimit(response.token_limit)
    } catch (err: unknown) {
      setMessages((prev) => prev.filter((m) => m.id !== assistantId || m.content))
      updateMessage(assistantId, () => ({ pending: false }))
      const message = errorMessage(err, 'Something went wrong. Please try again.')
      setError(`⚠️ ${message}`)
      if (err instanceof ApiError && err.status === 403) setCurrentDeviceTokens(tokenLimit)
    } finally {
      setLoading(false)
      requestAnimationFrame(() => inputRef.current?.focus())
    }
  }

  const isLimitReached = currentDeviceTokens >= tokenLimit
  const lastMessage = messages[messages.length - 1]
  const waitingForFirstToken = loading && lastMessage?.pending && !lastMessage.content

  return (
    <main className="ml-72 flex h-screen flex-col">
      {/* Header */}
      <header className="flex items-center justify-between border-b border-border px-6 py-4">
        <div>
          <h2 className="text-lg font-semibold text-foreground">Multimodal Chat</h2>
          <p className="text-sm text-muted-foreground">Interact with your documents using AI</p>
        </div>
        <div className="flex items-center gap-2" role="status" aria-live="polite">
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
        <div role="alert" className="border-b border-destructive/20 bg-destructive/10 px-6 py-3 text-sm text-destructive">
          {error}
        </div>
      )}

      {/* Chat Messages */}
      <div className="flex-1 overflow-y-auto px-6 py-6">
        <div className="mx-auto max-w-3xl space-y-6" aria-live="polite">
          {messages.length === 0 && (
            <div className="flex h-full items-center justify-center">
              <div className="text-center">
                <Brain className="mx-auto size-12 text-muted-foreground/50 mb-3" />
                <p className="text-muted-foreground">Start a conversation or upload documents to begin.</p>
              </div>
            </div>
          )}

          {messages.map((msg) =>
            msg.role === 'user' ? (
              <div key={msg.id} className="flex justify-end">
                <div className="max-w-md rounded-2xl rounded-br-md bg-secondary px-4 py-3">
                  <div className="prose prose-invert text-sm text-secondary-foreground whitespace-pre-wrap">
                    <ReactMarkdown>{msg.content}</ReactMarkdown>
                  </div>
                </div>
              </div>
            ) : msg.pending && !msg.content && !msg.thoughtProcess ? null : (
              <div key={msg.id} className="flex justify-start">
                <AssistantMessage message={msg} />
              </div>
            )
          )}

          {waitingForFirstToken && !lastMessage?.thoughtProcess && (
            <div className="flex justify-start">
              <div className="flex items-center gap-2 rounded-lg border border-border bg-card px-3 py-2 text-sm text-muted-foreground">
                <Loader2 className="size-4 animate-spin" />
                <span>{ragEnabled ? 'Searching your documents...' : 'Thinking...'}</span>
              </div>
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>
      </div>

      {/* Input Area */}
      <div className="sticky bottom-0 border-t border-border bg-background px-6 py-4">
        <div className="mx-auto max-w-3xl">
          {isLimitReached && (
            <div className="mb-3 rounded-lg border border-destructive/30 bg-destructive/10 px-4 py-2">
              <p className="text-sm text-destructive font-medium">
                🚨 Portfolio Demo Limit Reached! To explore further, let&apos;s schedule an interview.
              </p>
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
            <Button
              size="icon"
              onClick={() => void handleSendMessage()}
              disabled={loading || isLimitReached || !inputValue.trim()}
              className="size-9 shrink-0"
            >
              {loading ? <Loader2 className="size-4 animate-spin" /> : <Send className="size-4" />}
              <span className="sr-only">Send message</span>
            </Button>
          </div>
          <p className="mt-2 text-center text-xs text-muted-foreground">Enter to send, Shift+Enter for a new line</p>
        </div>
      </div>
    </main>
  )
}

function AssistantMessage({ message }: { message: Message }) {
  // Each message keeps its own open/closed state.
  const [thoughtsOpen, setThoughtsOpen] = useState(false)
  const [sourcesOpen, setSourcesOpen] = useState(false)
  const sources = message.sources ?? []

  return (
    <div className="max-w-2xl space-y-3">
      {message.thoughtProcess && (
        <Collapsible open={thoughtsOpen} onOpenChange={setThoughtsOpen}>
          <CollapsibleTrigger asChild>
            <button className="flex items-center gap-2 rounded-lg border border-border bg-card px-3 py-2 text-sm text-muted-foreground transition-colors hover:bg-muted">
              {message.pending && !message.content ? <Loader2 className="size-4 animate-spin" /> : <Brain className="size-4" />}
              {message.pending && !message.content ? 'Thinking...' : 'AI Thought Process'}
              {thoughtsOpen ? <ChevronUp className="size-4" /> : <ChevronDown className="size-4" />}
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
      {message.content && (
        <div className="rounded-2xl rounded-bl-md border border-border bg-card px-4 py-3">
          <div className="prose prose-invert text-sm leading-relaxed text-card-foreground">
            <ReactMarkdown>{message.content}</ReactMarkdown>
            {message.pending && <span className="ml-0.5 inline-block h-4 w-1.5 animate-pulse bg-primary align-middle" />}
          </div>
        </div>
      )}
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
                  {source.score != null && <span className="font-mono">{source.score.toFixed(2)}</span>}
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
