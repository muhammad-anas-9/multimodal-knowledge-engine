'use client'

import { useEffect, useRef, useState, type ChangeEvent, type Dispatch, type SetStateAction } from 'react'
import { Brain, ChevronDown, ChevronUp, FileText, UploadCloud, Trash2, Sparkles, Send, Loader2, X } from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import { Button } from '@/components/ui/button'
import { Progress } from '@/components/ui/progress'
import { Switch } from '@/components/ui/switch'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from '@/components/ui/collapsible'
import {
  sendChatMessage,
  uploadDocument,
  clearKnowledgeBase,
  listDocuments,
  deleteDocument,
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
}

// How many earlier messages to send so follow-up questions have context.
// The server trims this further to its own budget.
const HISTORY_MESSAGES = 6

function newId() {
  return typeof crypto !== 'undefined' && 'randomUUID' in crypto
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(36).slice(2)}`
}

const PORTFOLIO_LIMIT = 50000
// Keep in sync with ALLOWED_UPLOAD_EXTENSIONS on the backend.
const UPLOAD_ACCEPT = '.pdf,.docx,.pptx,.xlsx,.csv,.txt,.md,.html,.png,.jpg,.jpeg,.webp'
const MODEL_OPTIONS = [
  { id: 'openai/gpt-oss-120b', label: 'GPT-OSS 120B (Reasoning)', dot: 'bg-green-500' },
  { id: 'qwen/qwen3.8-27b', label: 'Qwen 3.8 27B', dot: 'bg-amber-500' },
  { id: 'openai/gpt-oss-20b', label: 'GPT-OSS 20B (Fast)', dot: 'bg-blue-500' },
  { id: 'allam-2-7b', label: 'ALLaM 2 7B', dot: 'bg-violet-500' },
] as const

type SetState<T> = Dispatch<SetStateAction<T>>

interface SidebarProps {
  ragEnabled: boolean
  setRagEnabled: SetState<boolean>
  selectedModel: string
  setSelectedModel: SetState<string>
  currentDeviceTokens: number
  deviceId: string
  onKnowledgeBaseCleared: () => void
}

interface ChatAreaProps {
  ragEnabled: boolean
  selectedModel: string
  currentDeviceTokens: number
  setCurrentDeviceTokens: SetState<number>
  deviceId: string
  resetSignal: number
}

export function Sidebar({
  ragEnabled,
  setRagEnabled,
  selectedModel,
  setSelectedModel,
  currentDeviceTokens,
  deviceId,
  onKnowledgeBaseCleared,
}: SidebarProps) {
  const [uploading, setUploading] = useState(false)
  const [clearing, setClearing] = useState(false)
  const [uploadStatus, setUploadStatus] = useState<UploadJob['status'] | null>(null)
  const [documents, setDocuments] = useState<IndexedDocument[]>([])
  const [deletingId, setDeletingId] = useState<string | null>(null)
  const [uploadError, setUploadError] = useState<string | null>(null)
  const [uploadNotice, setUploadNotice] = useState<string | null>(null)

  useEffect(() => {
    if (!deviceId) return
    listDocuments()
      .then(setDocuments)
      .catch((error) => console.error('Could not load documents:', error))
  }, [deviceId])
  const fileInputRef = useRef<HTMLInputElement>(null)
  const usagePercentage = currentDeviceTokens / PORTFOLIO_LIMIT

  const handleFileSelect = async (file: File) => {
    setUploading(true)
    try {
      if (!deviceId) {
        throw new Error('Missing device ID. Refresh and try again.')
      }
      setUploadError(null)
      setUploadNotice(null)
      const result = await uploadDocument(file, setUploadStatus)
      setUploadNotice(
        result.status === 'duplicate'
          ? `${result.document.file_name} is already in your knowledge base.`
          : `${result.document.file_name} is indexed and ready.`
      )
      setDocuments(await listDocuments())
    } catch (error) {
      console.error('Upload failed:', error)
      setUploadError(error instanceof Error ? error.message : 'Upload failed. Please try again.')
    } finally {
      setUploading(false)
      setUploadStatus(null)
      if (fileInputRef.current) {
        fileInputRef.current.value = ''
      }
    }
  }

  const handleClearKnowledgeBase = async () => {
    setClearing(true)
    try {
      if (!deviceId) {
        throw new Error('Missing device ID. Refresh and try again.')
      }
      setUploadError(null)
      await clearKnowledgeBase()
      localStorage.removeItem('chat_history')
      setDocuments([])
      setUploadNotice(null)
      onKnowledgeBaseCleared()
    } catch (error) {
      console.error('Clear failed:', error)
      setUploadError(error instanceof Error ? error.message : 'Could not clear the knowledge base.')
    } finally {
      setClearing(false)
    }
  }

  const handleDeleteDocument = async (doc: IndexedDocument) => {
    setDeletingId(doc.doc_id)
    setUploadError(null)
    try {
      await deleteDocument(doc.doc_id)
      setDocuments((prev) => prev.filter((d) => d.doc_id !== doc.doc_id))
    } catch (error) {
      setUploadError(error instanceof Error ? error.message : 'Could not remove the document.')
    } finally {
      setDeletingId(null)
    }
  }

  const handleFileInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (file) {
      handleFileSelect(file)
    }
  }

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
          <label className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
            Model
          </label>
          <Select value={selectedModel} onValueChange={setSelectedModel}>
            <SelectTrigger className="w-full bg-sidebar-accent border-sidebar-border">
              <SelectValue placeholder="Select model" />
            </SelectTrigger>
            <SelectContent>
              {MODEL_OPTIONS.map((model) => (
                <SelectItem key={model.id} value={model.id}>
                  <div className="flex items-center gap-2">
                    <div className={`size-2 rounded-full ${model.dot}`} />
                    {model.label}
                  </div>
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        {/* RAG Mode Toggle */}
        <div className="space-y-2">
          <label className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
            Knowledge Base
          </label>
          <div className="flex items-center justify-between rounded-lg border border-sidebar-border bg-sidebar-accent px-4 py-3">
            <div className="flex items-center gap-2">
              <Brain className="size-4 text-primary" />
              <span className="text-sm font-medium text-sidebar-foreground">RAG Mode</span>
            </div>
            <Switch checked={ragEnabled} onCheckedChange={setRagEnabled} />
          </div>
          {ragEnabled && (
            <p className="text-xs text-muted-foreground">
              Retrieval augmented generation is active
            </p>
          )}
        </div>

        {/* File Ingestion */}
        <div className="space-y-2">
          <label className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
            Document Upload
          </label>
          <input
            ref={fileInputRef}
            type="file"
            accept={UPLOAD_ACCEPT}
            onChange={handleFileInputChange}
            className="hidden"
          />
          <div
            onClick={() => fileInputRef.current?.click()}
            className="group cursor-pointer rounded-lg border-2 border-dashed border-sidebar-border bg-sidebar-accent/50 px-4 py-6 text-center transition-colors hover:border-primary/50 hover:bg-sidebar-accent"
          >
            {uploading ? (
              <Loader2 className="mx-auto size-8 animate-spin text-primary" />
            ) : (
              <UploadCloud className="mx-auto size-8 text-muted-foreground transition-colors group-hover:text-primary" />
            )}
            <p className="mt-2 text-sm font-medium text-sidebar-foreground">
              {!uploading
                ? 'Upload Document'
                : uploadStatus === 'processing'
                  ? 'Reading and indexing...'
                  : uploadStatus === 'queued'
                    ? 'Waiting to process...'
                    : 'Uploading...'}
            </p>
            <p className="mt-1 text-xs text-muted-foreground">PDF, Office, text or image, up to 20 MB</p>
          </div>
          {uploadNotice && !uploadError && <p className="text-xs text-green-500">{uploadNotice}</p>}
          {documents.length > 0 && (
            <ul className="space-y-1">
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
          {uploadError && (
            <p role="alert" className="text-xs text-destructive">
              {uploadError}
            </p>
          )}
        </div>

        {/* Clear Button */}
        <Button
          variant="outline"
          onClick={handleClearKnowledgeBase}
          disabled={clearing}
          className="w-full border-destructive/50 text-destructive hover:bg-destructive/10 hover:text-destructive"
        >
          {clearing ? (
            <Loader2 className="size-4 animate-spin mr-2" />
          ) : (
            <Trash2 className="size-4" />
          )}
          {clearing ? 'Clearing...' : 'Clear Knowledge Base'}
        </Button>
      </div>

      {/* Telemetry Dashboard */}
      <div className="border-t border-sidebar-border px-5 py-5">
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
              Device Usage
            </span>
            <span className="text-xs font-mono text-primary">{Math.round(usagePercentage * 100)}%</span>
          </div>
          <Progress value={Math.min(usagePercentage * 100, 100)} className="h-2" />
          <p className="text-xs text-muted-foreground">
            <span className="font-mono text-sidebar-foreground">{currentDeviceTokens.toLocaleString()}</span> / 50,000 Tokens
          </p>
          {usagePercentage >= 0.85 && usagePercentage < 1.0 && (
            <p className="text-xs text-amber-600 font-medium">⚠️ Approaching limit</p>
          )}
          {usagePercentage >= 1.0 && (
            <p className="text-xs text-destructive font-medium">🚨 Limit reached</p>
          )}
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
  deviceId,
  resetSignal,
}: ChatAreaProps) {
  const [messages, setMessages] = useState<Message[]>([])
  const [inputValue, setInputValue] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const messagesEndRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const hasInitializedResetRef = useRef(false)

  useEffect(() => {
    const savedChat = localStorage.getItem('chat_history')
    if (!savedChat) return

    try {
      const parsed = JSON.parse(savedChat) as Message[]
      if (Array.isArray(parsed)) {
        setMessages(parsed)
      }
    } catch {
      localStorage.removeItem('chat_history')
    }
  }, [])

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  useEffect(() => {
    localStorage.setItem('chat_history', JSON.stringify(messages))
  }, [messages])

  useEffect(() => {
    if (!hasInitializedResetRef.current) {
      hasInitializedResetRef.current = true
      return
    }
    setMessages([])
  }, [resetSignal])

  const saveTokens = (tokensThisTurn: number, serverTotal?: number) => {
    // The server is the source of truth for usage; fall back to adding locally.
    setCurrentDeviceTokens((prev) => serverTotal ?? prev + tokensThisTurn)
  }

  const handleSendMessage = async (e?: { preventDefault?: () => void; key?: string }) => {
    if (e?.key && e.key !== 'Enter') return
    if (loading || !inputValue.trim()) return

    e?.preventDefault?.()

    if (currentDeviceTokens >= PORTFOLIO_LIMIT) {
      setError('🚨 Demo limit reached! You have exhausted the 50,000 token limit for this session.')
      return
    }
    if (!deviceId) {
      setError('Device ID is not ready yet. Please wait a second and try again.')
      return
    }

    const userMessage = inputValue.trim()
    const history: HistoryTurn[] = messages
      .slice(-HISTORY_MESSAGES)
      .map((m) => ({ role: m.role, content: m.content }))
    setInputValue('')
    setError(null)
    setLoading(true)

    setMessages((prev) => [...prev, {
      id: newId(),
      role: 'user',
      content: userMessage,
    }])

    try {
      const response = await sendChatMessage(userMessage, selectedModel, ragEnabled, history)

      setMessages((prev) => [...prev, {
        id: newId(),
        role: 'assistant',
        content: response.text,
        thoughtProcess: response.thought_process ?? undefined,
        sources: response.sources ?? [],
      }])

      saveTokens(response.tokens_used_this_turn, response.tokens_used_total)
    } catch (err: unknown) {
      const errorMsg = err instanceof Error ? err.message : 'Something went wrong. Please try again.'
      setError(`⚠️ ${errorMsg}`)
    } finally {
      setLoading(false)
      requestAnimationFrame(() => {
        inputRef.current?.focus()
      })
    }
  }

  const isLimitReached = currentDeviceTokens >= PORTFOLIO_LIMIT

  return (
    <main className="ml-72 flex h-screen flex-col">
      {/* Header */}
      <header className="flex items-center justify-between border-b border-border px-6 py-4">
        <div>
          <h2 className="text-lg font-semibold text-foreground">Multimodal Chat</h2>
          <p className="text-sm text-muted-foreground">Interact with your documents using AI</p>
        </div>
        <div className="flex items-center gap-2">
          <div className="size-2 animate-pulse rounded-full bg-green-500" />
          <span className="text-xs text-muted-foreground">Connected</span>
        </div>
      </header>

      {/* Error Banner */}
      {error && (
        <div className="border-b border-destructive/20 bg-destructive/10 px-6 py-3 text-sm text-destructive">
          {error}
        </div>
      )}

      {/* Chat Messages */}
      <div className="flex-1 overflow-y-auto px-6 py-6">
        <div className="mx-auto max-w-3xl space-y-6">
          {messages.length === 0 && (
            <div className="flex h-full items-center justify-center">
              <div className="text-center">
                <Brain className="mx-auto size-12 text-muted-foreground/50 mb-3" />
                <p className="text-muted-foreground">
                  Start a conversation or upload documents to begin.
                </p>
              </div>
            </div>
          )}

          {messages.map((msg) => (
            <div key={msg.id} className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
              {msg.role === 'user' ? (
                <div className="max-w-md rounded-2xl rounded-br-md bg-secondary px-4 py-3">
                  <div className="prose prose-invert text-sm text-secondary-foreground">
                    <ReactMarkdown>{msg.content}</ReactMarkdown>
                  </div>
                </div>
              ) : (
                <AssistantMessage message={msg} />
              )}
            </div>
          ))}

          {loading && (
            <div className="flex justify-start">
              <div className="max-w-2xl space-y-3">
                <div className="flex items-center gap-2 rounded-lg border border-border bg-card px-3 py-2 text-sm text-muted-foreground">
                  <Loader2 className="size-4 animate-spin" />
                  <span>Thinking...</span>
                </div>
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
          <div className="flex items-center gap-3 rounded-xl border border-border bg-card px-4 py-3">
            <input
              ref={inputRef}
              type="text"
              value={inputValue}
              onChange={(e) => setInputValue(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  handleSendMessage(e)
                }
              }}
              placeholder={isLimitReached ? 'Demo limit reached.' : 'Message the Multimodal Engine...'}
              disabled={loading || isLimitReached}
              className="flex-1 bg-transparent text-sm text-foreground placeholder:text-muted-foreground focus:outline-none disabled:opacity-50"
            />
            <Button
              size="icon"
              onClick={() => {
                void handleSendMessage()
              }}
              disabled={loading || isLimitReached || !inputValue.trim()}
              className="size-9 shrink-0"
            >
              {loading ? (
                <Loader2 className="size-4 animate-spin" />
              ) : (
                <Send className="size-4" />
              )}
              <span className="sr-only">Send message</span>
            </Button>
          </div>
          <p className="mt-2 text-center text-xs text-muted-foreground">
            Press Enter to send
          </p>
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
              <Brain className="size-4" />
              AI Thought Process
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
      <div className="rounded-2xl rounded-bl-md border border-border bg-card px-4 py-3">
        <div className="prose prose-invert text-sm leading-relaxed text-card-foreground">
          <ReactMarkdown>{message.content}</ReactMarkdown>
        </div>
      </div>
      {sources.length > 0 && (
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
                    [{source.id}] {source.file_name ?? 'Document'}
                    {source.page != null && `, page ${source.page}`}
                  </span>
                  {source.score != null && <span className="font-mono">{source.score.toFixed(2)}</span>}
                </div>
                <p className="whitespace-pre-wrap text-xs leading-relaxed text-muted-foreground">{source.text}</p>
              </div>
            ))}
          </CollapsibleContent>
        </Collapsible>
      )}
    </div>
  )
}
