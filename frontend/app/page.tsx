'use client'

import { useCallback, useEffect, useState } from 'react'
import { Sidebar, ChatArea } from '@/components/nexus-dashboard'
import { useKnowledgeBase } from '@/hooks/use-knowledge-base'
import { getDeviceSession, getModels, getUsage } from '@/lib/api'

const FALLBACK_MODELS = ['openai/gpt-oss-120b', 'qwen/qwen3.8-27b', 'openai/gpt-oss-20b', 'allam-2-7b']

export default function Home() {
  const [models, setModels] = useState<string[]>(FALLBACK_MODELS)
  const [selectedModel, setSelectedModel] = useState(FALLBACK_MODELS[0])
  const [ragEnabled, setRagEnabled] = useState(true)
  const [currentDeviceTokens, setCurrentDeviceTokens] = useState(0)
  const [tokenLimit, setTokenLimit] = useState(50000)
  const [resetSignal, setResetSignal] = useState(0)
  const [deviceId, setDeviceId] = useState('')
  const [voiceMaxSeconds, setVoiceMaxSeconds] = useState<number | null>(null)
  // The sidebar is always visible on desktop; on small screens it's a drawer.
  const [sidebarOpen, setSidebarOpen] = useState(false)

  const handleCleared = useCallback(() => setResetSignal((prev) => prev + 1), [])
  const knowledgeBase = useKnowledgeBase(deviceId, handleCleared)

  useEffect(() => {
    let cancelled = false
    // The server owns the model allowlist, so the dropdown can't drift from it.
    getModels()
      .then(({ models, default: defaultModel, voice_max_seconds }) => {
        if (cancelled) return
        setVoiceMaxSeconds(voice_max_seconds ?? null)
        if (models.length === 0) return
        setModels(models)
        setSelectedModel((current) => (models.includes(current) ? current : defaultModel))
      })
      .catch((error) => console.error('Could not load models:', error))

    // The server issues the device id and a signed token, and tracks usage.
    getDeviceSession()
      .then((session) => {
        if (cancelled) return
        setDeviceId(session.deviceId)
        return getUsage().then((usage) => {
          if (cancelled) return
          setCurrentDeviceTokens(usage.tokens_used)
          setTokenLimit(usage.token_limit)
        })
      })
      .catch((error) => console.error('Could not start a device session:', error))
    return () => {
      cancelled = true
    }
  }, [])

  return (
    <div className="min-h-dvh bg-background">
      <Sidebar
        models={models}
        ragEnabled={ragEnabled}
        setRagEnabled={setRagEnabled}
        selectedModel={selectedModel}
        setSelectedModel={setSelectedModel}
        currentDeviceTokens={currentDeviceTokens}
        tokenLimit={tokenLimit}
        knowledgeBase={knowledgeBase}
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />
      <ChatArea
        ragEnabled={ragEnabled}
        selectedModel={selectedModel}
        currentDeviceTokens={currentDeviceTokens}
        setCurrentDeviceTokens={setCurrentDeviceTokens}
        tokenLimit={tokenLimit}
        setTokenLimit={setTokenLimit}
        deviceId={deviceId}
        resetSignal={resetSignal}
        knowledgeBase={knowledgeBase}
        voiceMaxSeconds={voiceMaxSeconds}
        onOpenSidebar={() => setSidebarOpen(true)}
      />
    </div>
  )
}
