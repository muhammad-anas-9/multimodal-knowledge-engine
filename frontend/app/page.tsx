'use client'

import { useEffect, useState } from 'react'
import { Sidebar, ChatArea } from '@/components/nexus-dashboard'
import { getDeviceSession, getUsage } from '@/lib/api'

export default function Home() {
  const [selectedModel, setSelectedModel] = useState('openai/gpt-oss-120b')
  const [ragEnabled, setRagEnabled] = useState(true)
  const [currentDeviceTokens, setCurrentDeviceTokens] = useState(0)
  const [resetSignal, setResetSignal] = useState(0)
  const [deviceId, setDeviceId] = useState('')

  useEffect(() => {
    let cancelled = false
    // The server issues the device id and a signed token, and tracks usage.
    getDeviceSession()
      .then((session) => {
        if (cancelled) return
        setDeviceId(session.deviceId)
        return getUsage().then((usage) => {
          if (!cancelled) setCurrentDeviceTokens(usage.tokens_used)
        })
      })
      .catch((error) => console.error('Could not start a device session:', error))
    return () => {
      cancelled = true
    }
  }, [])

  return (
    <div className="min-h-screen bg-background">
      <Sidebar
        ragEnabled={ragEnabled}
        setRagEnabled={setRagEnabled}
        selectedModel={selectedModel}
        setSelectedModel={setSelectedModel}
        currentDeviceTokens={currentDeviceTokens}
        deviceId={deviceId}
        onKnowledgeBaseCleared={() => setResetSignal((prev) => prev + 1)}
      />
      <ChatArea
        ragEnabled={ragEnabled}
        selectedModel={selectedModel}
        currentDeviceTokens={currentDeviceTokens}
        setCurrentDeviceTokens={setCurrentDeviceTokens}
        deviceId={deviceId}
        resetSignal={resetSignal}
      />
    </div>
  )
}
