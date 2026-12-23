'use client'

import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError, transcribeAudio } from '@/lib/api'

export type VoiceState = 'idle' | 'starting' | 'recording' | 'transcribing'

// Chrome, Edge and Firefox record WebM; Safari records MP4.
const MIME_TYPES = ['audio/webm;codecs=opus', 'audio/mp4', 'audio/ogg;codecs=opus']
const MIN_RECORDING_MS = 500

function microphoneError(error: unknown): string {
  const name = error instanceof DOMException ? error.name : ''
  if (name === 'NotAllowedError') return 'Microphone access is blocked. Allow it in your browser settings to ask by voice.'
  if (name === 'NotFoundError') return 'No microphone was found.'
  return "Your microphone couldn't be started. Another app may be using it."
}

/**
 * Record a short question and turn it into text. `maxSeconds` comes from the
 * server; null means voice is turned off there.
 */
export function useVoiceInput(maxSeconds: number | null, onText: (text: string) => void) {
  const [supported, setSupported] = useState(false)
  const [state, setState] = useState<VoiceState>('idle')
  const [seconds, setSeconds] = useState(0)
  const [error, setError] = useState<string | null>(null)
  // Set after a 429: voice stays off until the allowance resets.
  const [paused, setPaused] = useState(false)
  const recorderRef = useRef<MediaRecorder | null>(null)
  const pauseTimerRef = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  // Changes whenever a recording is cancelled, so late results are ignored.
  const runRef = useRef(0)
  const onTextRef = useRef(onText)

  useEffect(() => {
    onTextRef.current = onText
  }, [onText])

  useEffect(() => {
    // mediaDevices only exists on HTTPS and localhost.
    setSupported(typeof MediaRecorder !== 'undefined' && Boolean(navigator.mediaDevices?.getUserMedia))
  }, [])

  const stop = useCallback(() => {
    if (recorderRef.current?.state === 'recording') recorderRef.current.stop()
  }, [])

  const cancel = useCallback(() => {
    runRef.current += 1
    stop()
    setState('idle')
  }, [stop])

  // Release the microphone if the page goes away mid-recording.
  useEffect(
    () => () => {
      runRef.current += 1
      if (recorderRef.current?.state === 'recording') recorderRef.current.stop()
      clearTimeout(pauseTimerRef.current)
    },
    []
  )

  useEffect(() => {
    if (state !== 'recording' || !maxSeconds) return
    const startedAt = Date.now()
    const timer = setInterval(() => {
      const elapsed = (Date.now() - startedAt) / 1000
      setSeconds(Math.min(Math.floor(elapsed), maxSeconds))
      if (elapsed >= maxSeconds) stop()
    }, 200)
    return () => clearInterval(timer)
  }, [state, maxSeconds, stop])

  const send = useCallback(async (audio: Blob, run: number) => {
    setState('transcribing')
    try {
      const text = await transcribeAudio(audio)
      if (run !== runRef.current) return
      if (text) onTextRef.current(text)
      else setError("We didn't hear any speech. Please try again.")
    } catch (err) {
      if (run !== runRef.current) return
      if (err instanceof ApiError) {
        setError(err.message)
        if (err.status === 429) {
          setPaused(true)
          pauseTimerRef.current = setTimeout(
            () => {
              setPaused(false)
              setError(null)
            },
            (err.retryAfter ?? 60) * 1000
          )
        }
      } else {
        setError("Voice couldn't reach the server. You can still type your question.")
      }
    } finally {
      if (run === runRef.current) setState('idle')
    }
  }, [])

  const start = useCallback(async () => {
    if (state !== 'idle' || paused) return
    const run = ++runRef.current
    setError(null)
    setSeconds(0)
    setState('starting')
    let stream: MediaStream | null = null
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      if (run !== runRef.current) {
        stream.getTracks().forEach((track) => track.stop())
        return
      }
      const microphone = stream
      const mimeType = MIME_TYPES.find((type) => MediaRecorder.isTypeSupported(type))
      // Speech is clear at 32 kbit/s, and a minute stays around 250 KB.
      const recorder = new MediaRecorder(microphone, { mimeType, audioBitsPerSecond: 32_000 })
      const chunks: Blob[] = []
      const startedAt = Date.now()
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) chunks.push(event.data)
      }
      recorder.onstop = () => {
        microphone.getTracks().forEach((track) => track.stop())
        if (run !== runRef.current) return
        if (Date.now() - startedAt < MIN_RECORDING_MS || chunks.length === 0) {
          setError('That was too short. Tap the mic, speak, then tap again to stop.')
          setState('idle')
          return
        }
        void send(new Blob(chunks, { type: recorder.mimeType }), run)
      }
      recorderRef.current = recorder
      recorder.start()
      setState('recording')
    } catch (err) {
      stream?.getTracks().forEach((track) => track.stop())
      if (run !== runRef.current) return
      setError(microphoneError(err))
      setState('idle')
    }
  }, [state, paused, send])

  return { available: supported && maxSeconds !== null, state, seconds, error, paused, start, stop, cancel }
}
