import { useCallback, useEffect, useState } from 'react'
import { fetchJson } from './api'
import type { SessionState, SessionsResponse } from './sessionState'

type Options = {
  pollMs: number
  keepMessage?: boolean
  onLoad?: (sessions: SessionState[]) => void
}

//全セッションの定期取得
export function useSessions({ pollMs, keepMessage = false, onLoad }: Options) {
  const [sessions, setSessions] = useState<SessionState[]>([])
  const [workerAlive, setWorkerAlive] = useState(true)
  const [message, setMessage] = useState('')

  const load = useCallback(async () => {
    try {
      const body = await fetchJson<SessionsResponse>('/api/sessions/all')
      setSessions(body.sessions)
      setWorkerAlive(body.worker_alive)
      onLoad?.(body.sessions)
      if (!keepMessage) setMessage('')
    } catch {
      setMessage('処理状態を取得できませんでした')
    }
  }, [keepMessage, onLoad])

  useEffect(() => {
    load()
    const timer = setInterval(load, pollMs)
    return () => clearInterval(timer)
  }, [load, pollMs])

  return { sessions, workerAlive, message, setMessage, load }
}
