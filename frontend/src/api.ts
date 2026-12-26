//Json処理
export async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init)
  if (!response.ok) throw new Error(`HTTP ${response.status}`)
  return response.json()
}

export function jsonRequest(method: string, body: object): RequestInit {
  return { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
}

//処理失敗時の説明
export async function errorDetail(response: Response, fallback: string): Promise<string> {
  const body = await response.json().catch(() => ({}))
  return body.detail ?? fallback
}

//中断処理
export function loadJson<T>(url: string, onLoad: (body: T) => void, onError: () => void) {
  const controller = new AbortController()
  fetchJson<T>(url, { signal: controller.signal })
    .then((body) => {
      if (!controller.signal.aborted) onLoad(body)
    })
    .catch(() => {
      if (!controller.signal.aborted) onError()
    })
  return () => controller.abort()
}
