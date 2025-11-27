export type AskRequest = {
  question: string
  k?: number
}

export type AskResponse = {
  answer: string
  latency_ms: number
  used_k: number
}

const DEFAULT_API_URL = 'http://localhost:8000'

const baseUrl = (import.meta.env.VITE_API_URL as string | undefined) ?? DEFAULT_API_URL
const apiBase = baseUrl.replace(/\/+$/, '')

export async function askRag(req: AskRequest): Promise<AskResponse> {
  const res = await fetch(`${apiBase}/ask`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
  })

  if (!res.ok) {
    let detail = res.statusText
    try {
      const data = await res.json()
      detail = (data && (data.detail || data.error || JSON.stringify(data))) ?? detail
    } catch {
      detail = (await res.text()) || detail
    }
    throw new Error(`RAG request failed (${res.status}): ${detail}`)
  }

  const data = (await res.json()) as AskResponse
  return data
}
