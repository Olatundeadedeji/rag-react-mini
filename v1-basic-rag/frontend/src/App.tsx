import { FormEvent, useState } from 'react'
import { askRag, type AskResponse } from './api'
import './App.css'

function App() {
  const [question, setQuestion] = useState('')
  const [k, setK] = useState<number>(4)
  const [loading, setLoading] = useState(false)
  const [response, setResponse] = useState<AskResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  const handleAsk = async (event?: FormEvent) => {
    event?.preventDefault()
    const trimmedQuestion = question.trim()

    if (!trimmedQuestion) {
      setError('Please enter a question.')
      setResponse(null)
      return
    }

    const normalizedK = Number.isFinite(k) && k > 0 ? Math.min(Math.round(k), 10) : 4

    setLoading(true)
    setError(null)
    setResponse(null)

    try {
      const result = await askRag({ question: trimmedQuestion, k: normalizedK })
      setResponse(result)
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Unable to reach RAG backend.'
      setError(message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app-shell">
      <div className="card">
        <header className="header">
          <p className="eyebrow">RAG Playground · v1</p>
          <h1>Ask your docs</h1>
          <p className="subtext">
            Send a question to the FastAPI RAG backend. Tune top-k to control how many chunks are
            pulled in as context.
          </p>
        </header>

        <form className="form" onSubmit={handleAsk}>
          <label className="label" htmlFor="question">
            Question
          </label>
          <textarea
            id="question"
            className="textarea"
            placeholder="What is retrieval-augmented generation?"
            value={question}
            rows={4}
            onChange={(e) => setQuestion(e.target.value)}
          />

          <div className="controls">
            <div className="control">
              <label className="label" htmlFor="topk">
                Top-k chunks
              </label>
              <input
                id="topk"
                type="number"
                min={1}
                max={10}
                value={Number.isNaN(k) ? '' : k}
                onChange={(e) => setK(Number(e.target.value))}
                className="number-input"
              />
            </div>

            <button type="submit" className="primary" disabled={loading}>
              {loading ? 'Thinking…' : 'Ask RAG'}
            </button>
          </div>
        </form>

        {error && <div className="alert">{error}</div>}

        {response && (
          <div className="answer-block">
            <div className="meta">
              <span>Latency: {response.latency_ms.toFixed(2)} ms</span>
              <span>k used: {response.used_k}</span>
            </div>
            <div className="answer">{response.answer}</div>
          </div>
        )}
      </div>
    </div>
  )
}

export default App
