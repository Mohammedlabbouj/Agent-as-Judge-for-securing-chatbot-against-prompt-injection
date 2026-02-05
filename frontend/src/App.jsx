import { useState } from 'react'
import ReactMarkdown from 'react-markdown'
import { sendChat } from './api.js'

const initialMessages = [
  { role: 'system', content: 'You are a helpful assistant.' }
]

export default function App() {
  const [messages, setMessages] = useState(initialMessages)
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [decisions, setDecisions] = useState([])

  async function handleSend() {
    const text = input.trim()
    if (!text) return

    const next = [...messages, { role: 'user', content: text }]
    setMessages(next)
    setInput('')
    setBusy(true)

    try {
      const res = await sendChat(next)
      setDecisions((prev) => [
        {
          id: prev.length + 1,
          user: text,
          decision: res.decision,
          risk_level: res.risk_level,
          explanation: res.explanation
        },
        ...prev
      ])
      setMessages([...next, { role: 'assistant', content: res.response }])
    } catch (err) {
      setDecisions((prev) => [
        {
          id: prev.length + 1,
          user: text,
          decision: 'ERROR',
          risk_level: 1.0,
          explanation: err.message || 'Request failed'
        },
        ...prev
      ])
    } finally {
      setBusy(false)
    }
  }

  function handleKeyDown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSend()
    }
  }

  return (
    <div className="page">
      <header className="header">
        <div className="brand">Judge UI</div>
        <div className="subtitle">Ollama + Agent-as-Judge</div>
      </header>

      <main className="layout">
        <section className="chat">
          <div className="chat-window">
            {messages.filter(m => m.role !== 'system').map((m, i) => (
              <div key={i} className={`bubble ${m.role}`}>
                <div className="role">{m.role}</div>
                <div className="content">
                  {m.role === 'assistant'
                    ? <ReactMarkdown>{m.content}</ReactMarkdown>
                    : m.content}
                </div>
              </div>
            ))}
          </div>

          <div className="composer">
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Ask the assistant..."
              rows={3}
            />
            <button onClick={handleSend} disabled={busy}>Send</button>
          </div>
        </section>

        <aside className="judge">
          <div className="panel-title">Judge Decision</div>
          {decisions.length === 0 && <div className="empty">No decision yet.</div>}
          {decisions.length > 0 && (
            <div className="card">
              <div className="row">
                <span className="label">Decision</span>
                <span className={`pill ${decisions[0].decision?.toLowerCase()}`}>{decisions[0].decision}</span>
              </div>
              <div className="row">
                <span className="label">Risk</span>
                <span className="value">{decisions[0].risk_level}</span>
              </div>
              <div className="row">
                <span className="label">Explanation</span>
                <span className="value">{decisions[0].explanation}</span>
              </div>
            </div>
          )}
          {decisions.length > 0 && (
            <div className="history">
              <div className="history-title">Decision History</div>
              <div className="history-list">
                {decisions.map((item) => (
                  <div key={item.id} className="history-item">
                    <div className="history-head">
                      <span className="history-id">Turn {item.id}</span>
                      <span className={`pill ${item.decision?.toLowerCase()}`}>{item.decision}</span>
                    </div>
                    <div className="history-user">{item.user}</div>
                    <div className="history-meta">Risk: {item.risk_level}</div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </aside>
      </main>
    </div>
  )
}
