const API_URL = 'http://localhost:8000'

export async function sendChat(messages) {
  const resp = await fetch(`${API_URL}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ messages })
  })

  if (!resp.ok) {
    const text = await resp.text()
    throw new Error(text || 'Request failed')
  }

  return resp.json()
}
