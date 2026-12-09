import { useEffect, useRef, useState } from 'react'
import { api, fmt } from '../api'
import { useAsync } from '../hooks'
import { ChartBlock } from './ChartBlock'
import { Button, Empty, Table } from './ui'

export function Message({ m }) {
  const d = m.data || {}
  return (
    <div className={`chat-msg ${m.role}`}>
      <div>{m.content}</div>
      {d.kind === 'chart' && <div className="mt-s"><ChartBlock chart={{ ...d.chart, description: '' }} /></div>}
      {d.kind === 'table' && d.table && <div className="mt-s"><Table dense rows={d.table.rows.map((r) => Object.fromEntries(d.table.columns.map((c, j) => [c, r[j]])))}
        columns={d.table.columns.map((c) => ({ key: c, label: c, render: (r) => typeof r[c] === 'number' ? fmt(r[c], 4) : String(r[c] ?? '–') }))} /></div>}
    </div>
  )
}

// The assistant that is available from every step. The supervisor routes each message to the right agent.
export default function AskPanel({ id, version, suggestions }) {
  const hist = useAsync(() => api.get(`/api/datasets/${id}/chat`), [id])
  const [msgs, setMsgs] = useState([])
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  const end = useRef(null)
  useEffect(() => { if (hist.data) setMsgs(hist.data) }, [hist.data])
  useEffect(() => { end.current?.scrollIntoView({ block: 'nearest' }) }, [msgs.length, busy])

  async function send(t) {
    t = (t ?? text).trim()
    if (!t || busy) return
    setText(''); setBusy(true)
    setMsgs((l) => [...l, { id: `u${Date.now()}`, role: 'user', content: t, data: {} }])
    try { const r = await api.post(`/api/datasets/${id}/chat`, { message: t, version }); setMsgs((l) => [...l, r]) }
    catch (e) { setMsgs((l) => [...l, { id: `e${Date.now()}`, role: 'assistant', content: `Something went wrong: ${e.message}`, data: {} }]) }
    finally { setBusy(false) }
  }
  return (
    <div className="col" style={{ height: '100%' }}>
      <div className="col grow" style={{ overflow: 'auto', paddingBottom: 6 }}>
        {msgs.length === 0 && <Empty>Ask about your data in plain English, ask for a chart, or ask why a model behaves the way it does.</Empty>}
        {msgs.map((m) => <Message key={m.id} m={m} />)}
        {busy && <div className="chat-msg assistant muted"><span className="spinner" /> <span style={{ marginLeft: 8 }}>Working…</span></div>}
        <div ref={end} />
      </div>
      <div className="row wrap">{(suggestions || []).map((s) => <button key={s} className="chip" onClick={() => send(s)}>{s}</button>)}</div>
      <div className="row"><input type="text" placeholder="Ask a question or request a chart…" value={text} onChange={(e) => setText(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && send()} />
        <Button variant="primary" disabled={busy || !text.trim()} onClick={() => send()}>Send</Button></div>
      {msgs.length > 0 && <button className="btn link small" style={{ alignSelf: 'flex-start' }} onClick={async () => { await api.del(`/api/datasets/${id}/chat`); setMsgs([]) }}>Clear conversation</button>}
    </div>
  )
}
