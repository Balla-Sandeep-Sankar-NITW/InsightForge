import { useEffect, useMemo, useRef, useState } from 'react'
import { api, ago, clock } from '../api'
import { useWorkspace } from '../components/Workspace'
import { Button, Card, Empty, Notice, Page, Seg, StatusBadge } from '../components/ui'

const DESC = {
  supervisor: 'Plans the work and hands each task to the right agent', profiling: 'Checks every column for problems', cleaning: 'Proposes fixes. Applies only what you approve',
  eda: 'Finds patterns and answers questions about the data', visualization: 'Draws the charts', ml_training: 'Trains models in the background',
  evaluation: 'Compares models and checks for over-fitting', insights: 'Explains the results in plain language', report: 'Writes the PDF report',
}
const TECH = new Set(['tool', 'log', 'progress', 'progress_hint', 'metric', 'trial'])

export default function AgentsPage() {
  const { id, agents, events } = useWorkspace()
  const [mode, setMode] = useState('highlights')
  const [agent, setAgent] = useState('')
  const box = useRef(null)
  const shown = useMemo(() => events.filter((e) => {
    if (e.kind === 'metric' || e.kind === 'trial' || e.kind === 'progress' || e.kind === 'progress_hint') return false
    if (agent && e.agent !== agent) return false
    if (mode === 'highlights') return !TECH.has(e.kind) && e.kind !== 'status'
    if (mode === 'issues') return e.level === 'warning' || e.level === 'error' || e.kind === 'error'
    return true
  }), [events, mode, agent])
  const errors = events.filter((e) => e.kind === 'error' || e.level === 'error')
  useEffect(() => { if (box.current) box.current.scrollTop = box.current.scrollHeight }, [shown.length])
  const label = (e) => (e.level === 'error' || e.kind === 'error' ? 'problem' : e.level === 'warning' ? 'warning' : e.kind === 'decision' ? 'decision' : e.kind === 'result' ? 'result' : e.kind === 'status' ? 'status' : 'step')

  return (
    <Page title="Agent monitor" lead="See what each agent is doing right now, and everything they decided along the way."
      actions={<Button onClick={() => api.post(`/api/datasets/${id}/pipeline/run`, { goal: 'refresh' })}>Re-check data</Button>}>
      {errors.length > 0 && <div className="mb"><Notice kind="bad" title="Something went wrong:">{errors[errors.length - 1].message}</Notice></div>}
      <Card title="Your agents" flush>
        {agents.map((a, i) => (
          <div key={a.agent} className="row between" style={{ padding: '10px 18px', borderBottom: i < agents.length - 1 ? '1px solid #eef1f5' : 0, cursor: 'pointer', background: agent === a.agent ? 'var(--signal-wash)' : undefined }}
            onClick={() => setAgent(agent === a.agent ? '' : a.agent)} title="Click to show only this agent in the activity below">
            <div style={{ minWidth: 0 }}><strong>{a.label}</strong><div className="small muted">{a.message || DESC[a.agent]}</div></div>
            <div className="right" style={{ flex: 'none' }}><StatusBadge status={a.status} />{a.updated_at && <div className="small muted">{ago(a.updated_at)}</div>}</div>
          </div>))}
      </Card>
      <div className="section"><Card title={`Activity${agent ? ` · ${agents.find((a) => a.agent === agent)?.label}` : ''}`} flush actions={<Seg options={[['highlights', 'Highlights'], ['issues', 'Problems'], ['all', 'Every step']]} value={mode} onChange={setMode} />}>
        <div className="log" ref={box}>
          {shown.length === 0 ? <Empty>Nothing to show.</Empty> : shown.map((e) => (
            <div key={e.id} className="ln"><span className="muted">{clock(e.ts)}</span><span className="muted">{e.agent.replace('_', ' ')}</span><span className={`k ${e.level !== 'info' ? e.level : e.kind}`}>{label(e)}</span><span className="msg">{e.message}</span></div>))}
        </div></Card></div>
    </Page>
  )
}
