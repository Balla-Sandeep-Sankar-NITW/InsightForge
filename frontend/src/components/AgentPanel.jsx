import { Link } from 'react-router-dom'
import { clock } from '../api'
import { StatusBadge } from './ui'

const PLAIN = { profiling: 'Checks every column', cleaning: 'Proposes fixes for your approval', eda: 'Finds patterns and answers data questions', visualization: 'Draws the charts', ml_training: 'Trains models in the background', evaluation: 'Compares models and checks for over-fitting', insights: 'Explains the results', report: 'Writes the PDF report', supervisor: 'Plans the work and hands it to the right agent' }
const SHOW = new Set(['decision', 'status', 'result', 'error'])

export default function AgentPanel({ id, agents, events, onClose }) {
  const recent = events.filter((e) => SHOW.has(e.kind) || e.level === 'warning').slice(-10).reverse()
  return (
    <div className="col" style={{ gap: 18 }}>
      <div>{agents.map((a) => (
        <div key={a.agent} className="row between" style={{ padding: '8px 0', borderBottom: '1px solid #f0f2f5' }}>
          <div style={{ minWidth: 0 }}><strong style={{ fontSize: 13 }}>{a.label}</strong><div className="small muted">{a.message || PLAIN[a.agent]}</div></div>
          <StatusBadge status={a.status} />
        </div>))}</div>
      <div><h4 style={{ marginBottom: 6 }}>Latest activity</h4>
        {recent.length === 0 ? <p className="small muted">Nothing yet.</p> : recent.map((e) => (
          <div key={e.id} className="small" style={{ padding: '4px 0', color: e.level === 'error' ? 'var(--bad)' : 'var(--ink-2)' }}><span className="muted">{clock(e.ts)}</span> · {e.message}</div>))}</div>
      <Link className="btn" to={`/d/${id}/agents`} onClick={onClose}>Open full agent monitor</Link>
    </div>
  )
}
