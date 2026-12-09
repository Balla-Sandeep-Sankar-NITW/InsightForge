import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api } from '../api'
import { useWorkspace } from '../components/Workspace'
import { MultiPicker, Select, useColumns } from '../components/pickers'
import Plot from '../components/Plot'
import { Badge, Button, Card, ErrorNote, Footer, Icon, Notice, Page, Seg, Table } from '../components/ui'

const METHODS = [['univariate', 'Mutual information', 'How much knowing the column tells you about the target'], ['anova', 'Statistical test (F)', 'Differences between categories or linear association'], ['tree', 'Random forest importance', 'What a forest of decision trees relies on'],
  ['l1', 'Lasso (L1 penalty)', 'Shrinks unhelpful columns to zero'], ['rfe', 'Recursive elimination', 'Repeatedly drops the weakest column']]
const TONE = { keep: 'ok', maybe: 'warn', drop: '' }

export default function SelectFeaturesPage() {
  const { id, version, bump } = useWorkspace()
  const nav = useNavigate()
  const C = useColumns()
  const [target, setTarget] = useState('')
  const [task, setTask] = useState('classification')
  const [feats, setFeats] = useState([])
  const [methods, setMethods] = useState(METHODS.map((m) => m[0]))
  const [res, setRes] = useState(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)
  const [done, setDone] = useState(null)
  useEffect(() => { if (C.ready && !target) { const t = C.profile.target_candidates[0]?.column || C.usable[C.usable.length - 1]; setTarget(t); setTask(C.task(t)); setFeats(C.usable.filter((n) => n !== t)) } }, [C.ready])
  const pick = (t) => { setTarget(t); setTask(C.task(t)); setFeats(C.usable.filter((n) => n !== t)); setRes(null) }

  async function run() {
    setBusy(true); setErr(null); setDone(null)
    try { setRes(await api.post(`/api/datasets/${id}/analysis/select-features`, { target, task, features: feats, methods, version })) } catch (e) { setErr(e); setRes(null) } finally { setBusy(false) }
  }
  async function dropRest() {
    if (!window.confirm(`Remove ${res.drop.length} columns from your data? This creates a new version; the original is kept.`)) return
    try { setDone(await api.post(`/api/datasets/${id}/transform`, { version, kind: 'edit', note: `Removed ${res.drop.length} low-value columns`, operations: [{ type: 'drop_column', column: '*', params: { columns: res.drop } }] })); bump() } catch (e) { setErr(e) }
  }
  return (
    <Page title="Feature selection" lead="Which columns are worth keeping? Several independent methods score every column; the ones most methods agree on are recommended. Duplicates and near-constant columns are flagged on their own.">
      <div className="card pad">
        <div className="grid g2">
          <Select label="What are you predicting?" value={target} onChange={pick} options={C.usable} />
          <label className="field"><span>Kind of target</span><Seg value={task} onChange={setTask} options={[['classification', 'A category'], ['regression', 'A number']]} /></label>
        </div>
        <div className="mt"><MultiPicker label="Candidate columns" options={C.usable.filter((n) => n !== target)} value={feats} onChange={setFeats} /></div>
        <div className="mt"><strong className="small">Methods</strong>
          <div className="grid g2 mt-s">{METHODS.map(([k, l, d]) => <label key={k} className="check"><input type="checkbox" checked={methods.includes(k)} onChange={() => setMethods((m) => (m.includes(k) ? m.filter((x) => x !== k) : [...m, k]))} /><span><strong>{l}</strong><br /><span className="small muted">{d}</span></span></label>)}</div></div>
        <ErrorNote error={err} />
        <div className="row mt"><Button variant="primary" className="lg" disabled={busy || !target || feats.length < 2 || !methods.length} onClick={run}>{busy ? 'Scoring columns…' : <>Score the columns <Icon name="arrow" size={15} /></>}</Button></div>
      </div>

      {res && <div className="section">
        <Notice kind="info" title="Result:">{res.summary}</Notice>
        <div className="tiles mt"><div className="tile"><div className="v" style={{ color: 'var(--ok)' }}>{res.keep.length}</div><div className="l">worth keeping</div></div><div className="tile"><div className="v" style={{ color: 'var(--warn)' }}>{res.maybe.length}</div><div className="l">borderline</div></div><div className="tile"><div className="v" style={{ color: 'var(--mute)' }}>{res.drop.length}</div><div className="l">add little or duplicate others</div></div></div>
        <div className="grid g2 mt"><Card className="pad"><Plot figure={res.figures.scores} /></Card><Card className="pad"><Plot figure={res.figures.methods} /></Card></div>
        <div className="card mt"><Table dense rows={res.rows} rowKey={(r) => r.feature} columns={[
          { key: 'feature', label: 'Column', render: (r) => <strong>{r.feature}</strong> }, { key: 'status', label: 'Verdict', render: (r) => <Badge kind={TONE[r.status]}>{r.status === 'keep' ? 'keep' : r.status === 'maybe' ? 'borderline' : 'drop'}</Badge> },
          { key: 'score', label: 'Score', num: true }, { key: 'votes', label: 'Votes', num: true, render: (r) => `${r.votes}/${res.methods.length}` }, { key: 'why', label: 'Why', render: (r) => <span className="muted">{r.why}</span> }]} /></div>
        {done && <div className="mt"><Notice kind="ok" title={`Saved as ${done.version.label}.`}>The low-value columns were removed in a new version.</Notice></div>}
        <div className="row mt wrap">
          <Button variant="primary" onClick={() => nav(`/d/${id}/build?target=${encodeURIComponent(target)}&task=${task}&features=${encodeURIComponent([...res.keep, ...res.maybe].join(','))}`)}>Use the recommended columns in Build</Button>
          {res.drop.length > 0 && <Button onClick={dropRest}>Remove the {res.drop.length} weak columns from my data</Button>}</div>
      </div>}
      <Footer back={{ to: `/d/${id}/analyze`, label: 'Analyze' }} next={{ to: `/d/${id}/build`, label: 'Build a model' }} />
    </Page>
  )
}
