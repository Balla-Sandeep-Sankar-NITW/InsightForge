import { useEffect, useState } from 'react'
import { api } from '../api'
import { useAsync } from '../hooks'
import { useWorkspace } from '../components/Workspace'
import { MultiPicker, useColumns } from '../components/pickers'
import Plot from '../components/Plot'
import { Button, Card, ErrorNote, Field, Footer, Icon, Notice, Page, Table } from '../components/ui'

export default function AnomaliesPage() {
  const { id, version, bump } = useWorkspace()
  const C = useColumns()
  const methods = useAsync(() => api.get(`/api/datasets/${id}/analysis/anomalies/methods`), [id])
  const [method, setMethod] = useState('isolation_forest')
  const [feats, setFeats] = useState([])
  const [pctv, setPct] = useState(2)
  const [res, setRes] = useState(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)
  const [done, setDone] = useState(null)
  useEffect(() => { if (C.ready && !feats.length) setFeats(C.nums.filter((n) => C.kind(n) !== 'boolean')) }, [C.ready])
  const body = { features: feats, method, contamination: pctv / 100, version }
  async function run() { setBusy(true); setErr(null); setDone(null); try { setRes(await api.post(`/api/datasets/${id}/analysis/anomalies`, body)) } catch (e) { setErr(e); setRes(null) } finally { setBusy(false) } }
  async function apply(mode) {
    if (mode === 'remove' && !window.confirm(`Remove ${res.n_anomalies} rows? A new version is created; the original is kept.`)) return
    try { setDone(await api.post(`/api/datasets/${id}/analysis/anomalies/apply`, { ...body, mode })); bump() } catch (e) { setErr(e) }
  }
  return (
    <Page title="Anomaly detection" lead="Find rows that do not look like the rest, judging all the chosen columns together. A row can be normal in every column on its own and still be unusual as a combination.">
      <div className="card pad">
        <h3>Method</h3>
        <div className="grid g3 mt-s">{(methods.data || []).map((m) => <button key={m.key} className={`choice ${method === m.key ? 'on' : ''}`} onClick={() => setMethod(m.key)}><span className="t">{m.label}</span><span className="d">{m.desc}</span></button>)}</div>
        <div className="mt"><Field label={`Sensitivity: flag about ${pctv}% of rows as unusual`} hint="lower = only the most extreme"><input type="range" min="0.5" max="10" step="0.5" value={pctv} onChange={(e) => setPct(Number(e.target.value))} /></Field></div>
        <div className="mt"><MultiPicker label="Columns to judge" options={C.usable} value={feats} onChange={setFeats} quick={[['Numbers', C.nums]]} /></div>
        <ErrorNote error={err} />
        <div className="row mt"><Button variant="primary" className="lg" disabled={busy || !feats.length} onClick={run}>{busy ? 'Searching…' : <>Find anomalies <Icon name="arrow" size={15} /></>}</Button></div>
      </div>
      {res && <div className="section">
        <Notice kind={res.n_anomalies ? 'warn' : 'ok'} title={`${res.method}:`}>{res.summary}</Notice>
        <div className="grid g2 mt"><Card className="pad"><Plot figure={res.figures.scores} /></Card><Card className="pad"><Plot figure={res.figures.map} /></Card></div>
        {res.figures.reasons && <Card className="pad mt"><Plot figure={res.figures.reasons} /></Card>}
        {res.rows.length > 0 && <><h3 style={{ margin: '22px 0 8px' }}>Most unusual rows</h3><div className="card"><Table dense rows={res.rows.slice(0, 25)} rowKey={(r) => r.row} columns={res.columns.map((c) => ({ key: c, label: c === 'row' ? 'Row #' : c === 'anomaly_score' ? 'Score' : c === 'why' ? 'Why it stands out' : c, num: !['why'].includes(c) && typeof res.rows[0][c] === 'number', render: (r) => (r[c] === null || r[c] === undefined ? '–' : typeof r[c] === 'number' ? Number(r[c].toPrecision(4)) : String(r[c])) }))} /></div></>}
        {done && <div className="mt"><Notice kind="ok" title={`Saved as ${done.version.label}.`}>{done.detail}</Notice></div>}
        {res.n_anomalies > 0 && <div className="row mt wrap"><Button variant="primary" onClick={() => apply('flag')}>Flag them in my data</Button><Button onClick={() => apply('remove')}>Remove these rows</Button></div>}
      </div>}
      <Footer back={{ to: `/d/${id}/analyze`, label: 'Analyze' }} next={{ to: `/d/${id}/build`, label: 'Build a model' }} />
    </Page>
  )
}
