import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api, fmt } from '../api'
import { useAsync } from '../hooks'
import { useWorkspace } from '../components/Workspace'
import { MultiPicker, Select, useColumns } from '../components/pickers'
import Plot from '../components/Plot'
import { Badge, Button, Card, ErrorNote, Field, Footer, Icon, Loading, Notice, Page, Seg, Tabs } from '../components/ui'

const FAMILY_TONE = { Linear: 'info', 'Non-linear': 'warn', Supervised: 'ok' }

export default function DimensionsPage() {
  const { id, version, bump } = useWorkspace()
  const nav = useNavigate()
  const C = useColumns()
  const methods = useAsync(() => api.get(`/api/datasets/${id}/analysis/reduction/methods`), [id])
  const [method, setMethod] = useState('pca')
  const [feats, setFeats] = useState([])
  const [nc, setNc] = useState(3)
  const [color, setColor] = useState('')
  const [target, setTarget] = useState('')
  const [params, setParams] = useState({})
  const [res, setRes] = useState(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)
  const [view, setView] = useState('map')
  const [dim, setDim] = useState('2d')
  const [keep, setKeep] = useState(true)
  const [saved, setSaved] = useState(null)
  useEffect(() => { if (C.ready && !feats.length) setFeats(C.nums.length >= 2 ? C.nums.filter((n) => C.kind(n) !== 'boolean') : C.usable) }, [C.ready])
  const m = methods.data?.methods.find((x) => x.key === method)

  async function run() {
    setBusy(true); setErr(null); setSaved(null)
    try {
      const r = await api.post(`/api/datasets/${id}/analysis/reduction/run`, { method, features: feats, n_components: nc, color: color || null, target: (method === 'lda' ? target : null) || null, params, version })
      setRes(r); setView('map'); setDim(r.figures.scatter2d ? '2d' : 'dist')
    } catch (e) { setErr(e) } finally { setBusy(false) }
  }
  async function apply() {
    setBusy(true); setErr(null)
    try { const r = await api.post(`/api/datasets/${id}/analysis/reduction/apply`, { method, features: feats, n_components: res?.n_components || nc, target: (method === 'lda' ? target : null) || null, params, keep_originals: keep, version }); setSaved(r); bump() } catch (e) { setErr(e) } finally { setBusy(false) }
  }
  const tabs = res ? [['map', 'Map'], ...(res.figures.scree ? [['variance', 'Variance']] : []), ...(res.figures.loadings ? [['columns', 'Columns']] : []), ...(res.figures.matrix ? [['pairs', 'Pairs']] : [])] : []
  const f = res?.figures
  return (
    <Page title="Dimensionality reduction" lead="Squeeze many columns into a few that keep the important structure. Use it to see your data, find clusters, remove redundancy, or feed cleaner inputs to a model.">
      {!methods.data ? <Loading /> : <>
        <h2 style={{ marginBottom: 10 }}>1. Choose a method</h2>
        <div className="grid g3">{methods.data.methods.map((x) => (
          <button key={x.key} className={`choice ${method === x.key ? 'on' : ''}`} disabled={!x.available} onClick={() => { setMethod(x.key); setParams({}); setRes(null) }} style={!x.available ? { opacity: .5 } : null}>
            <span className="row between"><span className="t">{x.label}</span><Badge kind={FAMILY_TONE[x.family]}>{x.family}</Badge></span><span className="d">{x.desc}{!x.available ? ' Not installed: pip install umap-learn.' : ''}</span></button>))}</div>

        <h2 style={{ margin: '28px 0 10px' }}>2. Choose the columns</h2>
        <div className="card pad">
          <MultiPicker label="Columns to reduce" options={C.usable.filter((n) => n !== target)} value={feats} onChange={setFeats} quick={[['Numbers only', C.nums]]} />
          <div className="grid g3 mt">
            <Field label="Components" hint={method === 'tsne' ? '2 or 3' : '2 to 10'}><input type="number" min="2" max="10" value={nc} onChange={(e) => setNc(Number(e.target.value))} /></Field>
            <Select label="Colour the points by" hint="optional" none="No colour" value={color} onChange={setColor} options={C.all} />
            {m?.supervised && <Select label="Target categories" value={target} onChange={setTarget} none="Choose a column" options={C.cats} />}
            {(m?.params || []).map((p) => p.type === 'choice' ? <Select key={p.name} label={p.label} value={params[p.name] ?? p.default} onChange={(v) => setParams({ ...params, [p.name]: v })} options={p.choices} />
              : <Field key={p.name} label={p.label} hint={p.help}><input type="number" step="any" min={p.min} max={p.max} value={params[p.name] ?? p.default} onChange={(e) => setParams({ ...params, [p.name]: Number(e.target.value) })} /></Field>)}
          </div>
          <ErrorNote error={err} />
          <div className="row mt"><Button variant="primary" className="lg" disabled={busy || feats.length < 2 || (m?.supervised && !target)} onClick={run}>{busy ? <><span className="spinner" /> Working…</> : <>Run {m?.label} <Icon name="arrow" size={15} /></>}</Button>
            {busy && ['tsne', 'umap', 'isomap', 'kernel_pca'].includes(method) && <span className="small muted">Non-linear methods can take up to a minute on large data.</span>}</div>
        </div>
      </>}

      {res && <div className="section">
        <h2 style={{ marginBottom: 10 }}>3. What it found</h2>
        <div className="tiles t4 mb">
          <div className="tile"><div className="v">{res.n_input_columns}→{res.n_components}</div><div className="l">columns → components</div></div>
          <div className="tile"><div className="v">{res.n_rows_used.toLocaleString()}</div><div className="l">rows used{res.sampled ? ' (a sample)' : ''}</div></div>
          {res.stats.components_for_variance?.['95%'] && <div className="tile"><div className="v">{res.stats.components_for_variance['95%']}</div><div className="l">components keep 95% of the information</div></div>}
          {res.stats.trustworthiness !== undefined && <div className="tile"><div className="v">{fmt(res.stats.trustworthiness, 2)}</div><div className="l">neighbourhood preservation (1 = perfect)</div></div>}
          {res.explained && !res.stats.components_for_variance && <div className="tile"><div className="v">{fmt(res.explained.slice(0, 2).reduce((a, b) => a + b, 0) * 100, 0)}%</div><div className="l">in the first two components</div></div>}
        </div>
        {res.notes.length > 0 && <div className="mb"><Notice kind="info" title="In plain language:"><ul className="plain">{res.notes.map((n, i) => <li key={i}>{n}</li>)}</ul></Notice></div>}
        <Tabs tabs={tabs} value={view} onChange={setView} />
        {view === 'map' && <>
          {f.scatter2d && f.scatter3d && <div className="mb"><Seg value={dim} onChange={setDim} options={[['2d', '2D'], ['3d', '3D (drag to rotate)']]} /></div>}
          <Card className="pad">{dim === '3d' && f.scatter3d ? <Plot figure={f.scatter3d} /> : f.scatter2d ? <Plot figure={f.scatter2d} /> : <Plot figure={f.distribution} />}</Card></>}
        {view === 'variance' && <Card className="pad"><Plot figure={f.scree} /><p className="small muted">Bars show what each component adds; the line shows the running total. Pick the number of components where the line flattens.</p></Card>}
        {view === 'columns' && <div className="col"><Card className="pad"><Plot figure={f.loadings} /><p className="small muted">Red and blue cells are columns that push a component up or down. Columns with large values define what that component means.</p></Card>
          <Card className="pad"><Plot figure={f.top_loadings} /></Card>{f.biplot && <Card className="pad"><Plot figure={f.biplot} /></Card>}</div>}
        {view === 'pairs' && <Card className="pad"><Plot figure={f.matrix} /></Card>}

        <div className="card pad mt"><h3 style={{ marginBottom: 6 }}>Use the result</h3>
          {res.method !== 'tsne' ? <>
            <p className="small muted">Add the components to your data as new columns (a new version), so they can be explored, tested and used for modelling.</p>
            <label className="check mb"><input type="checkbox" checked={keep} onChange={(e) => setKeep(e.target.checked)} /><span>Keep the original columns too</span></label>
            {saved && <Notice kind="ok" title={`Saved as ${saved.version.label}.`}>{saved.detail}</Notice>}
            <div className="row mt-s"><Button variant="primary" disabled={busy} onClick={apply}>Add components to my data</Button>
              {res.method === 'pca' && <Button onClick={() => nav(`/d/${id}/build`)}>Train models on this data</Button>}</div></> : <p className="small muted">t-SNE is for looking, not for new data: it cannot be applied to new rows. Use PCA or UMAP if you want components as columns.</p>}
          {res.method === 'pca' && <p className="small muted mt-s">Tip: on the Build step, Advanced settings has “Reduce dimensions first”, which applies PCA inside the model without leaking test data.</p>}
        </div>
      </div>}
      <Footer back={{ to: `/d/${id}/analyze`, label: 'Analyze' }} next={{ to: `/d/${id}/build`, label: 'Build a model' }} />
    </Page>
  )
}
