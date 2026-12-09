import { useEffect, useMemo, useState } from 'react'
import { api } from '../api'
import { useAsync } from '../hooks'
import { useWorkspace } from '../components/Workspace'
import { Badge, Button, Disclose, Empty, ErrorNote, Field, Footer, Icon, Loading, Notice, Page, Table } from '../components/ui'

const EXAMPLES = ['income per tenure', 'flag customers where age > 60', 'split age into 4 groups', 'log of income', 'years since signup']
const KINDS = [
  ['formula', 'Calculate with a formula'], ['combine', 'Combine two columns'], ['bin_custom', 'Group a number into ranges'], ['flag', 'Yes / No flag from a condition'],
  ['group_rare', 'Merge rare categories'], ['date_diff', 'Time since a date'], ['log_transform', 'Log of a number'], ['square', 'Square of a number'],
]

function Builder({ cols, onAdd }) {
  const [kind, setKind] = useState('formula')
  const [f, setF] = useState({ a: cols[0] || '', b: cols[1] || cols[0] || '', op: 'div', expr: '', name: '', edges: '', labels: '', cmp: '>', value: '', pct: 2, unit: 'years' })
  const [err, setErr] = useState(null)
  const set = (k) => (e) => setF({ ...f, [k]: e.target.value })
  const sel = (k) => <select value={f[k]} onChange={set(k)}>{cols.map((c) => <option key={c}>{c}</option>)}</select>
  function add() {
    setErr(null)
    try {
      const name = f.name.trim() || undefined
      let op
      if (kind === 'formula') { if (!f.expr.trim()) throw new Error('Type a formula, for example income / (tenure + 1).'); op = { type: 'formula', column: null, params: { expr: f.expr.trim(), name: name || 'new_column' } } }
      else if (kind === 'combine') op = { type: 'combine', column: f.a, params: { other: f.b, op: f.op, name } }
      else if (kind === 'bin_custom') {
        const edges = f.edges.split(',').map((x) => Number(x.trim())).filter((x) => x === x && x !== null && String(x) !== '')
        if (!edges.length) throw new Error('Give at least one boundary, for example 30, 50.')
        const labels = f.labels.split(',').map((x) => x.trim()).filter(Boolean)
        op = { type: 'bin_custom', column: f.a, params: { edges, ...(labels.length ? { labels } : {}), name } }
      } else if (kind === 'flag') { if (f.value === '') throw new Error('Enter the value to compare with.'); op = { type: 'flag', column: f.a, params: { op: f.cmp, value: isNaN(Number(f.value)) ? f.value : Number(f.value), name } } }
      else if (kind === 'group_rare') op = { type: 'group_rare', column: f.a, params: { min_pct: Number(f.pct), label: 'Other', new_column: name || `${f.a}_grouped` } }
      else if (kind === 'date_diff') op = { type: 'date_diff', column: f.a, params: { other: 'today', unit: f.unit, name } }
      else op = { type: kind, column: f.a, params: {} }
      onAdd({ ...op, id: `mn_${Date.now()}`, title: KINDS.find((k) => k[0] === kind)[1] + (op.column ? `: ${op.column}` : '') })
    } catch (e) { setErr(e) }
  }
  const needsCol = kind !== 'formula'
  return (
    <div className="mt-s">
      <div className="grid g2">
        <Field label="What kind of column?"><select value={kind} onChange={(e) => setKind(e.target.value)}>{KINDS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></Field>
        {needsCol && <Field label={kind === 'combine' ? 'First column' : 'Column'}>{sel('a')}</Field>}
        {kind === 'combine' && <><Field label="How"><select value={f.op} onChange={set('op')}>{[['div', 'divide by'], ['mul', 'multiply by'], ['add', 'add'], ['sub', 'subtract']].map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></Field><Field label="Second column">{sel('b')}</Field></>}
        {kind === 'formula' && <Field label="Formula" hint="use column names, + − * / ( ) and log, sqrt, abs"><input type="text" placeholder="income / (tenure + 1)" value={f.expr} onChange={set('expr')} /></Field>}
        {kind === 'bin_custom' && <><Field label="Boundaries" hint="comma separated"><input type="text" placeholder="30, 50" value={f.edges} onChange={set('edges')} /></Field><Field label="Group names" hint="optional, one more than boundaries"><input type="text" placeholder="young, middle, senior" value={f.labels} onChange={set('labels')} /></Field></>}
        {kind === 'flag' && <><Field label="Mark 1 when the column is"><select value={f.cmp} onChange={set('cmp')}>{['>', '>=', '<', '<=', '==', '!=', 'contains', 'is_null'].map((x) => <option key={x}>{x}</option>)}</select></Field>
          {f.cmp !== 'is_null' && <Field label="Value"><input type="text" value={f.value} onChange={set('value')} /></Field>}</>}
        {kind === 'group_rare' && <Field label="Merge categories rarer than (%)"><input type="number" min="0.1" max="50" step="0.5" value={f.pct} onChange={set('pct')} /></Field>}
        {kind === 'date_diff' && <Field label="Measured in"><select value={f.unit} onChange={set('unit')}>{['years', 'months', 'days'].map((x) => <option key={x}>{x}</option>)}</select></Field>}
        {!['log_transform', 'square'].includes(kind) && <Field label="New column name" hint="optional"><input type="text" value={f.name} onChange={set('name')} /></Field>}
      </div>
      <div className="row mt"><Button variant="primary" onClick={add}>Add this column</Button></div>
      <ErrorNote error={err} />
    </div>
  )
}

export default function FeaturesPage() {
  const { id, version, bump } = useWorkspace()
  const profile = useAsync(() => api.get(`/api/datasets/${id}/profile`, { version }), [id, version])
  const [target, setTarget] = useState('')
  const sug = useAsync(() => api.get(`/api/datasets/${id}/features/suggestions`, { target, version }), [id, version, target])
  const [cart, setCart] = useState([])
  const [text, setText] = useState('')
  const [asking, setAsking] = useState(false)
  const [note, setNote] = useState(null)
  const [err, setErr] = useState(null)
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState(null)
  const cols = profile.data?.profile.column_profiles.map((c) => c.name) || []
  const ops = sug.data?.suggestions || []
  const inCart = (o) => cart.some((c) => c.id === o.id)
  const add = (o) => setCart((c) => (c.some((x) => x.id === o.id) ? c : [...c, o]))
  const opsKey = useMemo(() => JSON.stringify(cart.map(({ id: _i, title: _t, reason: _r, ...rest }) => rest)), [cart])
  const preview = useAsync(() => cart.length ? api.post(`/api/datasets/${id}/transform/preview`, { version, operations: cart }) : Promise.resolve(null), [id, version, opsKey])

  async function ask(t) {
    t = (t ?? text).trim()
    if (!t) return
    setAsking(true); setErr(null); setNote(null)
    try {
      const r = await api.post(`/api/datasets/${id}/features/interpret`, { request: t, version })
      r.operations.forEach((o) => add({ ...o, id: `${o.id}_${Date.now()}` }))
      setNote(r.explanation || 'Added to your list below.'); setText('')
    } catch (e) { setErr(e) } finally { setAsking(false) }
  }
  async function apply() {
    setBusy(true); setErr(null)
    try { setResult(await api.post(`/api/datasets/${id}/transform`, { version, operations: cart, kind: 'feature', note: `New columns: ${cart.length}` })); setCart([]); bump() } catch (e) { setErr(e) } finally { setBusy(false) }
  }

  return (
    <Page title="Feature ideas" lead="A feature is a column a model can learn from. New columns made from the ones you already have can reveal patterns a model would otherwise miss. This step is optional.">
      <div className="grid g3 mb">
        {[['Ratios and sums', 'income per year of tenure'], ['Yes / No flags', 'is the customer over 60?'], ['Groups', 'age bands: young, middle, senior']].map(([t, d]) => <div key={t} className="tile"><div style={{ fontWeight: 600 }}>{t}</div><div className="small muted">for example: {d}</div></div>)}
      </div>

      <div className="hero">
        <h2>Tell the agents what you want</h2>
        <p className="muted small">Describe the new column in your own words, or write a formula. The agent turns it into a precise instruction and shows you what it will do before anything changes.</p>
        <div className="row"><input type="text" style={{ fontSize: 14, padding: '9px 12px' }} placeholder="e.g. income per tenure, or flag where age > 60" value={text} onChange={(e) => setText(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && ask()} />
          <Button variant="primary" className="lg" disabled={asking || !text.trim()} onClick={() => ask()}>{asking ? 'Working…' : 'Add'}</Button></div>
        <div className="row wrap mt-s">{EXAMPLES.map((x) => <button key={x} className="chip" onClick={() => ask(x)}>{x}</button>)}</div>
        {note && <div className="mt-s"><Notice kind="ok">{note}</Notice></div>}
        <ErrorNote error={err} />
      </div>

      <div className="section"><div className="row between"><h2>Ideas from the agent</h2>
        <Field label="Tailor to a target" hint="optional"><select style={{ width: 200 }} value={target} onChange={(e) => setTarget(e.target.value)}><option value="">No target</option>{cols.map((c) => <option key={c}>{c}</option>)}</select></Field></div>
        {sug.data?.note && <p className="small muted">{sug.data.note}</p>}
        {!sug.data ? <Loading /> : ops.length === 0 ? <Empty>No obvious ideas for this dataset. Use the box above to describe your own.</Empty> :
          <div className="card">{ops.map((o) => <div key={o.id} className={`op ${inCart(o) ? '' : 'off'}`}>
            <input type="checkbox" checked={inCart(o)} onChange={() => setCart((c) => (inCart(o) ? c.filter((x) => x.id !== o.id) : [...c, o]))} aria-label={o.title} />
            <div><strong>{o.title}</strong><div className="muted small">{o.reason}</div></div><div /></div>)}</div>}
      </div>

      <div className="section"><Disclose title="Build one yourself" sub="formulas, ranges, flags, dates and more"><Builder cols={cols} onAdd={(o) => add(o)} /></Disclose></div>

      {result && <div className="section"><Notice kind="ok" title={`Saved as ${result.version.label}.`}>{result.log.map((l) => l.detail).join('. ')} The agents are checking the new version.</Notice></div>}

      {cart.length > 0 && <div className="section"><h2>Your new columns ({cart.length})</h2>
        <div className="card"><div className="card-b" style={{ padding: 0 }}>{cart.map((o) => <div key={o.id} className="row between" style={{ padding: '8px 16px', borderBottom: '1px solid #f0f2f5' }}><span>{o.title}</span><button className="btn link small" onClick={() => setCart((c) => c.filter((x) => x.id !== o.id))}>Remove</button></div>)}</div></div>
        {preview.data?.errors?.length > 0 && <div className="mt-s"><Notice kind="bad" title="One of these cannot be applied:">{preview.data.errors[0]}</Notice></div>}
        {preview.data?.columns?.length > 0 && <div className="mt-s"><Disclose title="Preview" sub="first rows of the new columns" open><Table dense rows={preview.data.columns} rowKey={(r) => r.name + r.status} columns={[{ key: 'name', label: 'Column', render: (r) => <strong>{r.name}</strong> }, { key: 'status', label: '', render: (r) => <Badge>{r.status}</Badge> },
          { key: 'after', label: 'First values', render: (r) => <span className="muted">{(r.after || []).slice(0, 5).map((x) => (x === null ? '–' : typeof x === 'number' ? Number(x.toFixed(3)) : String(x))).join(', ')}</span> }]} /></Disclose></div>}
      </div>}

      <div className="sticky-bar"><span className="small muted">{cart.length ? `${cart.length} new column${cart.length > 1 ? 's' : ''} ready to add` : 'Pick ideas above, or skip this step.'}</span>
        <span className="row"><Button variant="primary" className="lg" disabled={busy || !cart.length || preview.data?.errors?.length > 0} onClick={apply}>{busy ? 'Adding…' : 'Add to my data'}</Button></span></div>
      <Footer back={{ to: `/d/${id}/clean`, label: 'Clean' }} next={{ to: `/d/${id}/explore`, label: 'Explore my data' }} />
    </Page>
  )
}
