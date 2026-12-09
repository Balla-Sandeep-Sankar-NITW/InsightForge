import { useEffect, useState } from 'react'
import { api } from '../api'
import { useAsync } from '../hooks'
import { useWorkspace } from '../components/Workspace'
import { MultiPicker, Select, useColumns } from '../components/pickers'
import { Badge, Button, Disclose, ErrorNote, Field, Footer, Icon, Notice, Page, Table } from '../components/ui'

const KINDS = [['filter', 'Filter rows'], ['sort', 'Sort'], ['sample', 'Random sample'], ['replace', 'Find and replace'], ['split', 'Split a column'], ['drop', 'Drop columns'], ['knn', 'Fill empty numbers smartly'], ['group', 'Group and summarise']]
const OPS = [['==', 'is'], ['!=', 'is not'], ['>', 'is more than'], ['>=', 'is at least'], ['<', 'is less than'], ['<=', 'is at most'], ['contains', 'contains'], ['is_null', 'is empty'], ['not_null', 'is not empty']]
const FNS = [['mean', 'average'], ['sum', 'total'], ['median', 'median'], ['min', 'smallest'], ['max', 'largest'], ['count', 'count of rows'], ['nunique', 'number of different values']]

export function describe(o) {
  const p = o.params || {}
  if (o.type === 'filter_rows') return `${p.mode === 'drop' ? 'Remove' : 'Keep'} rows where ${(p.conditions || []).map((c) => `${c.column} ${OPS.find((x) => x[0] === c.op)?.[1] || c.op} ${c.value ?? ''}`.trim()).join(` ${p.combine || 'and'} `)}`
  if (o.type === 'sort_rows') return `Sort by ${(p.by || []).join(', ')} (${p.ascending ? 'low to high' : 'high to low'})`
  if (o.type === 'sample_rows') return `Keep a random sample of ${p.n} rows`
  if (o.type === 'find_replace') return `Replace “${p.find}” with “${p.replace}”${o.column ? ` in ${o.column}` : ' in all text columns'}`
  if (o.type === 'split_column') return `Split ${o.column} on “${p.sep}”`
  if (o.type === 'drop_column') return `Drop ${(p.columns || []).join(', ')}`
  if (o.type === 'knn_impute') return `Fill empty numbers in ${(p.columns || []).join(', ')} from the ${p.k} most similar rows`
  if (o.type === 'aggregate') return `Summarise by ${(p.group_by || []).join(', ') || 'everything'}: ${(p.aggs || []).map((a) => `${FNS.find((f) => f[0] === a.fn)?.[1]} of ${a.column === '*' ? 'rows' : a.column}`).join(', ')}`
  return o.type
}

function Builder({ C, onAdd }) {
  const [kind, setKind] = useState('filter')
  const [f, setF] = useState({ mode: 'keep', combine: 'and', conds: [{ column: '', op: '==', value: '' }], by: [], asc: true, n: 1000, col: '', find: '', rep: '', regex: false, sep: ',', names: '', drop: [], knn: [], k: 5, gb: [], aggs: [{ column: '', fn: 'mean' }] })
  const [err, setErr] = useState(null)
  useEffect(() => { if (C.ready) setF((s) => ({ ...s, conds: s.conds.map((c) => ({ ...c, column: c.column || C.all[0] })), col: s.col || C.all[0], aggs: s.aggs.map((a) => ({ ...a, column: a.column || C.nums[0] || '*' })), knn: s.knn.length ? s.knn : C.nums })) }, [C.ready])
  const set = (k) => (v) => setF((s) => ({ ...s, [k]: v }))
  const cond = (i, k, v) => setF((s) => ({ ...s, conds: s.conds.map((c, j) => (j === i ? { ...c, [k]: v } : c)) }))
  const agg = (i, k, v) => setF((s) => ({ ...s, aggs: s.aggs.map((c, j) => (j === i ? { ...c, [k]: v } : c)) }))
  function add() {
    setErr(null)
    try {
      let op
      if (kind === 'filter') {
        const conditions = f.conds.filter((c) => c.column && (['is_null', 'not_null'].includes(c.op) || c.value !== '')).map((c) => ({ ...c, value: ['is_null', 'not_null'].includes(c.op) ? null : (c.value !== '' && !isNaN(Number(c.value)) && !['contains'].includes(c.op) ? Number(c.value) : c.value) }))
        if (!conditions.length) throw new Error('Fill in at least one condition.')
        op = { type: 'filter_rows', column: null, params: { conditions, mode: f.mode, combine: f.combine } }
      } else if (kind === 'sort') { if (!f.by.length) throw new Error('Choose a column to sort by.'); op = { type: 'sort_rows', column: null, params: { by: f.by, ascending: f.asc } } }
      else if (kind === 'sample') op = { type: 'sample_rows', column: null, params: { n: Number(f.n) } }
      else if (kind === 'replace') { if (!f.find) throw new Error('Enter the text to find.'); op = { type: 'find_replace', column: f.col === '__all__' ? null : f.col, params: { find: f.find, replace: f.rep, regex: f.regex } } }
      else if (kind === 'split') op = { type: 'split_column', column: f.col, params: { sep: f.sep || ' ', names: f.names.split(',').map((x) => x.trim()).filter(Boolean), keep_original: true } }
      else if (kind === 'drop') { if (!f.drop.length) throw new Error('Choose columns to drop.'); op = { type: 'drop_column', column: '*', params: { columns: f.drop } } }
      else if (kind === 'knn') { if (!f.knn.length) throw new Error('Choose numeric columns.'); op = { type: 'knn_impute', column: null, params: { columns: f.knn, k: Number(f.k) } } }
      else op = { type: 'aggregate', column: null, params: { group_by: f.gb, aggs: f.aggs.filter((a) => a.column) } }
      onAdd({ ...op, id: `w_${Date.now()}` })
    } catch (e) { setErr(e) }
  }
  return (
    <div>
      <div className="seg" style={{ flexWrap: 'wrap' }}>{KINDS.map(([k, l]) => <button key={k} className={kind === k ? 'on' : ''} onClick={() => setKind(k)}>{l}</button>)}</div>
      <div className="mt">
        {kind === 'filter' && <>
          <div className="row wrap mb"><Select label="" value={f.mode} onChange={set('mode')} options={[['keep', 'Keep only rows where'], ['drop', 'Remove rows where']]} width={210} />
            {f.conds.length > 1 && <Select label="" value={f.combine} onChange={set('combine')} options={[['and', 'ALL conditions match'], ['or', 'ANY condition matches']]} width={220} />}</div>
          {f.conds.map((c, i) => <div key={i} className="row mb"><Select label="" value={c.column} onChange={(v) => cond(i, 'column', v)} options={C.all} width={190} /><Select label="" value={c.op} onChange={(v) => cond(i, 'op', v)} options={OPS} width={160} />
            {!['is_null', 'not_null'].includes(c.op) && <input type="text" placeholder="value" value={c.value} onChange={(e) => cond(i, 'value', e.target.value)} />}
            {f.conds.length > 1 && <button className="btn link small" onClick={() => setF((s) => ({ ...s, conds: s.conds.filter((_, j) => j !== i) }))}>Remove</button>}</div>)}
          {f.conds.length < 4 && <button className="btn link small" onClick={() => setF((s) => ({ ...s, conds: [...s.conds, { column: C.all[0], op: '==', value: '' }] }))}>+ Add a condition</button>}</>}
        {kind === 'sort' && <div className="grid g2"><MultiPicker label="Sort by" options={C.all} value={f.by} onChange={set('by')} /><Select label="Direction" value={f.asc ? 'a' : 'd'} onChange={(v) => set('asc')(v === 'a')} options={[['a', 'Low to high'], ['d', 'High to low']]} /></div>}
        {kind === 'sample' && <Field label="How many rows to keep?"><input type="number" min="1" value={f.n} onChange={(e) => set('n')(e.target.value)} /></Field>}
        {kind === 'replace' && <div className="grid g2"><Select label="In column" value={f.col} onChange={set('col')} options={[['__all__', 'All text columns'], ...C.all]} /><Field label="Find"><input type="text" value={f.find} onChange={(e) => set('find')(e.target.value)} /></Field><Field label="Replace with"><input type="text" value={f.rep} onChange={(e) => set('rep')(e.target.value)} /></Field>
          <label className="check" style={{ alignSelf: 'end' }}><input type="checkbox" checked={f.regex} onChange={(e) => set('regex')(e.target.checked)} /><span>Treat “find” as a pattern (regex)</span></label></div>}
        {kind === 'split' && <div className="grid g3"><Select label="Column" value={f.col} onChange={set('col')} options={C.all} /><Field label="Split at" hint="e.g. a comma or space"><input type="text" value={f.sep} onChange={(e) => set('sep')(e.target.value)} /></Field><Field label="Names of new columns" hint="comma separated, optional"><input type="text" placeholder="last, first" value={f.names} onChange={(e) => set('names')(e.target.value)} /></Field></div>}
        {kind === 'drop' && <MultiPicker label="Columns to drop" options={C.all} value={f.drop} onChange={set('drop')} />}
        {kind === 'knn' && <div className="grid g2"><MultiPicker label="Numeric columns" options={C.nums} value={f.knn} onChange={set('knn')} /><Field label="Look at this many similar rows"><input type="number" min="1" max="30" value={f.k} onChange={(e) => set('k')(e.target.value)} /></Field></div>}
        {kind === 'group' && <><MultiPicker label="Group by" options={C.all} value={f.gb} onChange={set('gb')} />
          <div className="mt"><strong className="small">Summaries</strong>{f.aggs.map((a, i) => <div key={i} className="row mt-s"><Select label="" value={a.fn} onChange={(v) => agg(i, 'fn', v)} options={FNS} width={210} /><span className="muted">of</span><Select label="" value={a.column} onChange={(v) => agg(i, 'column', v)} options={[['*', 'rows'], ...C.all]} width={200} />
            {f.aggs.length > 1 && <button className="btn link small" onClick={() => setF((s) => ({ ...s, aggs: s.aggs.filter((_, j) => j !== i) }))}>Remove</button>}</div>)}
            <button className="btn link small mt-s" onClick={() => setF((s) => ({ ...s, aggs: [...s.aggs, { column: C.nums[0] || '*', fn: 'mean' }] }))}>+ Add a summary</button></div></>}
      </div>
      <ErrorNote error={err} />
      <div className="row mt"><Button variant="primary" onClick={add}><Icon name="plus" size={15} /> Add this step</Button></div>
    </div>
  )
}

function Combine({ C }) {
  const { id, version, bump } = useWorkspace()
  const all = useAsync(() => api.get('/api/datasets'), [])
  const others = (all.data || []).filter((d) => d.id !== id)
  const [other, setOther] = useState('')
  const prof = useAsync(() => (other ? api.get(`/api/datasets/${other}/profile`) : Promise.resolve(null)), [other])
  const [mode, setMode] = useState('join')
  const [how, setHow] = useState('left')
  const [lk, setLk] = useState('')
  const [rk, setRk] = useState('')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)
  const [done, setDone] = useState(null)
  const rcols = prof.data?.profile.column_profiles.map((c) => c.name) || []
  async function go() {
    setBusy(true); setErr(null)
    try { setDone(await api.post(`/api/datasets/${id}/analysis/combine`, { other_id: other, mode, how, left_on: lk ? [lk] : [], right_on: rk ? [rk] : [], version })); bump() } catch (e) { setErr(e) } finally { setBusy(false) }
  }
  if (!others.length) return <p className="muted small">Upload a second dataset from the home page to combine it with this one.</p>
  return (
    <div>
      <div className="grid g3">
        <Select label="Combine with" value={other} onChange={(v) => { setOther(v); setRk('') }} none="Choose a dataset" options={others.map((d) => [d.id, d.name])} />
        <Select label="How" value={mode} onChange={setMode} options={[['join', 'Match rows by a key column (join)'], ['append', 'Stack the rows underneath (append)']]} />
        {mode === 'join' && <Select label="Keep" value={how} onChange={setHow} options={[['left', 'All my rows, plus matches'], ['inner', 'Only rows found in both'], ['outer', 'Everything from both'], ['right', 'All rows of the other table']]} />}
        {mode === 'join' && <Select label="Key column in this dataset" value={lk} onChange={setLk} none="Choose" options={C.all} />}
        {mode === 'join' && <Select label="Matching key in the other" value={rk} onChange={setRk} none="Choose" options={rcols} />}
      </div>
      <ErrorNote error={err} />
      {done && <div className="mt"><Notice kind="ok" title={`Saved as ${done.version.label}.`}>{done.detail}</Notice></div>}
      <div className="row mt"><Button variant="primary" disabled={busy || !other || (mode === 'join' && (!lk || !rk))} onClick={go}>{busy ? 'Combining…' : mode === 'join' ? 'Join the tables' : 'Append the rows'}</Button></div>
    </div>
  )
}

export default function WranglePage() {
  const { id, version, bump } = useWorkspace()
  const C = useColumns()
  const [steps, setSteps] = useState([])
  const [pv, setPv] = useState(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)
  const [done, setDone] = useState(null)
  async function check(list) {
    if (!list.length) return setPv(null)
    try { setPv(await api.post(`/api/datasets/${id}/transform/preview`, { operations: list, ordered: true, version })) } catch (e) { setPv({ errors: [e.message], columns: [] }) }
  }
  const add = (op) => { const n = [...steps, op]; setSteps(n); setDone(null); check(n) }
  const remove = (i) => { const n = steps.filter((_, j) => j !== i); setSteps(n); check(n) }
  async function apply() {
    setBusy(true); setErr(null)
    try { setDone(await api.post(`/api/datasets/${id}/transform`, { operations: steps, ordered: true, kind: 'edit', note: `Wrangling: ${steps.length} step(s)`, version })); setSteps([]); setPv(null); bump() } catch (e) { setErr(e) } finally { setBusy(false) }
  }
  return (
    <Page title="Wrangle" lead="Reshape your table step by step: filter, sort, sample, split, replace, group and summarise. Steps run in the order you add them, and you can preview the effect before anything is saved.">
      <div className="card pad"><Builder C={C} onAdd={add} /></div>
      {steps.length > 0 && <div className="section"><h2 style={{ marginBottom: 10 }}>Your steps ({steps.length})</h2>
        <div className="journey">{steps.map((o, i) => <div key={o.id} className="jrow" style={{ gridTemplateColumns: '30px minmax(0,1fr) auto' }}><Badge kind="info">{i + 1}</Badge><span>{describe(o)}</span><button className="btn link small" onClick={() => remove(i)}>Remove</button></div>)}</div>
        {pv?.errors?.length > 0 && <div className="mt-s"><Notice kind="bad" title="This will not work yet:">{pv.errors[0]}</Notice></div>}
        {pv && !pv.errors?.length && <div className="mt-s"><Disclose title="What it will do" sub="based on a sample of your rows" open>
          <ul className="plain mt-s">{(pv.details || []).map((d, i) => <li key={i}>{d}</li>)}</ul>
          {pv.columns.length > 0 && <div className="mt-s"><Table dense rows={pv.columns} rowKey={(r) => r.name + r.status} columns={[{ key: 'name', label: 'Column', render: (r) => <strong>{r.name}</strong> }, { key: 'status', label: '', render: (r) => <Badge>{r.status}</Badge> }]} /></div>}
        </Disclose></div>}
        <ErrorNote error={err} />
      </div>}
      {done && <div className="section"><Notice kind="ok" title={`Saved as ${done.version.label}.`}>{done.log.map((l) => l.detail).join('. ')} The agents are checking the new version.</Notice></div>}
      <div className="section"><Disclose title="Combine with another dataset" sub="join by a key column, or stack rows"><div className="mt-s"><Combine C={C} /></div></Disclose></div>
      <div className="sticky-bar"><span className="small muted">{steps.length ? `${steps.length} step${steps.length > 1 ? 's' : ''} ready to apply` : 'Add a step above.'}</span>
        <Button variant="primary" className="lg" disabled={busy || !steps.length || pv?.errors?.length > 0} onClick={apply}>{busy ? 'Applying…' : 'Apply as a new version'}</Button></div>
      <Footer back={{ to: `/d/${id}/clean`, label: 'Clean' }} next={{ to: `/d/${id}/explore`, label: 'Explore my data' }} />
    </Page>
  )
}
