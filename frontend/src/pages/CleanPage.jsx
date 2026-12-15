import { useEffect, useMemo, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api } from '../api'
import { useAsync } from '../hooks'
import { useWorkspace } from '../components/Workspace'
import { Badge, Button, Disclose, Empty, ErrorNote, Footer, Icon, Loading, Notice, Page, Spinner, Table } from '../components/ui'

const STRATS = ['mean', 'median', 'mode', 'constant']
const ENC = [['onehot', 'A yes/no column per category'], ['label', 'Number them 0, 1, 2…'], ['frequency', 'How common each one is']]
const SCALE = [['standard', 'Standardise'], ['minmax', 'Scale to 0–1'], ['robust', 'Robust to outliers']]

// Optional conversions: the user picks exactly which columns, and how.
function Picker({ ops, methods, title, intro, picked, setPicked, overrides, setOverrides }) {
  if (!ops.length) return null
  const on = (o) => picked.has(o.id)
  const set = (ids, value) => setPicked((s) => { const n = new Set(s); ids.forEach((i) => (value ? n.add(i) : n.delete(i))); return n })
  const count = ops.filter(on).length
  return (
    <Disclose title={title} sub={`${count} of ${ops.length} columns chosen`}>
      <p className="small muted mt-s">{intro}</p>
      <div className="row small mb"><button className="btn link" onClick={() => set(ops.map((o) => o.id), true)}>Select all</button><button className="btn link" onClick={() => set(ops.map((o) => o.id), false)}>None</button></div>
      <div className="scroll-list" style={{ maxHeight: 320 }}>
        {ops.map((o) => {
          const method = overrides[o.id]?.method || o.params.method
          const n = o.meta?.n_categories
          return (
            <div key={o.id} className="row" style={{ padding: '6px 10px', borderBottom: '1px solid #f0f2f5' }}>
              <label className="check grow" style={{ alignItems: 'center' }}><input type="checkbox" checked={on(o)} onChange={() => set([o.id], !on(o))} /><span><strong>{o.column}</strong>{n ? <span className="muted small"> · {n} categories</span> : null}</span></label>
              {on(o) && <select style={{ width: 250 }} value={method} onChange={(e) => setOverrides({ ...overrides, [o.id]: { method: e.target.value } })} aria-label={`How to convert ${o.column}`}>{methods.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select>}
              {on(o) && method === 'onehot' && n > 15 && <span className="small" style={{ color: 'var(--warn)' }}>adds {n} columns</span>}
            </div>)
        })}
      </div>
    </Disclose>
  )
}

function Op({ o, on, toggle, overrides, setOverrides, locked }) {
  return (
    <div className={`op ${on ? '' : 'off'}`}>
      <input type="checkbox" disabled={locked} checked={on} onChange={toggle} aria-label={o.title} />
      <div>
        <div><strong>{o.title}</strong> {o.important && <Badge kind="warn">changes data</Badge>}</div>
        <div className="muted small">{o.reason}</div>
        {o.llm_note && <div className="small" style={{ color: 'var(--signal-ink)' }}>Agent note: {o.llm_note}</div>}
      </div>
      <div>{o.type === 'impute' && o.params.strategy !== 'constant' && !locked && (
        <select style={{ width: 112 }} value={overrides[o.id]?.strategy || o.params.strategy} onChange={(e) => setOverrides({ ...overrides, [o.id]: { strategy: e.target.value } })} aria-label="Fill with">
          {STRATS.map((s) => <option key={s}>{s}</option>)}</select>)}</div>
    </div>
  )
}

export default function CleanPage() {
  const { id, revision, bump, agents, reloadDataset } = useWorkspace()
  const nav = useNavigate()
  const plan = useAsync(() => api.get(`/api/datasets/${id}/cleaning/plan`), [id, revision])
  const versions = useAsync(() => api.get(`/api/datasets/${id}/versions`), [id, revision])
  const [picked, setPicked] = useState(new Set())
  const [overrides, setOverrides] = useState({})
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)
  const p = plan.data?.plan
  useEffect(() => { if (p) { setPicked(new Set(p.operations.filter((o) => o.default_selected).map((o) => o.id))); setOverrides({}) } }, [plan.data?.plan_id])

  const groups = useMemo(() => {
    const ops = p?.operations || []
    return { check: ops.filter((o) => o.important && !['encoding', 'scaling'].includes(o.category)), encode: ops.filter((o) => o.category === 'encoding'), scale: ops.filter((o) => o.category === 'scaling'),
      routine: ops.filter((o) => !o.important && !['encoding', 'scaling'].includes(o.category)) }
  }, [p])
  const cleaning = agents.find((a) => a.agent === 'cleaning')?.status
  const toggle = (oid) => () => setPicked((s) => { const n = new Set(s); n.has(oid) ? n.delete(oid) : n.add(oid); return n })

  async function decide(kind) {
    setBusy(true); setErr(null)
    try {
      if (kind === 'approve') await api.post(`/api/datasets/${id}/cleaning/approve`, { plan_id: plan.data.plan_id, approved_ops: [...picked], overrides })
      else await api.post(`/api/datasets/${id}/cleaning/reject`, { plan_id: plan.data.plan_id })
      setTimeout(() => { plan.reload(); bump(); reloadDataset() }, 800)
    } catch (e) { setErr(e) } finally { setBusy(false) }
  }

  if (plan.error) return <ErrorNote error={plan.error} />
  if (!plan.data) return <Loading />
  async function recheck() {
    setBusy(true); setErr(null)
    try { await api.post(`/api/datasets/${id}/pipeline/run`, { goal: 'analyze' }); setTimeout(() => { plan.reload(); bump(); reloadDataset() }, 800) } catch (e) { setErr(e) } finally { setBusy(false) }
  }
  if (!p) {
    const working = ['running', 'waiting', 'not_started'].includes(cleaning)
    return (
      <Page title="Clean your data" lead={working ? 'The Cleaning Agent is inspecting your data for problems.' : cleaning === 'failed' ? 'The last check did not finish.' : 'The Cleaning Agent found nothing that needs fixing.'}>
        {working
          ? <div className="hero"><Spinner /> <span style={{ marginLeft: 8 }}>Looking for duplicates, empty values, odd types and outliers…</span></div>
          : cleaning === 'failed' ? <Notice kind="bad">The check was interrupted (for example by a server restart). Run it again to see what needs fixing.</Notice>
            : <Notice kind="ok">Your data looks clean.</Notice>}
        {!working && <p className="mt-s"><Button disabled={busy} onClick={recheck}>{busy ? 'Checking…' : 'Check my data again'}</Button></p>}
        {err && <ErrorNote error={err} />}
        <Footer back={{ to: `/d/${id}/understand`, label: 'Understand' }} next={{ to: `/d/${id}/explore`, label: 'Explore my data' }} />
      </Page>)
  }

  if (p.status === 'superseded') return (
    <Page title="Clean your data" lead="You changed your columns, so the earlier suggestions no longer fit. The Cleaning Agent is preparing fresh ones.">
      <div className="hero"><Spinner /> <span style={{ marginLeft: 8 }}>Checking the new version of your data…</span></div>
    </Page>)

  // ---- decided
  if (p.status !== 'pending') {
    const before = versions.data?.find((v) => v.id === p.version_id), after = versions.data?.find((v) => v.id === p.result_version_id)
    return (
      <Page title={p.status === 'applied' ? 'Cleaning done' : 'Cleaning skipped'} lead={p.status === 'applied' ? 'Your approved fixes were applied to a new version. The original upload is untouched.' : 'You chose to keep the data as it is.'}>
        {p.status === 'applied' && before && after && <div className="tiles mb">
          <div className="tile"><div className="v">{before.rows.toLocaleString()} → {after.rows.toLocaleString()}</div><div className="l">rows</div></div>
          <div className="tile"><div className="v">{before.cols} → {after.cols}</div><div className="l">columns</div></div>
          <div className="tile"><div className="v">{(p.applied_ops || []).length}</div><div className="l">fixes applied</div></div></div>}
        {p.log && <Disclose title="What was changed" sub={`${p.log.length} operations`}><Table dense rows={p.log} columns={[{ key: 'detail', label: 'Result' }, { key: 'status', label: '', render: (r) => <Badge kind={r.status === 'applied' ? 'ok' : 'bad'}>{r.status}</Badge> }]} /></Disclose>}
        <div className="grid g2 mt">
          <Link className="action-card" to={`/d/${id}/clean/features`}><span className="t">Optional: add feature ideas</span><span className="d">New columns such as ratios and logs that can help models. Creates another version.</span></Link>
          <Link className="action-card" to={`/d/${id}/clean/wrangle`}><span className="t">Wrangle the table</span><span className="d">Filter, sort, sample, split columns, group and summarise, or join another dataset.</span></Link>
          <Link className="action-card" to={`/d/${id}/data`}><span className="t">Compare versions</span><span className="d">See exactly how the cleaned data differs from the original.</span></Link>
        </div>
        <Footer back={{ to: `/d/${id}/understand`, label: 'Understand' }} next={{ to: `/d/${id}/explore`, label: 'Explore my data' }} />
      </Page>)
  }

  // ---- needs a decision
  const n = p.operations.length
  const list = (arr) => arr.map((o) => <Op key={o.id} o={o} on={picked.has(o.id)} toggle={toggle(o.id)} overrides={overrides} setOverrides={setOverrides} />)
  return (
    <Page title="Review the proposed fixes" lead={`The Cleaning Agent found ${n} things worth fixing. Nothing is changed until you approve, and the original data is always kept.`}>
      {p.summary && <Notice kind="info" title={p.summary_source === 'llm' ? "Agent's review:" : ''}>{p.summary}</Notice>}
      {p.notes.map((t, i) => <div key={i} className="mt-s"><Notice kind="warn">{t}</Notice></div>)}
      <ErrorNote error={err} />

      {groups.check.length > 0 && <div className="section"><h2>Look at these first</h2><p className="muted small">These remove or reshape data, so they deserve a quick check.</p>
        <div className="card">{list(groups.check)}</div></div>}
      {groups.routine.length > 0 && <div className="section"><Disclose title="Routine fixes" sub={`${groups.routine.filter((o) => picked.has(o.id)).length} of ${groups.routine.length} selected · safe and recommended`}><div style={{ margin: '0 -16px' }}>{list(groups.routine)}</div></Disclose></div>}
      {(groups.encode.length > 0 || groups.scale.length > 0) && <div className="section"><h2>Optional conversions</h2>
        <p className="muted small">Models do these automatically while training, so you can skip them. Choose columns only if you want a converted copy of your data.</p>
        <div className="col">
          <Picker ops={groups.encode} methods={ENC} title="Convert categories to numbers" intro="Choose exactly which columns to convert, and how." picked={picked} setPicked={setPicked} overrides={overrides} setOverrides={setOverrides} />
          <Picker ops={groups.scale} methods={SCALE} title="Put numbers on the same scale" intro="Useful for some model types. Choose which columns to rescale." picked={picked} setPicked={setPicked} overrides={overrides} setOverrides={setOverrides} />
        </div></div>}

      <div className="sticky-bar">
        <span className="small muted">{picked.size} of {n} fixes selected</span>
        <span className="row">
          <Button variant="danger" disabled={busy} onClick={() => decide('reject')}>Skip cleaning</Button>
          <Button variant="primary" className="lg" disabled={busy || !picked.size} onClick={() => decide('approve')}>{busy ? 'Applying…' : `Apply ${picked.size} fix${picked.size === 1 ? '' : 'es'}`} {!busy && <Icon name="arrow" size={14} />}</Button>
        </span>
      </div>
    </Page>
  )
}
