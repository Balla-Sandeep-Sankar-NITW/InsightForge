import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, ago } from '../api'
import { useAsync } from '../hooks'
import { useWorkspace } from '../components/Workspace'
import { Badge, Button, Disclose, DownloadButton, ErrorNote, Field, Footer, Loading, Notice, Page, Spinner } from '../components/ui'

const SECTIONS = [['summary', 'Summary and key numbers'], ['data', 'The data and its quality'], ['prep', 'Cleaning decisions and column edits'], ['explore', 'Exploring the data'],
  ['setup', 'How the models were set up'], ['results', 'Results for every model'], ['next', 'What to do next'], ['history', 'Experiment history'], ['activity', 'What the agents did'], ['appendix', 'Settings of the best model, and glossary']]

function ReportRow({ r, onChanged }) {
  const [edit, setEdit] = useState(false)
  const [title, setTitle] = useState(r.title)
  const [err, setErr] = useState(null)
  async function save() { try { await api.patch(`/api/reports/${r.id}`, { title }); setEdit(false); onChanged() } catch (e) { setErr(e) } }
  return (
    <div className="jrow" style={{ gridTemplateColumns: 'minmax(0, 1fr) auto' }}>
      <div>{edit ? <div className="row"><input type="text" autoFocus value={title} maxLength={120} onChange={(e) => setTitle(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && title.trim() && save()} /><Button variant="primary" size="sm" disabled={!title.trim()} onClick={save}>Save</Button><Button size="sm" onClick={() => { setEdit(false); setTitle(r.title) }}>Cancel</Button></div>
        : <><strong>{r.title}</strong><div className="small muted">{ago(r.created_at)}{r.summary ? ` · ${r.summary}` : ''}</div></>}
        <ErrorNote error={err} /></div>
      {!edit && <div className="row"><Button size="sm" onClick={() => setEdit(true)}>Rename</Button><DownloadButton variant="primary" path={`/api/reports/${r.id}/download`}>Download PDF</DownloadButton></div>}
    </div>
  )
}

export default function SharePage() {
  const { id, revision, agents, counts, openAsk, bump } = useWorkspace()
  const ins = useAsync(() => api.get(`/api/datasets/${id}/insights`), [id, revision])
  const reps = useAsync(() => api.get(`/api/datasets/${id}/reports`), [id, revision])
  const mods = useAsync(() => api.get(`/api/datasets/${id}/models`), [id, revision, counts.models])
  const [picked, setPicked] = useState(null)
  const sug = useAsync(() => api.get(`/api/datasets/${id}/report/suggest-title`), [id, counts.models])
  const [title, setTitle] = useState('')
  const [touched, setTouched] = useState(false)
  const [sections, setSections] = useState(new Set(SECTIONS.map((s) => s[0])))
  const [err, setErr] = useState(null)
  useEffect(() => { if (sug.data && !touched) setTitle(sug.data.title) }, [sug.data])
  const running = (n) => agents.find((a) => a.agent === n)?.status === 'running'
  const i = ins.data?.insights
  const modelRows = mods.data?.models || []
  const chosen = picked || new Set(modelRows.filter((m) => m.is_best).map((m) => m.id).slice(0, 1).concat(modelRows.length && !modelRows.some((m) => m.is_best) ? [modelRows[0].id] : []))

  async function generate() {
    setErr(null)
    try { await api.post(`/api/datasets/${id}/report`, { title: title.trim(), sections: SECTIONS.map((s) => s[0]).filter((k) => sections.has(k)), model_ids: [...chosen] }); setTimeout(bump, 500) } catch (e) { setErr(e) }
  }
  return (
    <Page title="Share what you found" lead="The Insights Agent explains the results in plain language, and the Report Agent turns everything you did here into a PDF.">
      <h2 style={{ marginBottom: 10 }}>Insights</h2>
      {ins.loading && !ins.data ? <Loading /> : !i ? (
        <div className="hero"><p className="muted">{counts.models ? 'Insights are written automatically after training. You can also generate them now.' : 'Insights appear once you have trained a model.'}</p>
          <Button variant="primary" disabled={!counts.models || running('insights')} onClick={() => api.post(`/api/datasets/${id}/insights`)}>{running('insights') ? 'Writing…' : 'Generate insights'}</Button></div>
      ) : (
        <div className="hero">
          <h2 style={{ fontSize: 18 }}>{i.headline}</h2>
          {i.summary && <p>{i.summary}</p>}
          <div className="grid g2 mt"><div><h4>What we found</h4><ul className="plain">{i.findings.map((x, k) => <li key={k}>{x}</li>)}</ul></div>
            <div><h4>What to do next</h4><ul className="plain">{i.recommendations.map((x, k) => <li key={k}>{x}</li>)}</ul></div></div>
          {i.risks.length > 0 && <div className="mt"><Notice kind="warn" title="Keep in mind:">{i.risks.join(' ')}</Notice></div>}
          <div className="row mt" style={{ justifyContent: 'flex-end' }}><Button size="sm" disabled={running('insights')} onClick={() => api.post(`/api/datasets/${id}/insights`)}>Refresh insights</Button></div>
        </div>)}
      <ErrorNote error={ins.error} />

      <div className="section"><h2 style={{ marginBottom: 10 }}>PDF report</h2>
        <div className="hero">
          <p>A full record of your work: the data and its quality, every cleaning decision, exploration, how each model was set up, results for all models, explanations, the experiment history and how to reproduce it.</p>
          <Field label="Report name" hint={sug.data && title !== sug.data.title ? 'you can use any name' : 'suggested for you'}>
            <input type="text" maxLength={120} value={title} onChange={(e) => { setTitle(e.target.value); setTouched(true) }} /></Field>
          {sug.data && title !== sug.data.title && <button className="chip mt-s" onClick={() => { setTitle(sug.data.title); setTouched(false) }}>Use suggested: {sug.data.title}</button>}
          {modelRows.length > 0 && <div className="mt"><Disclose title="Choose which models to include" sub={`${chosen.size} of ${modelRows.length} selected`} open={modelRows.length > 1}>
            <p className="small muted mt-s">Each model you tick gets its own section: scores, charts, what it relies on and how well it fits. Models you leave out are not mentioned.</p>
            <div className="row small mb"><button className="btn link" onClick={() => setPicked(new Set(modelRows.filter((m) => m.is_best).map((m) => m.id)))}>Best only</button><button className="btn link" onClick={() => setPicked(new Set(modelRows.map((m) => m.id)))}>All</button></div>
            <div className="scroll-list" style={{ maxHeight: 260 }}>{modelRows.map((m) => <label key={m.id}><input type="checkbox" checked={chosen.has(m.id)} onChange={() => setPicked((s) => { const n = new Set(s || chosen); n.has(m.id) ? n.delete(m.id) : n.add(m.id); return n })} />
              <span className="grow"><strong>{m.name}</strong> {m.is_best && <Badge kind="ok">best</Badge>}<span className="muted small"> · {m.task}</span></span><span className="muted small">{Number(m.score).toFixed(3)}</span></label>)}</div></Disclose></div>}
          <div className="mt"><Disclose title="Choose what to include" sub={`${sections.size} of ${SECTIONS.length} sections`}>
            <div className="grid g2 mt-s">{SECTIONS.map(([k, l]) => <label key={k} className="check"><input type="checkbox" checked={sections.has(k)} onChange={() => setSections((s) => { const n = new Set(s); n.has(k) ? n.delete(k) : n.add(k); return n })} /><span>{l}</span></label>)}</div></Disclose></div>
          <ErrorNote error={err} />
          <Button variant="primary" className="lg mt" disabled={running('report') || !sections.size || !title.trim()} onClick={generate}>
            {running('report') ? <><Spinner /> Writing your report…</> : reps.data?.length ? 'Generate a new report' : 'Generate PDF report'}</Button>
        </div>
        {reps.data?.length > 0 && <div className="journey mt-s">{reps.data.map((r) => <ReportRow key={r.id} r={r} onChanged={reps.reload} />)}</div>}
        {reps.data?.length > 0 && <p className="small muted mt-s">Renaming a report changes the file name you download. The title printed on its cover stays as it was when it was written.</p>}
      </div>

      <div className="section"><h2 style={{ marginBottom: 10 }}>Still curious?</h2>
        <div className="grid g2">
          <button className="action-card" onClick={openAsk}><span className="t">Ask the agents a question</span><span className="d">Why a model behaves as it does, what to try next, or a new chart.</span></button>
          <Link className="action-card" to={`/d/${id}/experiments`}><span className="t">Experiment history</span><span className="d">Every model you trained, so you can look back and compare.</span></Link>
        </div>
      </div>
      <Footer back={{ to: `/d/${id}/results`, label: 'Results' }} />
    </Page>
  )
}
