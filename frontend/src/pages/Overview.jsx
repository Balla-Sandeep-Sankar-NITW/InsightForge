import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api } from '../api'
import { STEPS } from '../lib/guide'
import { useWorkspace } from '../components/Workspace'
import { Button, DownloadButton, Icon, Page, Spinner, Tool } from '../components/ui'

const LABEL = { done: 'Done', busy: 'Working…', action: 'Needs you', todo: '' }

export default function Overview() {
  const { id, statuses, next, openAsk, openAgents } = useWorkspace()
  const nav = useNavigate()
  const [rerun, setRerun] = useState(null)   // null | 'busy' | 'started' | error message
  async function reRun() {
    setRerun('busy')
    try { await api.post(`/api/datasets/${id}/pipeline/run`, { goal: 'analyze' }); setRerun('started'); setTimeout(() => setRerun(null), 6000) } catch (e) { setRerun(e.message) }
  }
  return (
    <Page title="Where you are" lead="Every step is one screen with one job. Follow the highlighted step, or jump to any step below. You can always come back.">
      <div className="hero accent">
        <h2>{next.done ? `All steps complete. ${next.label}` : `Next: ${next.label}`}</h2>
        <p className="muted" style={{ maxWidth: 560 }}>{next.why}</p>
        {next.busy ? <span className="row"><Spinner /> <span className="muted">The agents are working. This page updates by itself.</span></span>
          : <Button variant="primary" className="lg" onClick={() => nav(next.to)}>{next.label} <Icon name="arrow" size={15} /></Button>}
      </div>

      <div className="section"><h2>The steps</h2>
        <div className="journey">{STEPS.map((s) => {
          const st = statuses[s.key]
          return (
            <Link key={s.key} to={`/d/${id}/${s.key}`} className={`jrow ${st}`}>
              <span className="jn">{st === 'done' ? <Icon name="check" size={13} strokeWidth={3} /> : st === 'action' ? '!' : String(STEPS.indexOf(s) + 1).padStart(2, '0')}</span>
              <div><strong>{s.label}</strong><div className="small muted">{s.blurb}</div></div>
              <span className="small" style={{ color: st === 'action' ? 'var(--signal-ink)' : st === 'done' ? 'var(--ok)' : 'var(--mute)', fontWeight: 600 }}>{LABEL[st]}</span>
            </Link>)
        })}</div>
      </div>

      <div className="section"><h2>Analysis toolbox</h2>
        <div className="grid g3">
          <Tool to={`/d/${id}/analyze/stats`} icon="flask" tone="sky" title="Statistics" desc="Is the difference real? Are two columns related? What drives the outcome?" />
          <Tool to={`/d/${id}/analyze/dimensions`} icon="orbit" tone="violet" title="PCA, t-SNE, UMAP" desc="Squeeze many columns into a picture you can see, with loadings and 3D views." />
          <Tool to={`/d/${id}/analyze/features`} icon="list" tone="teal" title="Feature selection" desc="Which columns are worth keeping? Several methods vote." />
          <Tool to={`/d/${id}/analyze/timeseries`} icon="line" tone="amber" title="Time series" desc="Trend, seasonality and a backtested forecast." />
          <Tool to={`/d/${id}/analyze/anomalies`} icon="alert" tone="rose" title="Anomalies" desc="Find the rows that do not look like the rest, and see why." />
          <Tool to={`/d/${id}/clean/wrangle`} icon="table" tone="blue" title="Wrangle" desc="Filter, sort, sample, split, group and summarise, or join another dataset." />
        </div>
      </div>

      <div className="section"><h2>Available any time</h2>
        <div className="grid g3">
          <Tool onClick={openAsk} icon="chat" title="Ask the agents" desc="Questions about your data, a chart in plain English, or why a model behaves as it does." />
          <Tool onClick={openAgents} icon="pulse" tone="teal" title="Watch the agents" desc="See who is doing what right now, and every decision they made." />
          <Tool to={`/d/${id}/clean/features`} icon="wand" tone="amber" title="Feature ideas" desc="New columns that can help models, applied as a new data version." />
          <Tool to={`/d/${id}/experiments`} icon="flask" tone="violet" title="Experiment history" desc="Every model you trained, so you can look back and compare." />
          <div className="tool" style={{ cursor: 'default' }}><span className="t">Download the data</span><span className="d">The current version as a CSV file.</span><DownloadButton path={`/api/datasets/${id}/download`}>Download CSV</DownloadButton></div>
          <Tool onClick={reRun} title="Re-run the analysis" badge={rerun === 'busy' ? <Spinner /> : rerun === 'started' ? <span className="badge ok">Started: watch the agents indicator</span> : rerun ? <span className="badge bad">{rerun}</span> : null} desc="Profile and propose cleaning again from the current data." />
        </div>
      </div>
    </Page>
  )
}
