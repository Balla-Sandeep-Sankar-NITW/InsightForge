import { useEffect } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api, fmt } from '../api'
import { useAsync } from '../hooks'
import { useWorkspace } from '../components/Workspace'
import Plot from '../components/Plot'
import { FIT, METRIC_NAME, verdict } from '../lib/guide'
import { Badge, Button, Disclose, ErrorNote, Footer, Loading, Notice, Page, Table } from '../components/ui'

export const fitBadge = (s) => s && FIT[s] ? <Badge kind={FIT[s].kind}>{FIT[s].label}</Badge> : null

export default function ResultsPage() {
  const { id, revision, markVisited, agents } = useWorkspace()
  const nav = useNavigate()
  const list = useAsync(() => api.get(`/api/datasets/${id}/models`), [id, revision])
  useEffect(() => { markVisited('results') }, [])
  const rows = list.data?.models || []
  const evalRunning = agents.find((a) => a.agent === 'evaluation')?.status === 'running'

  if (list.loading && !list.data) return <Loading />
  if (list.error) return <ErrorNote error={list.error} />
  if (!rows.length) return (
    <Page title="Results" lead="Once you train a model, its results appear here: how good it is, why it predicts what it does, and a place to try it.">
      <div className="hero"><h2>No models yet</h2><p className="muted">Train your first model. Quick start does it in one click.</p><Button variant="primary" className="lg" onClick={() => nav(`/d/${id}/build`)}>Build a model</Button></div>
    </Page>)

  const best = rows.find((r) => r.is_best) || rows[0]
  const target = list.data.evaluation?.target
  const metricName = METRIC_NAME[best.primary] || best.primary
  const m = `/d/${id}/results/${best.id}`
  const tasks = [...new Set(rows.map((r) => r.task))].filter((t) => list.data.comparison_figures?.[t])
  return (
    <Page title="Results" lead={rows.length > 1 ? `${rows.length} models were trained and ranked on data they had never seen. Here is the winner.` : 'Your model was scored on data it had never seen.'}>
      {list.data.evaluation?.warnings?.length > 0 && <div className="mb"><Notice kind="warn" title="Worth knowing:">{list.data.evaluation.warnings.length > 2
        ? `${list.data.evaluation.warnings.length} models fit their training data better than new data. Compare train and test scores below, or choose a simpler model.`
        : list.data.evaluation.warnings.join(' · ')}</Notice></div>}
      <div className="hero accent">
        <div className="row between" style={{ alignItems: 'flex-start' }}>
          <div>
            <h2 style={{ fontSize: 22, margin: '0 0 8px' }}>Best model: {best.name} {best.tuned && <Badge>tuned</Badge>}</h2>
            <p style={{ fontSize: 15, maxWidth: 520 }}>{verdict(best, target)}</p>
            <div className="row">{fitBadge(best.status)}{best.cv && <span className="small muted">Cross-validation {fmt(best.cv.mean, 3)} ± {fmt(best.cv.std, 3)}</span>}</div>
          </div>
          <div className="right" style={{ flex: 'none' }}><div className="big-num">{fmt(best.score, 3)}</div><div className="small muted">{metricName} on unseen data</div></div>
        </div>
      </div>

      <div className="section"><h2>What would you like to do with it?</h2>
        <div className="grid g2">
          {best.task !== 'clustering' && <Link className="action-card" to={`${m}/explain`}><span className="t">Why does it predict this?</span><span className="d">Which columns matter most, and which way each one pushes the prediction.</span></Link>}
          <Link className="action-card" to={`${m}/predict`}><span className="t">Try it yourself</span><span className="d">Type in values for one row and get a prediction, with what moved it.</span></Link>
          <Link className="action-card" to={`${m}/charts`}><span className="t">See the charts</span><span className="d">{best.task === 'clustering' ? 'The groups it found, their sizes and profiles.' : 'Confusion matrix, curves and learning curve that show where it is strong or weak.'}</span></Link>
          {best.task !== 'clustering' && <Link className="action-card" to={`${m}/checks`}><span className="t">Deeper checks</span><span className="d">Tune the decision cut-off, test the probabilities, see lift and what each column does.</span></Link>}
          <Link className="action-card" to={`${m}/score`}><span className="t">Score a new file</span><span className="d">Upload new rows and download them with the model's predictions added.</span></Link>
          <Link className="action-card" to={`${m}/export`}><span className="t">Download or reproduce</span><span className="d">Save the trained pipeline, or retrain it with the same settings to confirm the result.</span></Link>
        </div>
      </div>

      <div className="section"><div className="row between"><h2>All models</h2>
        <Button size="sm" disabled={evalRunning} onClick={() => api.post(`/api/datasets/${id}/evaluate`, { model_ids: [best.id] })}>{evalRunning ? 'Evaluating…' : 'Re-run evaluation'}</Button></div>
        <div className="card"><Table rows={rows} rowKey={(r) => r.id} onRow={(r) => nav(`/d/${id}/results/${r.id}`)} columns={[
          { key: 'rank', label: '#', render: (r, i) => i + 1 },
          { key: 'name', label: 'Model', render: (r) => <span><strong>{r.name}</strong> {r.is_best && <Badge kind="ok">best</Badge>}</span> },
          { key: 'score', label: BEST_LABEL(rows), num: true, render: (r) => <strong>{fmt(r.score, 3)}</strong> },
          { key: 'fit', label: 'Fit', render: (r) => fitBadge(r.status) }]} /></div>
        {tasks.length > 0 && <div className="mt-s"><Disclose title="Compare train and test scores">{tasks.map((t) => <Plot key={t} figure={list.data.comparison_figures[t]} />)}</Disclose></div>}
      </div>
      <Footer back={{ to: `/d/${id}/build`, label: 'Build' }} next={{ to: `/d/${id}/share`, label: 'Insights and report' }} />
    </Page>
  )
}
const BEST_LABEL = (rows) => `Score (${METRIC_NAME[rows[0].primary] || rows[0].primary})`
