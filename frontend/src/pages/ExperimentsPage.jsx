import { useNavigate } from 'react-router-dom'
import { api, ago, fmt } from '../api'
import { useAsync } from '../hooks'
import { useWorkspace } from '../components/Workspace'
import { METRIC_NAME } from '../lib/guide'
import { Badge, Card, ErrorNote, Loading, Page, Table } from '../components/ui'

export default function ExperimentsPage() {
  const { id, revision } = useWorkspace()
  const nav = useNavigate()
  const { data, error } = useAsync(() => api.get(`/api/datasets/${id}/experiments`), [id, revision])
  if (error) return <ErrorNote error={error} />
  if (!data) return <Loading />
  const key = (r) => (r.task === 'regression' ? 'r2' : r.task === 'clustering' ? 'silhouette' : 'f1')
  return (
    <Page title="Experiment history" lead="Every model you have trained on this dataset, newest first. Click one to open it.">
      <Card flush>
        <Table rows={data.experiments} empty="No models yet. Train one on the Build step." rowKey={(r) => r.id} onRow={(r) => nav(`/d/${id}/results/${r.id}`)} columns={[
          { key: 'created_at', label: 'When', render: (r) => <span className="muted">{ago(r.created_at)}</span> },
          { key: 'name', label: 'Model', render: (r) => <span><strong>{r.name}</strong> {r.is_best && <Badge kind="ok">best</Badge>} {r.tuned && <Badge>tuned</Badge>}</span> },
          { key: 'task', label: 'What it does', render: (r) => (r.task === 'clustering' ? 'Finds groups' : `Predicts ${r.config.target}`) },
          { key: 'v', label: 'Data', render: (r) => `v${r.version_id.split('-v')[1]}` },
          { key: 'score', label: 'Score', num: true, render: (r) => <span><strong>{fmt(r.test?.[key(r)], 3)}</strong> <span className="muted small">{METRIC_NAME[key(r)]}</span></span> }]} />
      </Card>
    </Page>
  )
}
