import { useEffect } from 'react'
import { useWorkspace } from '../components/Workspace'
import { Footer, Page, Tool } from '../components/ui'

export default function AnalyzePage() {
  const { id, markVisited } = useWorkspace()
  useEffect(() => { markVisited('analyze') }, [])
  return (
    <Page title="Analyze in depth" lead="Tools for the questions an analyst asks before, and instead of, building a model. Every one works on your current data and explains its answer in plain language. All of this is optional.">
      <div className="grid g2">
        <Tool to={`/d/${id}/analyze/stats`} icon="flask" tone="sky" title="Statistics" desc="Compare groups, test relationships, check normality, and find what drives an outcome. Each test comes with a plain-language verdict and effect size." />
        <Tool to={`/d/${id}/analyze/dimensions`} icon="orbit" tone="violet" title="Dimensionality reduction" desc="PCA, Kernel PCA, SVD, ICA, Factor analysis, LDA, t-SNE, UMAP and Isomap, with scree plots, 2D and 3D maps, loadings and biplots." />
        <Tool to={`/d/${id}/analyze/features`} icon="list" tone="teal" title="Feature selection" desc="Five methods vote on which columns are worth keeping, and flag duplicates and near-constant columns." />
        <Tool to={`/d/${id}/analyze/timeseries`} icon="line" tone="amber" title="Time series" desc="Separate trend from seasonality, test stability, and get a backtested forecast with a confidence range." />
        <Tool to={`/d/${id}/analyze/anomalies`} icon="alert" tone="rose" title="Anomaly detection" desc="Find rows that look unlike the rest across many columns at once, see why, then flag or remove them." />
        <Tool to={`/d/${id}/clean/wrangle`} icon="table" tone="blue" title="Wrangle" desc="Filter, sort, sample, split, find and replace, group and summarise, or join another dataset. Preview before it applies." />
      </div>
      <Footer back={{ to: `/d/${id}/explore`, label: 'Explore' }} next={{ to: `/d/${id}/build`, label: 'Build a model' }} />
    </Page>
  )
}
