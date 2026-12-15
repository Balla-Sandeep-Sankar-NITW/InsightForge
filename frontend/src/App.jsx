import { useEffect, useState } from 'react'
import { Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { api } from './api'
import { Login, useAuth } from './auth'
import Workspace from './components/Workspace'
import { ChromeProvider } from './components/Chrome'
import Account from './pages/Account'
import Guide from './pages/Guide'
import Terms from './pages/Terms'
import Home from './pages/Home'
import Overview from './pages/Overview'
import DataPage from './pages/DataPage'
import UnderstandPage from './pages/UnderstandPage'
import CleanPage from './pages/CleanPage'
import FeaturesPage from './pages/FeaturesPage'
import WranglePage from './pages/WranglePage'
import ExplorePage from './pages/ExplorePage'
import AnalyzePage from './pages/AnalyzePage'
import DimensionsPage from './pages/DimensionsPage'
import StatsPage from './pages/StatsPage'
import SelectFeaturesPage from './pages/SelectFeaturesPage'
import TimeSeriesPage from './pages/TimeSeriesPage'
import AnomaliesPage from './pages/AnomaliesPage'
import BuildPage from './pages/BuildPage'
import ResultsPage from './pages/ResultsPage'
import ModelPage from './pages/ModelPage'
import SharePage from './pages/SharePage'
import AgentsPage from './pages/AgentsPage'
import ExperimentsPage from './pages/ExperimentsPage'

// Free hosting puts idle servers to sleep; say so instead of showing a broken page. There is no background pinging:
// this appears when a real request fails (see api.js) and goes away on the next one that works.
function ConnectionBanner() {
  const [down, setDown] = useState(false)
  const [busy, setBusy] = useState(false)
  useEffect(() => { const h = (e) => setDown(!e.detail); window.addEventListener('if:server', h); return () => window.removeEventListener('if:server', h) }, [])
  if (!down) return null
  return (
    <div className="banner" role="status">The server was asleep and is waking up. This can take up to a minute. Your page will load by itself as soon as it is ready.{' '}
      <button className="btn sm" disabled={busy} onClick={async () => { setBusy(true); try { await api.get('/api/health') } catch { /* the banner stays */ } setBusy(false) }}>{busy ? 'Checking…' : 'Check now'}</button></div>)
}

export default function App() {
  const { loading, user } = useAuth()
  const { pathname } = useLocation()
  // The guide and the terms can be read without signing in.
  if (!user && !loading && (pathname === '/guide' || pathname === '/terms')) return <Routes><Route path="/guide" element={<Guide />} /><Route path="/terms" element={<Terms />} /></Routes>
  if (loading) return <div className="auth-main" style={{ minHeight: '100vh' }}><div className="skeleton" style={{ width: 220, height: 14 }} /></div>
  if (!user) return <Login />
  return (
    <ChromeProvider>
      <ConnectionBanner />
      <Routes>
        <Route path="/" element={<Home />} />
        <Route path="/account" element={<Account />} />
        <Route path="/guide" element={<Guide />} />
        <Route path="/terms" element={<Terms />} />
        <Route path="/d/:id" element={<Workspace />}>
          <Route index element={<Overview />} />
          <Route path="data" element={<DataPage />} />
          <Route path="understand" element={<UnderstandPage />} />
          <Route path="profile" element={<Navigate to="../understand" replace />} />
          <Route path="clean" element={<CleanPage />} />
          <Route path="clean/features" element={<FeaturesPage />} />
          <Route path="clean/wrangle" element={<WranglePage />} />
          <Route path="explore" element={<ExplorePage />} />
          <Route path="analyze" element={<AnalyzePage />} />
          <Route path="analyze/dimensions" element={<DimensionsPage />} />
          <Route path="analyze/stats" element={<StatsPage />} />
          <Route path="analyze/features" element={<SelectFeaturesPage />} />
          <Route path="analyze/timeseries" element={<TimeSeriesPage />} />
          <Route path="analyze/anomalies" element={<AnomaliesPage />} />
          <Route path="build" element={<BuildPage />} />
          <Route path="train" element={<Navigate to="../build" replace />} />
          <Route path="results" element={<ResultsPage />} />
          <Route path="results/:modelId" element={<ModelPage />} />
          <Route path="results/:modelId/:tab" element={<ModelPage />} />
          <Route path="share" element={<SharePage />} />
          <Route path="agents" element={<AgentsPage />} />
          <Route path="experiments" element={<ExperimentsPage />} />
        </Route>
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </ChromeProvider>
  )
}
