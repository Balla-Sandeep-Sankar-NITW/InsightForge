import { Component } from 'react'

// If a page crashes while rendering, show what happened and a way out instead of a blank screen.
export default class ErrorBoundary extends Component {
  state = { error: null }
  static getDerivedStateFromError(error) { return { error } }
  componentDidCatch(error) { console.error(error) }
  render() {
    if (!this.state.error) return this.props.children
    return (
      <div style={{ maxWidth: 520, margin: '12vh auto', padding: 24 }}>
        <h1 style={{ marginBottom: 8 }}>Something went wrong on this page</h1>
        <p className="muted">Your data is safe. The page hit an unexpected problem. Reloading usually fixes it; if it keeps happening, go back to your datasets.</p>
        <pre className="json" style={{ margin: '14px 0' }}>{String(this.state.error?.message || this.state.error).slice(0, 300)}</pre>
        <div className="row"><button className="btn primary" onClick={() => window.location.reload()}>Reload the page</button><a className="btn" href="/" style={{ textDecoration: 'none' }}>All datasets</a></div>
      </div>
    )
  }
}
