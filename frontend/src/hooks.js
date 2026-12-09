import { useCallback, useEffect, useRef, useState } from 'react'

// Runs an async function and tracks loading / error. `deps` re-run it; `reload()` re-runs on demand.
export function useAsync(fn, deps = [], { keepPrevious = true } = {}) {
  const [state, setState] = useState({ data: null, error: null, loading: true })
  const seq = useRef(0)
  const run = useCallback(() => {
    const id = ++seq.current
    setState((s) => ({ data: keepPrevious ? s.data : null, error: null, loading: true }))
    return Promise.resolve().then(fn).then(
      (data) => { if (id === seq.current) setState({ data, error: null, loading: false }) },
      (error) => { if (id === seq.current) setState((s) => ({ data: keepPrevious ? s.data : null, error, loading: false })) })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)
  useEffect(() => { run() }, [run])
  return { ...state, reload: run }
}

export function useInterval(fn, ms, active = true) {
  const ref = useRef(fn)
  ref.current = fn
  useEffect(() => {
    if (!active) return undefined
    const id = setInterval(() => ref.current(), ms)
    return () => clearInterval(id)
  }, [ms, active])
}

export function useLocalState(key, initial) {
  const [v, setV] = useState(() => { try { const s = localStorage.getItem(key); return s ? JSON.parse(s) : initial } catch { return initial } })
  useEffect(() => { try { localStorage.setItem(key, JSON.stringify(v)) } catch { /* ignore */ } }, [key, v])
  return [v, setV]
}

// Backoff schedule for reaching the server: patient at first, then never faster than once every 30 seconds.
export const backoff = (attempt) => Math.min(30000, 2000 * 2 ** Math.min(attempt, 4))
