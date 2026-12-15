// API client: base URL from VITE_API_URL (empty = same origin / dev proxy), bearer token, streaming and downloads.
const BASE = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '')
const TOKEN_KEY = 'if_token'

export const session = {
  get token() { try { return localStorage.getItem(TOKEN_KEY) } catch { return null } },
  set(t) { try { localStorage.setItem(TOKEN_KEY, t) } catch { /* ignore */ } },
  clear() { try { localStorage.removeItem(TOKEN_KEY) } catch { /* ignore */ } },
}
const headers = (extra = {}) => ({ ...(session.token ? { Authorization: `Bearer ${session.token}` } : {}), ...extra })

// Whether the server is answering is learned from the requests people actually make (no background pinging):
// a network failure or a 502/503/504 marks it down, and the next successful request marks it up again.
let serverUp = true
export const signal = (up) => { if (up !== serverUp) { serverUp = up; window.dispatchEvent(new CustomEvent('if:server', { detail: up })) } }

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

// A sleeping host (Render's free tier, for example) takes up to a minute to start. While it does, requests fail with a network
// error or a 502/503/504. One shared loop asks /api/health until the server answers, so every waiting request retries together.
let waking = null
function waitForServer() {
  if (!waking) {
    waking = (async () => {
      for (let i = 0; i < 40; i += 1) {            // about 2 minutes
        try { const r = await fetch(BASE + '/api/health', { cache: 'no-store' }); if (r.ok) { signal(true); return true } } catch { /* still starting */ }
        await sleep(i < 5 ? 2000 : 4000)
      }
      return false
    })().finally(() => { waking = null })
  }
  return waking
}

async function request(path, opts = {}) {
  const method = (opts.method || 'GET').toUpperCase()
  let res
  for (let attempt = 0; ; attempt += 1) {
    let failed = false
    try { res = await fetch(BASE + path, { ...opts, headers: headers(opts.headers) }); failed = [502, 503, 504].includes(res.status) } catch { failed = true }
    if (!failed) break
    signal(false)
    // Reading data is safe to repeat, so wait for the server and ask again. Changes (upload, delete, ...) are not repeated automatically.
    if (method !== 'GET' || attempt >= 2 || !(await waitForServer())) {
      if (method !== 'GET') waitForServer()  // start waking it anyway, so the next try works
      throw new Error(method === 'GET' ? 'The server did not wake up in time. Please try again in a moment.' : 'The server was asleep and is starting now. Please try again in a few seconds.')
    }
  }
  signal(true)
  if (!res.ok) {
    if (res.status === 401 && !path.startsWith('/api/auth/')) { session.clear(); window.dispatchEvent(new Event('if:unauthorized')) }
    let msg = res.statusText
    try { const j = await res.json(); msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail || j) } catch { /* not json */ }
    throw new Error(msg)
  }
  const type = res.headers.get('content-type') || ''
  return type.includes('application/json') ? res.json() : res
}
const json = (method, body) => ({ method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body ?? {}) })
const qs = (params = {}) => {
  const p = Object.entries(params).filter(([, v]) => v !== undefined && v !== null && v !== '')
  return p.length ? '?' + new URLSearchParams(p).toString() : ''
}

// ---------------------------------------------------------------------------------------------------- client cache
// Pages keep asking for the same things (the profile alone is read by four screens), and every request is a round trip to a server
// that may be far away. Reads of data that only changes when something is done to the dataset are kept for a short while and
// shared between callers; identical requests made at the same moment travel once. Anything that changes data (every POST / PATCH /
// DELETE) empties the cache, as does `invalidate()`, which the workspace calls when an agent finishes. Errors are never cached.
const CACHE_MS = 30000
const CACHEABLE = [/^\/api\/datasets(\?|$)/, /^\/api\/datasets\/[^/?]+(\?|$)/, /\/(versions|profile|eda|eda\/charts|preview|columns\/values)(\?|$)/,
  /\/analysis\/[a-z-]+\/methods(\?|$)/, /^\/api\/(system|training\/algorithms)(\?|$)/]
const cache = new Map()
const inflight = new Map()
let generation = 0
const copy = (v) => (typeof structuredClone === 'function' ? structuredClone(v) : JSON.parse(JSON.stringify(v)))  // callers may modify what they get

export function invalidate() { generation += 1; cache.clear(); inflight.clear() }

function cachedGet(url) {
  if (!CACHEABLE.some((re) => re.test(url))) return request(url)
  const key = `${session.token || ''}|${url}`
  const hit = cache.get(key)
  if (hit && Date.now() - hit.t < CACHE_MS) return Promise.resolve(copy(hit.data))
  if (!inflight.has(key)) {
    const gen = generation
    const p = request(url).then((data) => {
      if (gen === generation && data && typeof data === 'object' && !(data instanceof Response)) {
        cache.set(key, { t: Date.now(), data })
        if (cache.size > 80) cache.delete(cache.keys().next().value)
      }
      return data
    }).finally(() => { if (inflight.get(key) === p) inflight.delete(key) })
    inflight.set(key, p)
  }
  return inflight.get(key).then(copy)
}

const changing = (fn) => (...a) => { invalidate(); return fn(...a).finally(invalidate) }  // before: no stale read while it runs; after: nothing from before it survives

export const api = {
  get: (path, params) => cachedGet(path + qs(params)),
  post: changing((path, body) => request(path, json('POST', body))),
  patch: changing((path, body) => request(path, json('PATCH', body))),
  del: changing((path) => request(path, { method: 'DELETE' })),
  postForm: changing((path, form, params) => request(path + qs(params), { method: 'POST', body: form })),
  upload: changing((file) => { const f = new FormData(); f.append('file', file); return request('/api/datasets', { method: 'POST', body: f }) }),
}
session.clear = ((orig) => function clear() { invalidate(); return orig.call(this) })(session.clear)  // signing out must not leave anyone's data behind
session.set = ((orig) => function set(t) { invalidate(); return orig.call(this, t) })(session.set)

// Authenticated file download (links cannot carry the token, so fetch the bytes and save them).
export async function download(path, filename) {
  const res = await request(path)
  const blob = await res.blob()
  const cd = res.headers.get('content-disposition') || ''
  const name = filename || (cd.match(/filename="?([^";]+)"?/) || [])[1] || 'download'
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 2000)
}

// Server-Sent Events over fetch, so the bearer token can be sent. Resumes from the last id after a drop. Returns close().
export function stream(path, params, onEvent, onEnd) {  // returns close(); close.last() is the id of the last event seen
  let closed = false, last = params?.after || 0, fails = 0
  const ctrl = new AbortController()
  const run = async () => {
    while (!closed) {
      try {
        const res = await fetch(BASE + path + qs({ ...params, after: last }), { headers: headers({ Accept: 'text/event-stream' }), signal: ctrl.signal })
        if (res.status === 401) { session.clear(); window.dispatchEvent(new Event('if:unauthorized')); return }
        if (!res.ok || !res.body) throw new Error('stream failed')
        fails = 0
        const reader = res.body.getReader(), dec = new TextDecoder()
        let buf = ''
        for (;;) {
          const { value, done } = await reader.read()
          if (done) break
          buf += dec.decode(value, { stream: true })
          let i
          while ((i = buf.indexOf('\n\n')) >= 0) {
            const block = buf.slice(0, i); buf = buf.slice(i + 2)
            if (block.startsWith(':')) continue
            if (block.includes('event: end')) { closed = true; onEnd && onEnd(); return }
            const line = block.split('\n').find((l) => l.startsWith('data:'))
            if (line) { try { const d = JSON.parse(line.slice(5)); last = d.id ?? last; onEvent(d) } catch { /* ignore */ } }
          }
        }
      } catch (e) { if (closed || e.name === 'AbortError') return }
      if (!closed) { fails += 1; await new Promise((r) => setTimeout(r, Math.min(30000, 1500 * 2 ** Math.min(fails - 1, 5)))) }  // back off while the server is away
    }
  }
  run()
  const close = () => { closed = true; ctrl.abort() }
  close.last = () => last
  return close
}

export const fmt = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v)) ? '–' : typeof v === 'number' ? (Math.abs(v) >= 1e5 || (Math.abs(v) < 1e-3 && v !== 0) ? v.toExponential(2) : Number(v.toFixed(d)).toString()) : String(v)
export const pct = (v, d = 1) => (v === null || v === undefined) ? '–' : `${(v * 100).toFixed(d)}%`
export const ago = (ts) => { if (!ts) return ''; const s = Math.max(0, Date.now() / 1000 - ts); if (s < 5) return 'just now'; if (s < 60) return `${Math.floor(s)}s ago`; if (s < 3600) return `${Math.floor(s / 60)}m ago`; if (s < 86400) return `${Math.floor(s / 3600)}h ago`; return `${Math.floor(s / 86400)}d ago` }
export const clock = (ts) => new Date(ts * 1000).toLocaleTimeString([], { hour12: false })
