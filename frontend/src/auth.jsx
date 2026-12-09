import { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react'
import { api, session } from './api'
import { backoff } from './hooks'
import { STEPS } from './lib/guide'
import { Brand, Button, Icon, Spinner } from './components/ui'

const Ctx = createContext(null)
export const useAuth = () => useContext(Ctx)

export function AuthProvider({ children }) {
  const [state, setState] = useState({ loading: true, user: null, config: null, error: null })
  const load = useCallback(async () => {
    try {
      const config = await api.get('/api/auth/config')
      if (!config.enabled) return setState({ loading: false, user: { id: 'local', email: 'local@localhost', name: 'You' }, config, error: null })
      if (!session.token) return setState({ loading: false, user: null, config, error: null })
      try { const me = await api.get('/api/auth/me'); setState({ loading: false, user: me.user, config, error: null }) } catch { session.clear(); setState({ loading: false, user: null, config, error: null }) }
    } catch (e) { setState({ loading: false, user: null, config: null, error: e }) }
  }, [])
  useEffect(() => { load() }, [load])
  // The server may be asleep. While it does not answer, retry with growing gaps until it does, then stop.
  const attempts = useRef(0)
  const [gaveUp, setGaveUp] = useState(false)
  useEffect(() => {
    if (!state.error) { attempts.current = 0; setGaveUp(false); return undefined }
    if (attempts.current >= 6) { setGaveUp(true); return undefined }       // stop after a handful of tries; the sign-in screen then offers a manual retry
    const t = setTimeout(() => { attempts.current += 1; load() }, backoff(attempts.current))
    return () => clearTimeout(t)
  }, [state.error, load])
  useEffect(() => { const h = () => setState((s) => ({ ...s, user: null })); window.addEventListener('if:unauthorized', h); return () => window.removeEventListener('if:unauthorized', h) }, [])
  const value = {
    ...state, gaveUp, retry: () => { attempts.current = 0; setGaveUp(false); load() },
    signedIn: (token, user) => { session.set(token); setState((s) => ({ ...s, user })) },
    updateUser: (patch) => setState((s) => ({ ...s, user: { ...s.user, ...patch } })),
    logout: async () => { try { await api.post('/api/auth/logout') } catch { /* already out */ } session.clear(); setState((s) => ({ ...s, user: null })) },
    deleteAccount: async () => { await api.del('/api/auth/me'); session.clear(); setState((s) => ({ ...s, user: null })) },
  }
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>
}

export function passwordStrength(pw) {
  if (!pw) return 0
  let n = 0
  if (pw.length >= 8) n += 1
  if (pw.length >= 12) n += 1
  if (/[a-z]/.test(pw) && /[A-Z]/.test(pw)) n += 1
  if (/\d/.test(pw) && /[^A-Za-z0-9]/.test(pw)) n += 1
  return Math.max(1, Math.min(4, n))
}
const WORDS = ['Too short', 'Weak', 'Fair', 'Good', 'Strong']

export function PasswordField({ label = 'Password', value, onChange, autoComplete, meter, autoFocus, hint }) {
  const [show, setShow] = useState(false)
  const n = meter ? passwordStrength(value) : 0
  return (
    <label className="field"><span>{label}{hint && <span className="hint"> {hint}</span>}</span>
      <span className="pw"><input type={show ? 'text' : 'password'} value={value} onChange={(e) => onChange(e.target.value)} autoComplete={autoComplete} autoFocus={autoFocus} required />
        <button type="button" onClick={() => setShow(!show)} aria-label={show ? 'Hide password' : 'Show password'} title={show ? 'Hide' : 'Show'}><Icon name={show ? 'eyeoff' : 'eye'} size={16} /></button></span>
      {meter && value && <><span className={`strength s${n}`} aria-hidden="true">{[1, 2, 3, 4].map((i) => <i key={i} className={i <= n ? 'on' : ''} />)}</span><span className="small muted">{value.length < (meter === true ? 8 : meter) ? `Use at least ${meter === true ? 8 : meter} characters` : WORDS[n]}</span></>}
    </label>
  )
}

export function Login() {
  const { config, signedIn, error, retry, gaveUp } = useAuth()
  const [mode, setMode] = useState('signin')       // signin | signup | forgot | code
  const [stage, setStage] = useState('form')       // form | code (second step of forgot / code)
  const [name, setName] = useState('')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [digits, setDigits] = useState(['', '', '', '', '', ''])
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)
  const [dev, setDev] = useState(null)
  const [cool, setCool] = useState(0)
  const refs = useRef([])
  const min = config?.min_password_length || 8
  const canCode = config?.email_code_login !== false
  useEffect(() => { if (cool <= 0) return undefined; const t = setTimeout(() => setCool(cool - 1), 1000); return () => clearTimeout(t) }, [cool])
  const go = (m) => { setMode(m); setStage('form'); setErr(null); setDigits(['', '', '', '', '', '']); setPassword('') }
  const done = (r) => signedIn(r.token, r.user)
  const run = async (fn) => { setBusy(true); setErr(null); try { await fn() } catch (x) { setErr(x) } finally { setBusy(false) } }

  // Sign-up: the server emails a code first; the account is only created once the code is entered. (Servers with verification off sign you in at once.)
  const startSignup = () => run(async () => {
    const r = await api.post('/api/auth/register', { email, password, name })
    if (r.token) return done(r)
    setDev(r.dev_code || null); setStage('code'); setCool(30); setDigits(['', '', '', '', '', '']); setTimeout(() => refs.current[0]?.focus(), 50)
  })
  const submitPassword = (e) => { e.preventDefault(); if (mode === 'signup') startSignup(); else run(async () => done(await api.post('/api/auth/login', { email, password }))) }
  const sendCode = (e) => { e && e.preventDefault(); if (mode === 'signup') return startSignup(); run(async () => {
    const r = await api.post('/api/auth/request-code', { email, purpose: mode === 'forgot' ? 'reset' : 'signin' })
    setDev(r.dev_code || null); setStage('code'); setCool(30); setDigits(['', '', '', '', '', '']); setTimeout(() => refs.current[0]?.focus(), 50) }) }
  const finish = (code) => run(async () => {
    if (mode === 'forgot') done(await api.post('/api/auth/reset-password', { email, code, password }))
    else if (mode === 'signup') done(await api.post('/api/auth/register/verify', { email, code }))
    else done(await api.post('/api/auth/verify', { email, code }))
  }).then(() => {}).catch(() => {})
  function setDigit(i, v) {
    const d = v.replace(/\D/g, '')
    if (d.length > 1) { const arr = d.slice(0, 6).split(''); setDigits([...arr, ...Array(6 - arr.length).fill('')]); if (arr.length === 6 && (mode !== 'forgot' || password)) finish(arr.join('')); return }
    const next = digits.slice(); next[i] = d; setDigits(next)
    if (d && i < 5) refs.current[i + 1]?.focus()
    if (next.every(Boolean) && (mode !== 'forgot' || password)) finish(next.join(''))
  }

  const art = (
    <aside className="auth-art">
      <Brand />
      <div>
        <h1>Think deeper.<br /><em>Discover more.</em></h1>
        <p className="sub">Transform raw data into meaningful insights. Uncover hidden patterns, understand trends, and turn complex information into clarity.</p>
        <blockquote className="auth-quote">Concentrate more on data analysis, not on coding.</blockquote>
      </div>
      <span />
    </aside>)
  const legal = <p className="auth-legal"><a href="/guide" target="_blank" rel="noopener">Guide</a><span>·</span><a href="/terms" target="_blank" rel="noopener">Terms and conditions</a></p>

  if (error) return (
    <div className="auth">{art}
      <main className="auth-main"><div className="auth-card">
        <h2>Waiting for the server</h2>
        <p className="muted">{gaveUp ? 'It is still not answering. Give it another minute, then try again.' : 'It has not answered yet. If it has been idle it can take up to a minute to start. We try again a few times on our own.'}</p>
        {!gaveUp && <p className="row small muted"><Spinner /> Retrying…</p>}
        <Button className="mt-s" variant={gaveUp ? 'primary' : undefined} onClick={retry}>{gaveUp ? 'Try again' : 'Try now'}</Button>
      </div></main></div>)

  const tabs = (mode === 'signin' || mode === 'signup') && stage === 'form'
  return (
    <div className="auth">{art}
      <main className="auth-main"><div className="auth-card">
        <span className="brand-m"><Brand /></span>
        {tabs && <div className="auth-tabs" role="tablist">
          <button role="tab" aria-selected={mode === 'signin'} className={mode === 'signin' ? 'on' : ''} onClick={() => go('signin')}>Sign in</button>
          <button role="tab" aria-selected={mode === 'signup'} className={mode === 'signup' ? 'on' : ''} onClick={() => go('signup')}>Create account</button></div>}

        {tabs && <form onSubmit={submitPassword}>
          <h2>{mode === 'signin' ? 'Welcome back' : 'Create your account'}</h2>
          <p className="muted">{mode === 'signin' ? 'Sign in with your email and password.' : 'We will email you a 6-digit code to confirm your address.'}</p>
          <div className="col mt" style={{ gap: 14 }}>
            {mode === 'signup' && <label className="field"><span>Name <span className="hint">(optional)</span></span><input type="text" autoComplete="name" value={name} onChange={(e) => setName(e.target.value)} maxLength={60} /></label>}
            <label className="field"><span>Email address</span><input type="email" required autoFocus autoComplete="email" placeholder="you@company.com" value={email} onChange={(e) => setEmail(e.target.value)} /></label>
            <PasswordField value={password} onChange={setPassword} autoComplete={mode === 'signin' ? 'current-password' : 'new-password'} meter={mode === 'signup' ? min : false} hint={mode === 'signup' ? `(at least ${min} characters)` : undefined} />
          </div>
          {err && <div className="notice bad mt-s" role="alert">{err.message}</div>}
          <Button variant="primary" className="lg mt" type="submit" disabled={busy || !email.includes('@') || !password} style={{ width: '100%' }}>{busy ? (mode === 'signup' ? 'Sending code…' : 'One moment…') : mode === 'signin' ? 'Sign in' : 'Continue'}</Button>
          <div className="row between mt">
            {mode === 'signin' ? <button type="button" className="btn link" onClick={() => go('forgot')}>Forgot password?</button> : <span className="small muted">Already have an account? <button type="button" className="btn link" onClick={() => go('signin')}>Sign in</button></span>}
          </div>
          {mode === 'signup' && <p className="small muted mt" style={{ marginBottom: 0 }}>By creating an account you agree to the <a href="/terms" target="_blank" rel="noopener">Terms and conditions</a>.</p>}
          {canCode && mode === 'signin' && <><div className="divider">or</div><Button type="button" style={{ width: '100%' }} onClick={() => go('code')}>Email me a sign-in code instead</Button></>}
        </form>}

        {mode === 'forgot' && stage === 'form' && <form onSubmit={sendCode}>
          <h2>Reset your password</h2>
          <p className="muted">We email a 6-digit code to prove the address is yours. This is the only time we need to send an email.</p>
          <label className="field mt"><span>Email address</span><input type="email" required autoFocus autoComplete="email" value={email} onChange={(e) => setEmail(e.target.value)} /></label>
          <PasswordField label="New password" value={password} onChange={setPassword} autoComplete="new-password" meter={min} />
          {err && <div className="notice bad mt-s" role="alert">{err.message}</div>}
          <Button variant="primary" className="lg mt" type="submit" disabled={busy || !email.includes('@') || password.length < min} style={{ width: '100%' }}>{busy ? 'Sending…' : 'Email me the code'}</Button>
          <p className="mt"><button type="button" className="btn link" onClick={() => go('signin')}>Back to sign in</button></p>
        </form>}

        {mode === 'code' && stage === 'form' && <form onSubmit={sendCode}>
          <h2>Sign in with a code</h2>
          <p className="muted">We email you a 6-digit code. It expires in {config?.expires_minutes || 10} minutes.</p>
          <label className="field mt"><span>Email address</span><input type="email" required autoFocus autoComplete="email" value={email} onChange={(e) => setEmail(e.target.value)} /></label>
          {err && <div className="notice bad mt-s" role="alert">{err.message}</div>}
          <Button variant="primary" className="lg mt" type="submit" disabled={busy || !email.includes('@')} style={{ width: '100%' }}>{busy ? 'Sending code…' : 'Send code'}</Button>
          <p className="mt"><button type="button" className="btn link" onClick={() => go('signin')}>Use my password instead</button></p>
        </form>}

        {stage === 'code' && <div>
          <h2>{mode === 'signup' ? 'Confirm your email' : 'Enter your code'}</h2>
          <p className="muted">We sent a 6-digit code to <strong>{email}</strong>.{mode === 'forgot' ? ' Entering it sets your new password.' : mode === 'signup' ? ' Entering it creates your account.' : ''} Check your spam folder if it does not arrive.</p>
          <div className="otp mt" onPaste={(e) => { e.preventDefault(); setDigit(0, e.clipboardData.getData('text')) }}>
            {digits.map((d, i) => <input key={i} ref={(el) => (refs.current[i] = el)} inputMode="numeric" maxLength={1} autoComplete="one-time-code" aria-label={`Digit ${i + 1}`} value={d} disabled={busy}
              onChange={(e) => setDigit(i, e.target.value)} onKeyDown={(e) => { if (e.key === 'Backspace' && !digits[i] && i > 0) refs.current[i - 1]?.focus() }} />)}
          </div>
          {dev && <div className="notice info mt-s"><strong>Development mode.</strong> Email delivery is not set up on this server, so your code is <code>{dev}</code>. <button className="btn link" onClick={() => { setDigits(dev.split('')); finish(dev) }}>Use it</button></div>}
          {err && <div className="notice bad mt-s" role="alert">{err.message}</div>}
          <div className="row between mt"><button className="btn link" onClick={() => (mode === 'signup' ? (setStage('form'), setErr(null)) : go(mode === 'code' ? 'signin' : 'forgot'))}>{mode === 'signup' ? 'Change email' : 'Back'}</button>
            <button className="btn link" disabled={cool > 0 || busy} onClick={sendCode}>{cool > 0 ? `Resend in ${cool}s` : 'Resend code'}</button></div>
        </div>}
        {legal}
      </div></main>
    </div>
  )
}
