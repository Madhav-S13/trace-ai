import { useEffect, useMemo, useRef, useState } from 'react'
import { api, fileUrl, videoUrl } from './api'
import { fmtBytes, fmtTime, groupIdentities, normalizeEvidence } from './adapters'

const TABS = ['Identities', 'Evidence', 'Graph and events', 'Case file', 'Log']
const STATE_TEXT = { pending: 'Waiting', running: 'Running', done: 'Done', warning: 'Partial', failed: 'Failed' }
const PAGE = 100

export default function RunView({ id, onChange, onDeleted }) {
  const [run, setRun] = useState(null)
  const [obs, setObs] = useState([])
  const [events, setEvents] = useState(null)
  const [tab, setTab] = useState('Identities')
  const [focus, setFocus] = useState(null)
  const [time, setTime] = useState(0)
  const [dur, setDur] = useState(0)
  const [notes, setNotes] = useState({ notes: '', flagged: [] })
  const [log, setLog] = useState({ text: '', offset: 0 })
  const [err, setErr] = useState('')
  const video = useRef()

  const status = run?.status
  const m5 = run?.modules?.[4]?.state
  const m6 = run?.modules?.[5]?.state

  // poll run status
  useEffect(() => {
    let live = true
    const tick = () => api.run(id).then((r) => { if (live) { setRun(r); onChange?.() } }).catch((e) => live && setErr(e.message))
    tick()
    if (status !== 'running') return () => { live = false }
    const t = setInterval(tick, 2000)
    return () => { live = false; clearInterval(t) }
  }, [id, status]) // eslint-disable-line

  // load outputs once their module has finished
  useEffect(() => {
    if (m5 === 'done' || m5 === 'warning')
      api.data(id, 'evidence_index').then((d) => setObs(normalizeEvidence(d))).catch(() => {})
  }, [id, m5])
  useEffect(() => {
    if (m6 === 'done' || m6 === 'warning') api.data(id, 'event_correlation').then(setEvents).catch(() => {})
  }, [id, m6])
  useEffect(() => { api.notes(id).then(setNotes).catch(() => {}) }, [id])

  // stream log
  useEffect(() => {
    if (tab !== 'Log' && status !== 'running') return
    const t = setInterval(() => api.log(id, log.offset).then((l) => l.text && setLog((p) => ({ text: p.text + l.text, offset: l.offset }))), 1500)
    return () => clearInterval(t)
  }, [id, tab, status, log.offset])

  const identities = useMemo(() => groupIdentities(obs), [obs])
  const colorOf = useMemo(() => Object.fromEntries(identities.map((g) => [g.key, g.color])), [identities])
  const keyOf = (o) => o.key
  const now = obs.filter((o) => o.ms != null && Math.abs(o.ms - time * 1000) <= 1500)
  const seek = (ms) => { if (video.current && ms != null) { video.current.currentTime = ms / 1000; video.current.play?.() } }
  const saveNotes = (n) => { setNotes(n); api.saveNotes(id, n).catch(() => {}) }
  const toggleFlag = (oid) => saveNotes({ ...notes, flagged: notes.flagged.includes(oid) ? notes.flagged.filter((x) => x !== oid) : [...notes.flagged, oid] })

  const del = async () => {
    if (!window.confirm(`Delete "${run.case_name}"?\n\nThis permanently removes its video, frames, face crops, results and notes from disk.`)) return
    try { await api.remove(id); onDeleted?.() } catch (e) { window.alert(e.message) }
  }

  if (err && !run) return <div className="page"><p className="error">{err}</p></div>
  if (!run) return <div className="page"><p className="muted">Loading case…</p></div>

  const job = run.job
  const failed = run.modules.find((m) => m.state === 'failed')

  return (
    <div className="page">
      <header className="run-head">
        <div>
          <h2 className="title">{run.case_name}</h2>
          <p className="muted">{run.video_name ?? 'Imported run'} · run {run.id}</p>
        </div>
        <div className="actions">
          {status === 'running' && <button onClick={() => api.cancel(id)}>Stop analysis</button>}
          {status !== 'running' && <button className="danger" onClick={del}>Delete case</button>}
          {status !== 'running' && job && failed && failed.n >= 5 && (
            <button className="primary" onClick={() => api.resume(id, failed.n).then(() => api.run(id).then(setRun))}>Retry from {failed.name.toLowerCase()}</button>
          )}
        </div>
      </header>

      <ol className="steps">
        {run.modules.map((m) => (
          <li key={m.n} className={`step ${m.state}`}>
            <span className="dot" />
            <span className="step-name">{m.name}</span>
            <span className="step-state">{STATE_TEXT[m.state]}</span>
          </li>
        ))}
      </ol>
      {failed && status !== 'running' && (
        <p className="error">{failed.name} failed. Open the Log tab to see why{failed.n >= 5 ? ', then retry from this step.' : '. Earlier steps must be re-run with a new analysis.'}</p>
      )}

      <section className="stage">
        <div className="player">
          {run.has_video
            ? <video ref={video} src={videoUrl(id)} controls onTimeUpdate={(e) => setTime(e.target.currentTime)} onLoadedMetadata={(e) => setDur(e.target.duration)} />
            : <p className="muted pad">The source video was not uploaded through this app, so playback is unavailable.</p>}
          <div className="timeline" aria-label="Face sightings along the video">
            {dur > 0 && obs.filter((o) => o.ms != null).map((o) => {
              const k = keyOf(o)
              return <button key={o.id} className={`tick ${focus && focus !== k ? 'dim' : ''}`}
                style={{ left: `${(o.ms / 1000 / dur) * 100}%`, background: colorOf[k] }}
                title={`${fmtTime(o.ms)} · ${identities.find((g) => g.key === k)?.label}`} onClick={() => seek(o.ms)} />
            })}
            {dur > 0 && <span className="playhead" style={{ left: `${(time / dur) * 100}%` }} />}
          </div>
          <p className="muted small">Each mark is one face sighting. Select a mark to jump to that moment{focus ? '' : '; select an identity below to isolate it'}.</p>
        </div>
        <div className="now panel">
          <h3>At {fmtTime(time * 1000)}</h3>
          {now.length === 0 ? <p className="muted">No faces within 1.5 s of the playhead.</p> : (
            <ul className="faces">
              {now.slice(0, 8).map((o) => (
                <li key={o.id}>
                  {o.crop && <img src={fileUrl(id, o.crop)} alt="" />}
                  <span style={{ color: colorOf[keyOf(o)] }}>{identities.find((g) => g.key === keyOf(o))?.label}</span>
                  {o.conf != null && <span className="muted small">{Math.round(o.conf * 100)}% detection confidence</span>}
                </li>
              ))}
            </ul>
          )}
        </div>
      </section>

      <nav className="tabs" role="tablist">
        {TABS.map((t) => <button key={t} role="tab" aria-selected={tab === t} className={tab === t ? 'on' : ''} onClick={() => setTab(t)}>{t}</button>)}
      </nav>

      {tab === 'Identities' && <Identities {...{ identities, focus, setFocus, id, seek, status, obs }} />}
      {tab === 'Evidence' && <Evidence {...{ id, obs, identities, keyOf, colorOf, seek, notes, toggleFlag, focus }} />}
      {tab === 'Graph and events' && <Graph {...{ id, run, events }} />}
      {tab === 'Case file' && <CaseFile {...{ run, job, notes, saveNotes, obs, identities }} />}
      {tab === 'Log' && <pre className="log">{log.text || 'No output yet.'}</pre>}
    </div>
  )
}

function Identities({ identities, focus, setFocus, id, seek, status, obs }) {
  if (!obs.length) return <p className="muted">{status === 'running' ? 'Identities appear once evidence indexing finishes.' : 'No faces were indexed for this run.'}</p>
  return (
    <div className="cards">
      <p className="muted summary">{(() => { const n = (k) => identities.find((g) => g.key === k)?.items.length ?? 0; const real = identities.filter((g) => !g.noise); return `${real.length} identities from ${real.reduce((a, g) => a + g.items.length, 0)} faces. ${n('not_embedded')} too small to compare, ${n('unassigned')} unmatched.` })()}</p>
      {identities.map((g) => (
        <article key={g.key} className={`card ${focus === g.key ? 'on' : ''}`} style={{ '--c': g.color }}>
          {g.best?.crop ? <img src={fileUrl(id, g.best.crop)} alt={`Best face for ${g.label}`} /> : <div className="noimg" />}
          <h3>{g.label}</h3>
          <p>{g.items.length} sightings</p>
          <p className="muted small">{fmtTime(g.first)} to {fmtTime(g.last)}{g.meanConf != null && ` · avg detection ${Math.round(g.meanConf * 100)}%`}</p>
          {g.conflicts > 0 && <p className="warnline">Same-frame conflict ({g.conflicts}): two faces from one frame share this identity, so it likely mixes different people. Review before relying on it.</p>}
          {g.minSim != null && <p className="muted small">Lowest similarity {g.minSim.toFixed(2)}</p>}
          {g.hint && <p className="muted small">{g.hint}</p>}
          <div className="row tight">
            <button onClick={() => seek(g.first)}>First seen</button>
            <button aria-pressed={focus === g.key} onClick={() => setFocus(focus === g.key ? null : g.key)}>{focus === g.key ? 'Show all' : 'Isolate'}</button>
          </div>
        </article>
      ))}
    </div>
  )
}

function Evidence({ id, obs, identities, keyOf, colorOf, seek, notes, toggleFlag, focus }) {
  const [who, setWho] = useState('all')
  const [min, setMin] = useState(0)
  const [flagOnly, setFlagOnly] = useState(false)
  const [n, setN] = useState(PAGE)
  const rows = obs.filter((o) => (who === 'all' || keyOf(o) === who) && (o.conf ?? 1) >= min && (!flagOnly || notes.flagged.includes(o.id)))
    .sort((a, b) => (a.ms ?? 0) - (b.ms ?? 0))
  useEffect(() => { if (focus) setWho(focus) }, [focus])

  return (
    <>
      <div className="filters">
        <label>Identity
          <select value={who} onChange={(e) => setWho(e.target.value)}>
            <option value="all">All</option>
            {identities.map((g) => <option key={g.key} value={g.key}>{g.label}</option>)}
          </select>
        </label>
        <label>Minimum detection confidence {Math.round(min * 100)}%
          <input type="range" min="0" max="1" step="0.05" value={min} onChange={(e) => setMin(+e.target.value)} />
        </label>
        <label className="check"><input type="checkbox" checked={flagOnly} onChange={(e) => setFlagOnly(e.target.checked)} />Flagged only</label>
        <a className="btn" href={`/api/runs/${id}/file/metadata/evidence_index.csv`}>Download CSV</a>
      </div>
      <p className="muted small">{rows.length} of {obs.length} observations</p>
      <table>
        <thead><tr><th>Time</th><th>Face</th><th>Identity</th><th>Face detection</th><th>Similarity</th><th>Source frame</th><th>Note</th><th>Flag</th></tr></thead>
        <tbody>
          {rows.slice(0, n).map((o) => (
            <tr key={o.id}>
              <td><button className="link" onClick={() => seek(o.ms)}>{fmtTime(o.ms)}</button></td>
              <td>{o.crop && <img className="thumb" src={fileUrl(id, o.crop)} alt="" loading="lazy" />}</td>
              <td style={{ color: colorOf[keyOf(o)] }}>{identities.find((g) => g.key === keyOf(o))?.label}</td>
              <td>{o.conf != null ? `${Math.round(o.conf * 100)}%` : '–'}</td>
              <td>{o.sim != null ? o.sim.toFixed(2) : '–'}</td>
              <td>{o.frame && <a href={fileUrl(id, o.frame)} target="_blank" rel="noreferrer">Open frame</a>}</td>
              <td className="muted small">{o.note}</td>
              <td><button aria-pressed={notes.flagged.includes(o.id)} className={`flag ${notes.flagged.includes(o.id) ? 'on' : ''}`} onClick={() => toggleFlag(o.id)}>{notes.flagged.includes(o.id) ? 'Flagged' : 'Flag'}</button></td>
            </tr>
          ))}
        </tbody>
      </table>
      {rows.length > n && <button onClick={() => setN(n + PAGE)}>Show {Math.min(PAGE, rows.length - n)} more</button>}
    </>
  )
}

function Graph({ id, run, events }) {
  const has = run.artifacts.some((a) => a.path.endsWith('.html'))
  const lists = events ? Object.entries(events).filter(([, v]) => Array.isArray(v)) : []
  return (
    <>
      {has
        ? <iframe title="Knowledge graph" className="graph" sandbox="allow-scripts" src={fileUrl(id, 'graph/knowledge_graph.html')} />
        : <p className="muted">The knowledge graph appears once the last step finishes.</p>}
      {lists.map(([k, v]) => (
        <details key={k} className="panel">
          <summary>{k.replace(/_/g, ' ')} ({v.length})</summary>
          <pre className="json">{JSON.stringify(v.slice(0, 50), null, 2)}</pre>
        </details>
      ))}
      {lists.some(([k]) => /candidate|match/i.test(k)) && <p className="note">Candidate matches are suggestions based on face similarity. Treat each one as unconfirmed until an analyst verifies it.</p>}
    </>
  )
}

function CaseFile({ run, job, notes, saveNotes, obs, identities }) {
  const [text, setText] = useState(notes.notes)
  useEffect(() => setText(notes.notes), [notes.notes])
  const o = job?.options
  return (
    <div className="grid2">
      <section className="panel">
        <h3>Source and handling</h3>
        {job ? (
          <dl className="facts stack">
            <div><dt>Case ID</dt><dd>{run.id}</dd></div>
            <div><dt>Video</dt><dd>{job.video_name}</dd></div>
            <div><dt>SHA-256</dt><dd className="hash">{job.sha256}</dd></div>
            <div><dt>Size</dt><dd>{fmtBytes(job.size)}</dd></div>
            <div><dt>Received</dt><dd>{new Date(job.created).toLocaleString()}</dd></div>
            <div><dt>Analysis started</dt><dd>{job.started && new Date(job.started).toLocaleString()}</dd></div>
            <div><dt>Analysis finished</dt><dd>{job.finished ? new Date(job.finished).toLocaleString() : '–'}</dd></div>
            <div><dt>Exit code</dt><dd>{job.returncode ?? '–'}</dd></div>
          </dl>
        ) : <p className="muted">This run was created outside the app, so no handling record exists.</p>}
        {o && (
          <>
            <h3>Settings used</h3>
            <dl className="facts stack">
              <div><dt>Frame interval</dt><dd>{o.interval} s</dd></div>
              <div><dt>Resolution</dt><dd>{o.full_res ? 'Full' : 'Resized'}</dd></div>
              <div><dt>Noise reduction</dt><dd>{o.denoise ? 'On' : 'Off'}</dd></div>
              <div><dt>Minimum face size</dt><dd>{o.min_face_size != null ? `${o.min_face_size} px` : 'Default'}</dd></div>
              <div><dt>Minimum crop size</dt><dd>{o.min_crop_size != null ? `${o.min_crop_size} px` : 'Default'}</dd></div>
              <div><dt>Event gap</dt><dd>{o.burst_gap_ms} ms</dd></div>
              <div><dt>Candidate matching</dt><dd>{o.candidate_matching ? `On (≥ ${o.candidate_min_similarity} similarity)` : 'Off'}</dd></div>
            </dl>
          </>
        )}
        <h3>Output files</h3>
        <ul className="files">
          {run.artifacts.map((a) => <li key={a.path}><a href={`/api/runs/${run.id}/file/${a.path}`} download>{a.label}</a><span className="muted small">{fmtBytes(a.size)}</span></li>)}
        </ul>
      </section>
      <section className="panel">
        <h3>Analyst notes</h3>
        <textarea rows="10" value={text} placeholder="Record what you observed, what needs verification, and who reviewed it." onChange={(e) => setText(e.target.value)} onBlur={() => saveNotes({ ...notes, notes: text })} />
        <p className="muted small">Saved when you leave the box. {notes.flagged.length} observations flagged · {identities.filter((g) => !g.noise).length} identities · {obs.length} observations.</p>
        <p className="note">Face clustering groups similar faces. It does not establish who someone is. Verify identities against other evidence before relying on them.</p>
      </section>
    </div>
  )
}
