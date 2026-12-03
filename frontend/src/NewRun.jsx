import { useEffect, useRef, useState } from 'react'
import { api } from './api'
import { fmtBytes } from './adapters'

const clean = (t) => t.replace(/[^A-Za-z0-9_-]+/g, '_').replace(/^[_-]+|[_-]+$/g, '').slice(0, 60)

export default function NewRun({ onStarted }) {
  const [file, setFile] = useState(null)
  const [url, setUrl] = useState(null)
  const [duration, setDuration] = useState(null)
  const [caseName, setCaseName] = useState('')
  const [o, setO] = useState({ interval: 1, denoise: false, full_res: false, min_face_size: 20, min_crop_size: 40, candidate_matching: false,
    candidate_min_similarity: 0.5, candidate_min_members: 2, burst_gap_ms: 3000 })
  const [cam, setCam] = useState(null)
  const [ev, setEv] = useState(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const drop = useRef()
  const set = (k, v) => setO((p) => ({ ...p, [k]: v }))

  useEffect(() => {
    if (!file) return
    const u = URL.createObjectURL(file)
    setUrl(u); setDuration(null)
    return () => URL.revokeObjectURL(u)
  }, [file])

  const pick = (f) => { if (f && f.type.startsWith('video/')) { setFile(f); setErr('') } else setErr('Choose a video file (mp4, mov, avi, mkv).') }
  const caseId = clean(caseName) || (file ? clean(file.name.replace(/\.[^.]+$/, '')) : '')
  const frames = duration && o.interval > 0 ? Math.ceil(duration / o.interval) : null

  async function start() {
    setBusy(true); setErr('')
    const f = new FormData()
    f.append('video', file)
    f.append('case_name', caseName)
    Object.entries(o).forEach(([k, v]) => f.append(k, v))
    if (cam) f.append('camera_metadata', cam)
    if (ev) f.append('events', ev)
    try { onStarted((await api.create(f)).id) } catch (e) { setErr(e.message); setBusy(false) }
  }

  return (
    <div className="page narrow">
      <h2 className="title">New investigation</h2>

      {!file ? (
        <div className="drop" ref={drop}
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => { e.preventDefault(); pick(e.dataTransfer.files[0]) }}>
          <p><strong>Drop a video here</strong></p>
          <p className="muted">or</p>
          <label className="btn">Browse files
            <input type="file" accept="video/*" hidden onChange={(e) => pick(e.target.files[0])} />
          </label>
        </div>
      ) : (
        <section className="panel">
          <video src={url} controls className="preview" onLoadedMetadata={(e) => setDuration(e.target.duration)} />
          <dl className="facts">
            <div><dt>File</dt><dd>{file.name}</dd></div>
            <div><dt>Size</dt><dd>{fmtBytes(file.size)}</dd></div>
            <div><dt>Length</dt><dd>{duration ? `${Math.floor(duration / 60)}m ${Math.round(duration % 60)}s` : '…'}</dd></div>
            <div><dt>Frames to analyse</dt><dd>{frames ? `about ${frames.toLocaleString()}` : '…'}</dd></div>
          </dl>
          <button className="link" onClick={() => setFile(null)}>Choose a different video</button>
        </section>
      )}

      <section className="panel form">
        <label>Case name
          <input value={caseName} onChange={(e) => setCaseName(e.target.value)} placeholder="e.g. Entrance camera, 14 March" />
        </label>

        {caseId && <p className="muted small">Case ID: <strong>{caseId}</strong>. This names the output folder. If it is taken, a number is added.</p>}

        <h3>Frame sampling</h3>
        <label>Extract one frame every (seconds)
          <input type="number" min="0.1" step="0.1" value={o.interval} onChange={(e) => set('interval', +e.target.value)} />
        </label>
        <label className="check"><input type="checkbox" checked={o.full_res} onChange={(e) => set('full_res', e.target.checked)} />
          Keep full resolution <span className="muted">(slower, finds smaller faces)</span></label>
        <label className="check"><input type="checkbox" checked={o.denoise} onChange={(e) => set('denoise', e.target.checked)} />
          Reduce noise <span className="muted">(for grainy or low-light footage)</span></label>

        <h3>Face detection</h3>
        <label>Ignore faces smaller than (pixels, shorter side of the box)
          <input type="number" min="0" step="5" value={o.min_face_size} onChange={(e) => set('min_face_size', +e.target.value)} />
        </label>
        <p className="muted small">Small faces are blurry and cluster poorly. Raise this for cleaner identities, lower it to catch distant people. 0 turns the filter off.</p>

        <h3>Face comparison</h3>
        <label>Only compare face crops at least this large (pixels, shorter side)
          <input type="number" min="0" step="5" value={o.min_crop_size} onChange={(e) => set('min_crop_size', +e.target.value)} />
        </label>
        <p className="muted small">Crops include a margin around the face, so a crop of 40 pixels is roughly a 31 pixel face. Smaller crops are saved as evidence but never grouped into identities. Lower this to group more faces; matches get less reliable as crops shrink.</p>

        <h3>Event grouping</h3>
        <label>Group sightings into one event when they are within (ms)
          <input type="number" min="0" step="500" value={o.burst_gap_ms} onChange={(e) => set('burst_gap_ms', +e.target.value)} />
        </label>
        <label className="check"><input type="checkbox" checked={o.candidate_matching} onChange={(e) => set('candidate_matching', e.target.checked)} />
          Suggest possible matches between identities <span className="muted">(marked as uncertain)</span></label>
        {o.candidate_matching && (
          <div className="row">
            <label>Minimum similarity (0–1)
              <input type="number" min="0" max="1" step="0.05" value={o.candidate_min_similarity} onChange={(e) => set('candidate_min_similarity', +e.target.value)} />
            </label>
            <label>Minimum faces per identity
              <input type="number" min="1" value={o.candidate_min_members} onChange={(e) => set('candidate_min_members', +e.target.value)} />
            </label>
          </div>
        )}

        <h3>Supporting files (optional)</h3>
        <div className="row">
          <label>Camera metadata (JSON)<input type="file" accept=".json" onChange={(e) => setCam(e.target.files[0])} /></label>
          <label>Event annotations (JSON)<input type="file" accept=".json" onChange={(e) => setEv(e.target.files[0])} /></label>
        </div>
      </section>

      {err && <p className="error">{err}</p>}
      <button className="primary" disabled={!file || busy || !(o.interval > 0) || !(o.min_face_size >= 0) || !(o.min_crop_size >= 0)} onClick={start}>
        {busy ? 'Uploading…' : 'Start analysis'}
      </button>
    </div>
  )
}
