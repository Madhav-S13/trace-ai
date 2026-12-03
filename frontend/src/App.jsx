import { useCallback, useEffect, useState } from 'react'
import { api } from './api'
import NewRun from './NewRun'
import RunView from './RunView'

const STATUS = { running: 'In progress', completed: 'Complete', failed: 'Failed', stopped: 'Stopped', partial: 'Incomplete' }

export default function App() {
  const [runs, setRuns] = useState([])
  const [sel, setSel] = useState('new')

  const load = useCallback(() => api.runs().then(setRuns).catch(() => {}), [])
  useEffect(() => {
    load()
    const t = setInterval(load, 4000)
    return () => clearInterval(t)
  }, [load])

  return (
    <div className="shell">
      <aside className="side">
        <h1>TRACE-AI</h1>
        <button className="primary wide" onClick={() => setSel('new')}>New investigation</button>
        <h2>Cases</h2>
        {runs.length === 0 && <p className="muted small">No cases yet. Upload a video to start one.</p>}
        <ul>
          {runs.map((r) => (
            <li key={r.id}>
              <button className={`case ${sel === r.id ? 'on' : ''}`} onClick={() => setSel(r.id)}>
                <span className="case-name">{r.case_name}</span>
                <span className={`pill ${r.status}`}>{STATUS[r.status] ?? r.status}</span>
              </button>
            </li>
          ))}
        </ul>
      </aside>
      <main className="main">
        {sel === 'new'
          ? <NewRun onStarted={(id) => { load(); setSel(id) }} />
          : <RunView key={sel} id={sel} onChange={load} onDeleted={() => { setSel('new'); load() }} />}
      </main>
    </div>
  )
}
