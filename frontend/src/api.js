async function j(res) {
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText)
  return res.json()
}

export const api = {
  runs: () => fetch('/api/runs').then(j),
  run: (id) => fetch(`/api/runs/${id}`).then(j),
  create: (form) => fetch('/api/runs', { method: 'POST', body: form }).then(j),
  resume: (id, m) => fetch(`/api/runs/${id}/resume?from_module=${m}`, { method: 'POST' }).then(j),
  remove: (id) => fetch(`/api/runs/${id}`, { method: 'DELETE' }).then(j),
  cancel: (id) => fetch(`/api/runs/${id}/cancel`, { method: 'POST' }).then(j),
  log: (id, offset) => fetch(`/api/runs/${id}/log?offset=${offset}`).then(j),
  data: (id, name) => fetch(`/api/runs/${id}/data/${name}`).then(j),
  notes: (id) => fetch(`/api/runs/${id}/notes`).then(j),
  saveNotes: (id, body) =>
    fetch(`/api/runs/${id}/notes`, {
      method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    }).then(j),
}

export const videoUrl = (id) => `/api/runs/${id}/video`

// Manifests may store absolute or run-relative paths; normalise both.
export function fileUrl(runId, p) {
  if (!p) return null
  let s = String(p).replace(/\\/g, '/')
  const k = s.indexOf(`/${runId}/`)
  if (k >= 0) s = s.slice(k + runId.length + 2)
  return `/api/runs/${runId}/file/${s.split('/').map(encodeURIComponent).join('/')}`
}
