// The ONLY place that knows the shape of your module outputs.
// If a field name differs in your evidence_index.json, change it here.

export const fmtTime = (ms) => {
  if (ms == null || Number.isNaN(ms)) return '–'
  const s = ms / 1000
  return `${String(Math.floor(s / 60)).padStart(2, '0')}:${(s % 60).toFixed(1).padStart(4, '0')}`
}

export const fmtBytes = (n) =>
  n > 1e9 ? `${(n / 1e9).toFixed(2)} GB` : n > 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1e3))} KB`

// Read a value from the first path that exists. Paths may be dotted, e.g. "detection.confidence".
const get = (o, paths) => {
  for (const p of paths) {
    const v = p.split('.').reduce((a, k) => (a == null ? undefined : a[k]), o)
    if (v !== undefined && v !== null) return v
  }
  return null
}

export function normalizeEvidence(raw) {
  // Module 5 layout: { frames: [...], clusters: [...], evidence_records: [...] }
  const list = Array.isArray(raw) ? raw : raw?.evidence_records ?? raw?.observations ?? []
  const frames = Object.fromEntries((raw?.frames ?? []).map((f) => [f.frame_id, f]))

  // fallback: if a record carries no cluster id, look it up from the cluster list
  const memberOf = {}
  const cl = raw?.clusters
  const clList = Array.isArray(cl) ? cl : cl ? Object.entries(cl).map(([k, v]) => ({ cluster_id: k, ...v })) : []
  for (const c of clList) {
    const cid = c.cluster_id ?? c.id
    for (const m of c.detection_ids ?? c.member_detection_ids ?? c.members ?? c.observation_ids ?? [])
      memberOf[typeof m === 'object' ? m.detection_id ?? m.id : m] = cid
  }

  const repIds = new Set(clList.map((c) => c.representative_detection_id).filter(Boolean))

  const out = list.map((o, i) => {
    const fr = frames[get(o, ['frame_id', 'frame.frame_id'])] ?? {}
    const id = String(get(o, ['detection_id', 'observation_id', 'evidence_id', 'id']) ?? `obs-${i}`)
    return {
      id,
      cluster: get(o, ['cluster_id', 'provisional_cluster_id', 'cluster.cluster_id', 'cluster']) ?? memberOf[id] ?? null,
      ms: get(o, ['timestamp_ms', 'frame.timestamp_ms']) ?? fr.timestamp_ms ?? null,
      frame: get(o, ['original_frame_path', 'frame_path', 'frame.original_frame_path']) ?? fr.original_frame_path ?? null,
      crop: get(o, ['crop_path', 'face_crop_path', 'crop.path', 'face_path', 'crop']),
      conf: get(o, ['confidence', 'detection_confidence', 'detection.confidence', 'score']),
      bbox: get(o, ['bbox', 'box', 'detection.bbox']),
      sim: o.cluster_similarity ?? null,
      status: o.cluster_membership_status ?? null,
      note: o.error ?? o.noise_reason ?? null,
      isRep: repIds.has(id),
      raw: o,
    }
  })
  out.clusterMeta = Object.fromEntries(clList.map((c) => [String(c.cluster_id ?? c.id), c]))
  return out
}

const isNoise = (c) => c == null || c === -1 || c === '-1' || /^(noise|unassigned|none|null)$/i.test(String(c))

export function groupIdentities(obs) {
  const map = new Map()
  for (const o of obs) {
    const key = isNoise(o.cluster) ? (o.status === 'not_embedded' ? 'not_embedded' : 'unassigned') : String(o.cluster)
    if (!map.has(key)) map.set(key, { key, noise: key === 'unassigned' || key === 'not_embedded', items: [] })
    map.get(key).items.push(o)
  }
  const groups = [...map.values()].sort((a, b) => a.noise - b.noise || b.items.length - a.items.length)
  groups.forEach((g, i) => {
    g.items.forEach((x) => { x.key = g.key })
    const meta = obs.clusterMeta?.[g.key] ?? {}
    g.conflicts = meta.same_frame_conflict_count ?? 0
    const sims = g.items.map((x) => x.sim).filter((x) => x != null)
    g.minSim = sims.length ? Math.min(...sims) : null
    const times = g.items.map((x) => x.ms).filter((x) => x != null)
    const confs = g.items.map((x) => x.conf).filter((x) => x != null)
    g.label = g.key === 'not_embedded' ? 'Too small to compare' : g.noise ? 'Unmatched faces' : `Identity ${g.key}`
    g.hint = g.key === 'not_embedded' ? 'These crops fell below the minimum crop size, so they were never compared with other faces.' : g.noise ? 'These faces were compared but did not fit any identity.' : null
    g.color = g.noise ? '#7A8591' : `hsl(${(i * 67 + 200) % 360} 55% 38%)`
    g.first = times.length ? Math.min(...times) : null
    g.last = times.length ? Math.max(...times) : null
    g.meanConf = confs.length ? confs.reduce((a, b) => a + b, 0) / confs.length : null
    g.best = g.items.find((x) => x.isRep && x.crop) ?? [...g.items].sort((a, b) => (b.conf ?? 0) - (a.conf ?? 0)).find((x) => x.crop) ?? g.items[0]
  })
  return groups
}
