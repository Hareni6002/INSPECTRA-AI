// In Vite development, use the same-origin proxy to avoid localhost/127.0.0.1 CORS differences.
// Set VITE_API_BASE_URL for a separately hosted production frontend.
// The local backend can be run on a separate port while an older Flask process
// remains bound to 5000. Production deployments can still provide the normal
// same-origin/API override through VITE_API_BASE_URL.
// In development keep API and uploaded images on the Vite same-origin proxy.
// This avoids the old 5004/5000 mismatch and also keeps image URLs working
// when the browser blocks a direct cross-origin asset request.
const API_BASE = import.meta.env.VITE_API_BASE_URL || '/api'

export function assetUrl(path) {
  if (!path) return ''
  if (/^https?:\/\//i.test(path)) return path
  const normalized = path.startsWith('/') ? path : `/${path}`
  if (normalized.startsWith('/api')) return `${API_BASE}${normalized.slice(4)}`
  return `${API_BASE}${normalized}`
}

async function request(path, options = {}) {
  let response
  try {
    response = await fetch(`${API_BASE}${path}`, options)
  } catch {
    // Keep read-only workspace loading resilient when a browser blocks the
    // cross-origin development port; Vite's same-origin proxy is the safe
    // fallback for health, building, and history reads.
    if (!options.method || options.method === 'GET') {
      try { response = await fetch(`/api${path}`, options) } catch { /* report below */ }
    }
    if (!response) throw new Error('Unable to reach the INSPECTRA AI backend. Confirm that the local Flask service is running and try again.')
  }
  const payload = await response.json().catch(() => null)
  if (!response.ok) {
    throw new Error(payload?.error?.message || `Request failed with status ${response.status}.`)
  }
  return payload
}

export const api = {
  baseUrl: API_BASE,
  health: () => request('/health'),
  modelInfo: () => request('/model-info'),
  history: () => request('/history'),
  buildings: () => request('/buildings'),
  createBuilding: (name) => request('/buildings', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name }) }),
  deleteBuilding: (id) => request(`/buildings/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  defects: () => request('/defects'),
  updateDefect: (id, payload) => request(`/defects/${encodeURIComponent(id)}`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }),
  inspection: (id) => request(`/history/${encodeURIComponent(id)}`),
  deleteInspection: (id) => request(`/history/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  predict: (file, segmentation = true, context = {}) => {
    const form = new FormData()
    form.append('image', file)
    form.append('segmentation', String(segmentation))
    if (context.buildingId) form.append('building_id', String(context.buildingId))
    if (context.floorIdentifier) form.append('floor_identifier', context.floorIdentifier)
    return request('/predict', { method: 'POST', body: form })
  },
  generateReport: (id) => request(`/report/${encodeURIComponent(id)}`, { method: 'POST' }),
}
