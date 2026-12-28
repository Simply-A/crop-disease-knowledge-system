export function imageUrl(path) {
  const parts = path?.replaceAll('\\', '/').split('/')
  if (!parts || parts.some(p => !p || p === '.' || p === '..')) return null
  return '/kb/images/' + parts.map(encodeURIComponent).join('/')
}

export function boxStyle([x1, y1, x2, y2], width, height) {
  return { left: `${100*x1/width}%`, top: `${100*y1/height}%`,
    width: `${100*(x2-x1)/width}%`, height: `${100*(y2-y1)/height}%` }
}

export function question(query, detection) {
  if (!detection) return { query }
  const { disease_name, confidence } = detection
  return { disease_name, confidence, query }
}

export async function post(url, input, signal) {
  const options = { method: 'POST', signal }
  if (input instanceof File) {
    options.body = new FormData()
    options.body.append('file', input)
  } else {
    options.headers = { 'Content-Type': 'application/json' }
    options.body = JSON.stringify(input)
  }
  const res = await fetch(url, options)
  const data = await res.json().catch(() => null)
  if (!res.ok) throw new Error(typeof data?.detail === 'string' ? data.detail : `请求失败（${res.status}），请检查本地服务`)
  if (!data || (url === '/api/detect' && !(data.width > 0 && data.height > 0 && Array.isArray(data.detections))) ||
    (url === '/kb/advice' && typeof data.advice !== 'string') ||
    (url === '/kb/search/image' && !Array.isArray(data.image_hits))) throw new Error('服务返回格式异常')
  return data
}
