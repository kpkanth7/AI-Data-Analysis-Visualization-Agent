export type Column = { name: string; dtype: string }
export type MetricDefinition = {
  name: string; column: string; operation: 'sum' | 'average' | 'minimum' | 'maximum'; aliases: string[]; unit: string | null
}
export type DatasetDefinition = {
  row_grain: string | null; entity: string | null; entity_id: string | null
  date_column: string | null; date_meaning: string | null; metrics: MetricDefinition[]
}
export type ReviewedDefinition = DatasetDefinition & { revision: string }
export type Dataset = {
  id: number; name: string; rows: number; columns: Column[]; demo: boolean; definition?: ReviewedDefinition | null
}
export type DataRow = Record<string, string | number | boolean | null>
export type Preview = Dataset & { preview: DataRow[] }

export type WorkspaceState = {
  owner: boolean
  owner_login: boolean
  model_enabled: boolean
  guest_workspace?: string
  datasets: Dataset[]
  upload: { formats: string[]; max_file_bytes: number }
  quota: {
    query_limit: number; queries_remaining: number; idle_minutes: number; reset_at: string
    uploads_remaining: number; bytes_remaining: number; active_limit: number
  } | null
}
export type UploadReview = {
  id: string; filename: string; columns: string[]; original_rows: number; cleaned_rows: number
  blank_rows: number; duplicates: number; missing_before: number; missing_after: number
  preview: DataRow[string][][]; clean_preview: DataRow[string][][]
}
export type Lookup = { version: number; left_key: string; right_key: string }
export type AnswerReference = { turn: number; part: number }
export type QueryPlan = {
  operation: string; measure?: string | null; group?: string | null
  filter_column?: string | null; filter_value?: string | null; columns?: string[] | null; limit?: number | null
  order_by?: string | null; descending?: boolean
}
export type ChatSection = {
  question?: string
  answer: string
  source: { name: string; version: number } | null
  linked_source?: { name: string; version: number }
  lookup?: Lookup | null
  plan: QueryPlan | null
  columns?: string[]
  rows: DataRow[]
  sql: string | null
  chart: { label: string; group: string; value: string; kind?: 'bar' | 'line' | 'pie' } | null
  chart_note?: string
  show_table?: boolean
  display_intent?: 'trend' | 'comparison' | 'share_of_total' | 'exact_values'
  follow_up?: AnswerReference
  definition_used?: Partial<Omit<ReviewedDefinition, 'metrics'>> & { revision: string; metric?: MetricDefinition }
}
export type ChatReply = ChatSection & { answer_number: number; sections?: ChatSection[]; source_versions?: number[] }
export type Turn = { id: string; answer_number: number; dataset_id: number | null; question: string; result: ChatReply }
export type ConversationPage = { turns: Turn[]; pending: boolean; pending_turn_id?: string; next_before?: number }
export type Conversation = { id: string; title: string; updated_at: string; turns: number }

export function number(value: string | number) {
  return formatter.format(Number(value))
}

const formatter = new Intl.NumberFormat('en-US', { maximumFractionDigits: 10 })

export function message(error: unknown) {
  return error instanceof RequestError ? error.message : 'The workspace connection dropped. Please retry.'
}

export function json(body: unknown): RequestInit {
  return { method: 'POST', body: JSON.stringify(body), headers: { 'Content-Type': 'application/json' } }
}

export class RequestError extends Error {
  constructor(message: string, readonly status: number, readonly code?: string) { super(message) }
}

const workspaceKey = 'daa.guest-workspace'
const navigation = performance.getEntriesByType('navigation')[0] as PerformanceNavigationTiming | undefined
// Some browsers copy sessionStorage to a new tab. Only a reload retires the stored workspace.
let guestWorkspace = navigation?.type === 'reload' ? sessionStorage.getItem(workspaceKey) : null
let guestEnded = false
let expiryTimer: number | undefined
let guestDeadline: number | null = null
const guestExpiryChanged = 'daa:guest-expiry-changed'
export const guestWorkspaceEndedEvent = 'daa:guest-workspace-ended'

export function getGuestDeadline() { return guestDeadline }

export function subscribeGuestDeadline(listener: () => void) {
  window.addEventListener(guestExpiryChanged, listener)
  return () => window.removeEventListener(guestExpiryChanged, listener)
}

function setGuestDeadline(deadline: number | null) {
  if (guestDeadline === deadline) return
  guestDeadline = deadline
  window.dispatchEvent(new Event(guestExpiryChanged))
}

function endGuestWorkspace() {
  if (guestEnded) return
  guestEnded = true
  window.clearTimeout(expiryTimer)
  setGuestDeadline(null)
  window.dispatchEvent(new Event(guestWorkspaceEndedEvent))
}

function scheduleGuestExpiry(response: Response, handle: string) {
  const remaining = response.headers.get('X-Guest-Expires-In')
  if (remaining === null || guestEnded) return
  const delay = Number(remaining)
  if (!Number.isFinite(delay) || delay < 0) return
  window.clearTimeout(expiryTimer)
  setGuestDeadline(Date.now() + delay)
  const timer = window.setTimeout(() => {
    // Recheck without renewing. A request already in progress may have extended the deadline.
    void api('/workspace', { signal: AbortSignal.timeout(5000) }).catch(() => {
      if (guestWorkspace === handle && expiryTimer === timer) endGuestWorkspace()
    })
  }, delay + 100)
  expiryTimer = timer
}

async function request(path: string, options?: RequestInit) {
  const handle = guestWorkspace
  const headers = new Headers(options?.headers)
  if (handle) headers.set('X-Guest-Workspace', handle)
  const response = await fetch('/api' + path, { ...options, headers })
  if (!response.ok) {
    const payload = await response.json().catch(() => null)
    if (handle && handle === guestWorkspace && payload?.code === 'guest_workspace_ended') endGuestWorkspace()
    throw new RequestError(typeof payload?.detail === 'string' ? payload.detail : 'Check your selections and try again.',
      response.status, typeof payload?.code === 'string' ? payload.code : undefined)
  }
  if (handle && handle === guestWorkspace && path !== '/workspace/open') scheduleGuestExpiry(response, handle)
  return response
}

export async function api<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await request(path, options)
  return response.status === 204 ? undefined as T : response.json()
}

export async function openWorkspace() {
  const response = await request('/workspace/open', { method: 'POST' })
  const state: WorkspaceState = await response.json()
  window.clearTimeout(expiryTimer)
  setGuestDeadline(null)
  if (state.guest_workspace) {
    guestWorkspace = state.guest_workspace
    guestEnded = false
    sessionStorage.setItem(workspaceKey, guestWorkspace)
    scheduleGuestExpiry(response, guestWorkspace)
  }
  return state
}

export async function downloadCsv(path: string, filename: string) {
  const response = await request(path)
  const url = URL.createObjectURL(await response.blob())
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function publish(file: File) {
  return api<Dataset>('/datasets?filename=' + encodeURIComponent(file.name), {
    method: 'POST', body: file, headers: { 'Content-Type': 'application/octet-stream' },
  })
}

export function reviewUpload(file: File) {
  return api<UploadReview>('/uploads?filename=' + encodeURIComponent(file.name), {
    method: 'POST', body: file, headers: { 'Content-Type': 'application/octet-stream' },
  })
}
