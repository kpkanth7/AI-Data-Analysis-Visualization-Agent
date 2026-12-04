import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import { createRoot } from 'react-dom/client'
import { Chat } from './Chat'
import { Comparison } from './Comparison'
import { Countdown } from './Countdown'
import { DatasetDefinitionEditor } from './DatasetDefinition'
import { DatasetPreview } from './DatasetPreview'
import { api, guestWorkspaceEndedEvent, json, message, number, openWorkspace, reviewUpload, RequestError, type AnswerReference, type ChatReply, type Conversation, type ConversationPage, type Dataset, type Preview, type Turn, type UploadReview, type WorkspaceState } from './client'
import './workspace.css'

const tabs = ['Data', 'Explorer', 'Chat', 'History', 'Comparison'] as const
type Tab = typeof tabs[number]
const conversationKey = 'daa.active-owner-conversation'
const tabFromHash = () => tabs.find(tab => '#' + tab.toLowerCase() === location.hash) ?? 'Data'

function DataTab({ state, refresh, explore, onRemove }: {
  state: WorkspaceState; refresh: () => Promise<void>; explore: (dataset: Dataset) => void; onRemove: (id: number) => void
}) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [review, setReview] = useState<UploadReview | null>(null)
  const uploads = state.datasets.filter(dataset => !dataset.demo)
  const quota = state.quota
  const full = quota && (uploads.length >= quota.active_limit || quota.uploads_remaining < 1 || quota.bytes_remaining < 1)
  async function uploadFile(file: File) {
    setBusy(true)
    setError('')
    setNotice('')
    try {
      setReview(await reviewUpload(file))
    } catch (error) { setError(message(error)) }
    finally { setBusy(false) }
  }
  async function publishReview(clean: boolean) {
    if (!review) return
    setBusy(true)
    setError('')
    try {
      const dataset = await api<Dataset>('/uploads/' + review.id + '/publish', json({ clean }))
      setReview(null)
      setNotice(dataset.name + ' is ready in Explorer.')
      await refresh()
    } catch (error) { setError(message(error)) }
    finally { setBusy(false) }
  }
  async function cancelReview() {
    if (!review) return
    setBusy(true)
    try { await api('/uploads/' + review.id, { method: 'DELETE' }); setReview(null); setError('') }
    catch (error) { setError(message(error)) }
    finally { setBusy(false) }
  }
  async function removeDataset(dataset: Dataset) {
    if (!confirm('Remove ' + dataset.name + ' and results that use it?')) return
    setBusy(true)
    setError('')
    setNotice('')
    try {
      await api('/datasets/' + dataset.id, { method: 'DELETE' })
      onRemove(dataset.id)
      await refresh()
    } catch (error) { setError(message(error)) }
    finally { setBusy(false) }
  }
  return <section className="panel data-panel">
    <div className="intro"><h1>Bring your data</h1><p>Upload a synthetic CSV or XLSX to explore its rows and ask questions.</p></div>
    {quota && <div className="quota-card">
      <dl>
        <div><dt>Prompts left</dt><dd>{quota.queries_remaining}</dd></div>
        <div><dt>Uploads left</dt><dd>{quota.uploads_remaining}</dd></div>
        <div><dt>Active uploads</dt><dd>{uploads.length} / {quota.active_limit}</dd></div>
        <div><dt>Daily reset</dt><dd><Countdown deadline={Date.parse(quota.reset_at)} label="Time until daily reset" onElapsed={refresh} /></dd></div>
      </dl>
      <p>Resets at midnight UTC. {(quota.bytes_remaining / (1024 * 1024)).toFixed(1)} MiB of daily upload allowance remains.</p>
      <p>Guest uploads and chat expire after 30 minutes of inactivity.</p>
    </div>}
    <div className="data-grid">
      <section className="upload-card">
        <h2>Upload a dataset</h2><p>{state.upload.formats.map(format => format.slice(1).toUpperCase()).join(' or ')}, up to {number(state.upload.max_file_bytes / (1024 * 1024))} MiB per file.</p>
        <label className="upload">Choose a file
          <input type="file" accept={state.upload.formats.join(',')} disabled={busy || Boolean(full) || Boolean(review)} onChange={event => {
            const file = event.target.files?.[0]
            if (file) void uploadFile(file)
            event.target.value = ''
          }} />
        </label>
        {full && <p>Upload allowance reached. Check the countdown and active upload count above.</p>}
        {busy && <p role="status">Updating your datasets…</p>}
        {review && <section className="upload-review" aria-label="Review upload">
          <h3>Review {review.filename}</h3>
          <p>Clean and upload would remove {number(review.blank_rows)} entirely blank rows and {number(review.duplicates)} exact duplicate rows. Partially missing values stay as they are.</p>
          <dl className="review-counts">
            <div><dt>As-is</dt><dd>{number(review.original_rows)} rows · {number(review.missing_before)} missing cells</dd></div>
            <div><dt>Cleaned</dt><dd>{number(review.cleaned_rows)} rows · {number(review.missing_after)} missing cells</dd></div>
          </dl>
          {([['As-is preview', review.preview], ['Cleaned preview', review.clean_preview]] as const).map(([label, rows]) =>
            <details key={label}><summary>{label}</summary>
              {rows.length ? <div className="table-scroll"><table>
                <thead><tr>{review.columns.map(column => <th scope="col" key={column}>{column}</th>)}</tr></thead>
                <tbody>{rows.map((row, index) => <tr key={index}>
                  {row.map((value, column) => <td key={column}>{String(value ?? '—')}</td>)}
                </tr>)}</tbody>
              </table></div> : <p>No rows remain.</p>}
            </details>)}
          <div className="upload-actions">
            <button type="button" className="primary" disabled={busy || review.cleaned_rows === 0}
              onClick={() => void publishReview(true)}>Clean and upload</button>
            <button type="button" className="secondary" disabled={busy}
              onClick={() => void publishReview(false)}>Upload as-is</button>
            <button type="button" className="quiet" disabled={busy} onClick={() => void cancelReview()}>Cancel</button>
          </div>
        </section>}
        {notice && <p role="status">{notice}</p>}
        {error && <p className="error" role="alert">{error}</p>}
      </section>
      <section className="dataset-card">
        <h2>Your uploads</h2>
        {uploads.length === 0 && <p>Your uploaded datasets appear here.</p>}
        <ul className="dataset-list">{uploads.map(dataset => <li key={dataset.id}>
          <button className="dataset-link" type="button" onClick={() => explore(dataset)}>
            <span>{dataset.name}</span><small>{number(dataset.rows)} rows</small>
          </button>
          <button className="remove" type="button" disabled={busy}
            aria-label={'Remove ' + dataset.name} onClick={() => removeDataset(dataset)}>×</button>
        </li>)}</ul>
      </section>
    </div>
  </section>
}

function Explorer({ datasets, selected, choose, ask }: {
  datasets: Dataset[]; selected: number | null; choose: (id: number) => void; ask: (id: number) => void
}) {
  const [preview, setPreview] = useState<Preview | null>(null)
  const [page, setPage] = useState(1)
  const [error, setError] = useState('')
  useEffect(() => {
    setPreview(null)
    setError('')
    if (!selected) return
    const controller = new AbortController()
    api<Preview>('/datasets/' + selected + '/preview?page=' + page, { signal: controller.signal })
      .then(setPreview).catch(error => { if (!controller.signal.aborted) setError(message(error)) })
    return () => controller.abort()
  }, [selected, page])

  return <section className="panel">
    <div className="intro"><h1>Explore datasets</h1><p>Browse a demo or a dataset from your workspace.</p></div>
    <div className="explorer-layout">
      <aside className="workspace" aria-label="Datasets">
        {[true, false].map(demo => <section key={String(demo)}><h2>{demo ? 'Demo datasets' : 'Your uploads'}</h2>
          <ul className="dataset-list">{datasets.filter(dataset => dataset.demo === demo).map(dataset => <li key={dataset.id}>
            <button className="dataset-link" aria-pressed={selected === dataset.id} type="button"
              onClick={() => { setPage(1); choose(dataset.id) }}>
              <span>{dataset.name}</span><small>{number(dataset.rows)} rows · {dataset.columns.length} columns</small>
            </button>
          </li>)}</ul>
          {!datasets.some(dataset => dataset.demo === demo) && <p className="local-note">No datasets in this group.</p>}
        </section>)}
      </aside>
      <div>
        {error && <p className="error" role="alert">{error}</p>}
        {preview && <><DatasetPreview data={preview} page={page} />
          <div className="explorer-actions">
            <button className="secondary" disabled={page <= 1} onClick={() => setPage(page - 1)}>Previous</button>
            <button className="secondary" disabled={page * 12 >= preview.rows} onClick={() => setPage(page + 1)}>Next</button>
            <button className="primary" onClick={() => ask(preview.id)}>Ask about this dataset</button>
          </div>
          {!preview.demo && <DatasetDefinitionEditor key={preview.id} dataset={preview}
            onSave={definition => setPreview(current => current?.id === preview.id ? { ...current, definition } : current)} />}
        </>}
        {!preview && !error && <p className="empty-state">{selected ? 'Loading rows…' : 'Choose a dataset to see its rows and columns.'}</p>}
      </div>
    </div>
  </section>
}

function History({ state, items, open, login, pending }: {
  state: WorkspaceState; items: Conversation[]; open: (id: string) => Promise<void>
  login: (password: string) => Promise<void>; pending: boolean
}) {
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  async function signIn(event: FormEvent) {
    event.preventDefault()
    setBusy(true)
    setError('')
    try { await login(password); setPassword('') }
    catch (error) { setError(message(error)) }
    finally { setBusy(false) }
  }
  return <section className="panel history-panel">
    <div className="intro"><h1>History</h1>
      <p>{state.owner ? 'Open a saved conversation to continue it in Chat.' : 'Saved conversations are available to the signed-in owner.'}</p>
    </div>
    {state.owner ? <ul className="history-list">{items.length === 0
      ? <li>No saved conversations yet.</li>
      : items.map(item => <li key={item.id}><button type="button" disabled={pending}
          onClick={() => void open(item.id).catch(error => setError(message(error)))}>
        <strong>{item.title}</strong><span>{item.turns} {item.turns === 1 ? 'answer' : 'answers'} · {new Date(item.updated_at).toLocaleString()}</span>
      </button></li>)}</ul>
      : state.owner_login ? <form className="owner-form" onSubmit={signIn}>
        <label htmlFor="owner-password">Owner password</label>
        <input id="owner-password" type="password" autoComplete="current-password" required maxLength={256}
          value={password} onChange={event => setPassword(event.target.value)} />
        <button className="primary" disabled={busy}>Sign in</button>
      </form> : <p>Owner sign-in is disabled on this local server.</p>}
    {error && <p className="error" role="alert">{error}</p>}
  </section>
}

function Workspace() {
  const [tab, setTab] = useState(tabFromHash)
  const [state, setState] = useState<WorkspaceState | null>(null)
  const [error, setError] = useState('')
  const [guestExpired, setGuestExpired] = useState(false)
  const [history, setHistory] = useState<Conversation[]>([])
  const [selected, setSelected] = useState<number | null>(null)
  const [explorerId, setExplorerId] = useState<number | null>(null)
  const [current, setCurrent] = useState(() => crypto.randomUUID() as string)
  const [turns, setTurns] = useState<Turn[]>([])
  const [nextBefore, setNextBefore] = useState<number | null>(null)
  const [loadingEarlier, setLoadingEarlier] = useState(false)
  const [pending, setPending] = useState(false)
  const [restoredPending, setRestoredPending] = useState<string | null>(null)
  const [stopping, setStopping] = useState(false)
  const [chatNotice, setChatNotice] = useState('')
  const [chatError, setChatError] = useState('')
  const retry = useRef<{ id: string; question: string; selected: number | null; conversation: string; reference: string } | null>(null)
  const active = useRef<{ id: string; conversation: string | null; controller: AbortController } | null>(null)
  const [restoring, setRestoring] = useState(true)
  const authEpoch = useRef(0)
  const activeOwner = useRef<boolean | null>(null)
  const restoreSequence = useRef(0)

  function navigate(next: Tab) {
    setTab(next)
    window.history.replaceState(null, '', '#' + next.toLowerCase())
  }

  async function restore(id: string, open = false) {
    const epoch = authEpoch.current
    const sequence = ++restoreSequence.current
    const saved = await api<ConversationPage>('/history/' + id)
    if (epoch !== authEpoch.current || sequence !== restoreSequence.current) return
    setCurrent(id)
    setTurns(saved.turns)
    setNextBefore(saved.next_before ?? null)
    setRestoredPending(saved.pending_turn_id ?? null)
    if (saved.turns.length) setSelected(saved.turns[saved.turns.length - 1].dataset_id)
    sessionStorage.setItem(conversationKey, id)
    if (open) { setChatNotice(''); navigate('Chat') }
    if (saved.pending) window.setTimeout(() => {
      if (epoch === authEpoch.current && sequence === restoreSequence.current && sessionStorage.getItem(conversationKey) === id) {
        void restore(id).catch(error => { setRestoredPending(null); setChatError(message(error)) })
      }
    }, 1000)
  }

  async function loadEarlier() {
    if (nextBefore === null || loadingEarlier || !state?.owner) return
    const id = current
    const epoch = authEpoch.current
    const sequence = restoreSequence.current
    const isCurrent = () => epoch === authEpoch.current && sequence === restoreSequence.current
      && sessionStorage.getItem(conversationKey) === id
    setLoadingEarlier(true)
    setChatError('')
    try {
      const saved = await api<ConversationPage>('/history/' + id + '?before=' + nextBefore)
      if (!isCurrent()) return
      setTurns(existing => [...saved.turns, ...existing])
      setNextBefore(saved.next_before ?? null)
    } catch (error) {
      if (isCurrent()) setChatError(message(error))
    } finally {
      setLoadingEarlier(false)
    }
  }

  async function loadOwner() {
    const epoch = authEpoch.current
    const items = await api<Conversation[]>('/history')
    if (epoch !== authEpoch.current) return
    setHistory(items)
    const id = sessionStorage.getItem(conversationKey)
    if (id) await restore(id)
    else if (items.length) await restore(items[0].id)
  }

  function applyWorkspace(latest: WorkspaceState) {
    if (activeOwner.current !== null && activeOwner.current !== latest.owner) {
      authEpoch.current += 1
      active.current?.controller.abort()
      active.current = null
      setTurns([])
      setNextBefore(null)
      setHistory([])
      setExplorerId(null)
      setPending(false)
      setRestoredPending(null)
      setStopping(false)
      setChatNotice('')
      setChatError('')
      setCurrent(crypto.randomUUID())
    }
    activeOwner.current = latest.owner
    setState(latest)
    setSelected(id => latest.datasets.some(dataset => dataset.id === id) ? id : null)
  }

  async function refresh() {
    const epoch = authEpoch.current
    const latest = await api<WorkspaceState>('/workspace')
    if (epoch === authEpoch.current) applyWorkspace(latest)
  }

  async function start() {
    setRestoring(true)
    setError('')
    setGuestExpired(false)
    try {
      const latest = await openWorkspace()
      applyWorkspace(latest)
      setGuestExpired(false)
      if (latest.owner) await loadOwner()
    } catch (error) { setError(message(error)) }
    finally { setRestoring(false) }
  }
  useEffect(() => {
    function expired() {
      if (activeOwner.current) return
      clearGuestView()
      setGuestExpired(true)
    }
    window.addEventListener(guestWorkspaceEndedEvent, expired)
    void start()
    return () => window.removeEventListener(guestWorkspaceEndedEvent, expired)
  }, [])

  async function ownerLogin(password: string) {
    await api('/owner/login', json({ password }))
    authEpoch.current += 1
    setTurns([])
    setPending(false)
    setChatError('')
    await refresh()
    await loadOwner()
  }

  async function ownerLogout() {
    authEpoch.current += 1
    try {
      await api('/owner/logout', { method: 'POST' })
      active.current?.controller.abort()
      active.current = null
      setState(null)
      sessionStorage.removeItem(conversationKey)
      setTurns([])
      setNextBefore(null)
      setHistory([])
      setSelected(null)
      setExplorerId(null)
      setPending(false)
      setRestoredPending(null)
      setStopping(false)
      setChatNotice('')
      setChatError('')
      setCurrent(crypto.randomUUID())
      navigate('Data')
      applyWorkspace(await openWorkspace())
    } catch (error) { setError(message(error)) }
  }

  async function send(question: string, replyTo: AnswerReference | null) {
    if (!state?.datasets.length || active.current || restoredPending || stopping) return false
    const epoch = authEpoch.current
    const saved = retry.current
    const reference = replyTo ? `${replyTo.turn}:${replyTo.part}` : ''
    const id = saved && saved.question === question && saved.selected === selected && saved.conversation === current
      && saved.reference === reference
      ? saved.id : crypto.randomUUID()
    retry.current = { id, question, selected, conversation: current, reference }
    const request = { id, conversation: state.owner ? current : null, controller: new AbortController() }
    active.current = request
    setChatError('')
    setChatNotice('')
    setPending(true)
    if (state?.owner) sessionStorage.setItem(conversationKey, current)
    try {
      const result = await api<ChatReply>('/chat', { ...json({
        question, dataset_id: selected, turn_id: id, conversation_id: state?.owner ? current : null,
        reply_to: replyTo,
      }), signal: request.controller.signal })
      if (epoch !== authEpoch.current) return false
      retry.current = null
      setTurns(current => current.some(turn => turn.id === id) ? current :
        [...current, { id, dataset_id: selected, answer_number: result.answer_number, question, result }])
      if (state?.owner) {
        sessionStorage.setItem(conversationKey, current)
        void api<Conversation[]>('/history').then(items => { if (epoch === authEpoch.current) setHistory(items) }).catch(() => {})
      }
      return true
    } catch (error) {
      if (epoch === authEpoch.current) {
        if (request.controller.signal.aborted || error instanceof RequestError && error.code === 'chat_cancelled') {
          retry.current = null
          setChatNotice('Question stopped.')
        } else {
          setChatError(message(error))
          if (state.owner && error instanceof RequestError && error.status === 403) void refresh().catch(() => {})
        }
      }
      return false
    } finally {
      if (active.current === request) active.current = null
      if (epoch === authEpoch.current) {
        setPending(false)
        if (!state.owner) void refresh().catch(() => {})
      }
    }
  }

  async function stop() {
    const request = active.current
    const id = request?.id ?? restoredPending
    if (!id || stopping) return
    const epoch = authEpoch.current
    const conversation = request ? request.conversation : current
    const path = `/chat/${id}/cancel` + (conversation ? `?conversation_id=${conversation}` : '')
    const cancel = () => api(path, { method: 'POST' })
    setStopping(true)
    try {
      try { await cancel() }
      catch (error) {
        // A Stop click can reach the server just before the send has claimed its turn.
        if (!(error instanceof RequestError && error.status === 404 && request && active.current === request)) throw error
        await new Promise(resolve => window.setTimeout(resolve, 120))
        await cancel()
      }
      if (epoch !== authEpoch.current) return
      setChatError('')
      setChatNotice('Question stopped.')
      if (request) request.controller.abort()
      else if (conversation) await restore(conversation)
    } catch (error) {
      if (epoch === authEpoch.current && (restoredPending || active.current === request)) setChatError(message(error))
    } finally {
      if (epoch === authEpoch.current) setStopping(false)
    }
  }

  function clearConversation(next: string) {
    restoreSequence.current += 1
    setCurrent(next)
    setChatError('')
    setChatNotice('')
    setTurns([])
    setNextBefore(null)
    setSelected(null)
    retry.current = null
  }

  function clearGuestView() {
    authEpoch.current += 1
    active.current?.controller.abort()
    active.current = null
    setState(null)
    setPending(false)
    setStopping(false)
    setExplorerId(null)
    clearConversation(crypto.randomUUID())
  }

  function newChat() {
    if (state?.owner === false) {
      if (!window.confirm('Clear this guest workspace? Its uploads and answers will become unavailable. Your daily quota stays the same.')) return
      clearGuestView()
      void start()
      return
    }
    const next = crypto.randomUUID()
    clearConversation(next)
    if (state?.owner) sessionStorage.setItem(conversationKey, next)
  }

  function keyboard(event: KeyboardEvent) {
    const keys = ['ArrowLeft', 'ArrowRight', 'Home', 'End']
    if (!keys.includes(event.key)) return
    event.preventDefault()
    const index = tabs.indexOf(tab)
    const target = event.key === 'Home' ? 0 : event.key === 'End' ? tabs.length - 1
      : (index + (event.key === 'ArrowRight' ? 1 : -1) + tabs.length) % tabs.length
    navigate(tabs[target])
    document.getElementById('tab-' + tabs[target])?.focus()
  }

  return <>
    <header className="top"><div><span className="brand-mark" aria-hidden="true"><i /><i /><i /></span>Data Analysis Agent</div>
      {state?.owner ? <button type="button" className="top-action" onClick={() => void ownerLogout()}>Owner · Sign out</button>
        : state?.owner_login ? <button type="button" className="top-action" onClick={() => navigate('History')}>Owner sign in</button>
        : <span className="local">Local workspace</span>}
    </header>
    <nav className="tabs" aria-label="Workspace">
      <div role="tablist" onKeyDown={keyboard}>{tabs.map(item => <button type="button" key={item} role="tab"
        id={'tab-' + item} aria-selected={item === tab} aria-controls="view" tabIndex={item === tab ? 0 : -1}
        onClick={() => navigate(item)}>{item}{item === 'History' && !state?.owner && <span aria-hidden="true">⌑</span>}</button>)}</div>
    </nav>
    <main id="view" role="tabpanel" aria-labelledby={'tab-' + tab}>
      {error && <p className="error panel" role="alert">{error} <button type="button" onClick={() => void start()}>Retry</button></p>}
      {guestExpired && <section className="panel">
        <h1>Guest workspace ended</h1>
        <p role="status">Your uploads and chat are unavailable. Your daily quota is still in effect.</p>
        <button type="button" className="primary" onClick={() => { navigate('Data'); void start() }}>Open a fresh workspace</button>
      </section>}
      {restoring ? <p className="panel" role="status">Loading workspace…</p> : state && <>
        {tab === 'Data' && <DataTab state={state} refresh={refresh}
          explore={dataset => { setExplorerId(dataset.id); navigate('Explorer') }}
          onRemove={id => {
            setTurns(current => current.filter(turn => !turn.result.source_versions?.includes(id)))
            if (explorerId === id) setExplorerId(null)
          }} />}
        {tab === 'Explorer' && <Explorer datasets={state.datasets} selected={explorerId ?? state.datasets[0]?.id ?? null}
          choose={setExplorerId} ask={id => { setSelected(id); navigate('Chat') }} />}
        {tab === 'Chat' && <Chat key={current} workspace={state} selected={selected} choose={setSelected} turns={turns}
          send={send} stop={stop} reset={newChat} pending={pending} restoredPending={Boolean(restoredPending)}
          stopping={stopping} notice={chatNotice} error={chatError} refresh={refresh} navigate={navigate}
          loadEarlier={nextBefore === null ? undefined : loadEarlier} loadingEarlier={loadingEarlier}
          explore={id => { setExplorerId(id); navigate('Explorer') }} />}
        {tab === 'History' && <History state={state} items={history} open={id => restore(id, true)}
          login={ownerLogin} pending={pending || stopping || Boolean(restoredPending)} />}
        {tab === 'Comparison' && <Comparison datasets={state.datasets} refresh={refresh} />}
      </>}
    </main>
  </>
}

createRoot(document.getElementById('root')!).render(<Workspace />)
