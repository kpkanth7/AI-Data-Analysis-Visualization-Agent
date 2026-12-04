import { useEffect, useRef, useState, useSyncExternalStore, type FormEvent } from 'react'
import { Countdown } from './Countdown'
import { CsvDownload } from './CsvDownload'
import { getGuestDeadline, number, subscribeGuestDeadline, type AnswerReference, type ChatSection, type Dataset, type Turn, type WorkspaceState } from './client'

const fraction = new Intl.NumberFormat('en-US', { style: 'percent', maximumFractionDigits: 1 })

function ResultChart({ result }: { result: ChatSection }) {
  const chart = result.chart!
  const palette = ['#247456', '#356d9c', '#a66436', '#775b8d', '#967735', '#a65366', '#3a817e', '#64717d']
  if (chart.kind === 'pie') {
    const values = result.rows.map(row => Number(row[chart.value]))
    const total = values.reduce((sum, value) => sum + value, 0)
    let offset = 0
    const stops = values.map((value, index) => {
      const start = offset
      offset += value / total * 100
      return `${palette[index]} ${start}% ${offset}%`
    })
    return <figure className="plot chat-plot">
      <figcaption>{chart.label}</figcaption>
      <div className="chat-pie">
        <div className="pie-disc" aria-hidden="true" style={{ background: `conic-gradient(${stops.join(', ')})` }} />
        <ul>{result.rows.map((row, index) => <li key={index}>
          <i aria-hidden="true" style={{ background: palette[index] }} />
          <span>{String(row[chart.group])}</span>
          <strong>{fraction.format(values[index] / total)} · {number(values[index])}</strong>
        </li>)}</ul>
      </div>
    </figure>
  }
  if (chart.kind === 'line') {
    const values = result.rows.map(row => Number(row[chart.value]))
    const low = Math.min(...values), high = Math.max(...values)
    const dates = result.rows.map(row => Date.parse(String(row[chart.group])))
    const range = dates.at(-1)! - dates[0]
    const points = values.map((value, index) => ({
      x: 2 + (range > 0 ? (dates[index] - dates[0]) / range : index / (values.length - 1)) * 96,
      y: high === low ? 50 : 8 + (high - value) / (high - low) * 84,
    }))
    return <figure className="plot chat-plot">
      <figcaption>{chart.label}</figcaption>
      <div className="chat-line-wrap">
        <div className="chat-line" aria-hidden="true">
          {points.slice(1).map((point, index) => {
            const last = points[index]
            return <i key={index} style={{ left: last.x + '%', width: (point.x - last.x) + '%',
              top: Math.min(last.y, point.y) + '%', height: Math.max(1, Math.abs(point.y - last.y)) + '%',
              transform: point.y < last.y ? 'scaleY(-1)' : undefined }} />
          })}
          {points.map((point, index) => <b key={index} style={{ left: point.x + '%', top: point.y + '%' }} />)}
        </div>
        <p className="axis-caption"><span>Min {number(low)}</span><span>Max {number(high)}</span></p>
        <p className="axis-caption"><span>{String(result.rows[0][chart.group])}</span>
          <span>{String(result.rows.at(-1)?.[chart.group])}</span></p>
      </div>
    </figure>
  }
  const rows = result.rows
  const signed = rows.some(row => Number(row[chart.value]) < 0)
  const domain = Math.max(0.000001, ...rows.map(row => Math.abs(Number(row[chart.value]))))
  return <figure className="plot chat-plot">
    <figcaption>{chart.label}</figcaption>
    <div className="chat-bars">
    {rows.map((row, index) => {
      const value = row[chart.value]
      const numeric = Number(value)
      const width = Math.abs(numeric) / domain * (signed ? 50 : 100)
      return <div className="chart-row" key={index}>
        <span className="group-label">{String(row[chart.group] ?? '(empty)')}</span>
        <span className={signed ? 'track' : 'track unsigned'} aria-hidden="true">
          {value !== null && Number.isFinite(numeric) && <i className={numeric < 0 ? 'below' : 'above'}
            style={{ width: width + '%', left: (signed ? 50 - (numeric < 0 ? width : 0) : 0) + '%' }} />}
        </span>
        <strong>{value === null ? '—' : number(numeric)}</strong>
      </div>
    })}
    </div>
  </figure>
}

function EvidenceTable({ result }: { result: ChatSection }) {
  const columns = result.columns ?? Object.keys(result.rows[0] ?? {})
  const plan = result.plan
  const measureLabel = plan?.operation === 'count' ? 'Row count' :
    plan?.operation === 'count_distinct' ? `Distinct count of ${plan.measure}` :
    plan?.measure && `${plan.operation[0].toUpperCase()}${plan.operation.slice(1)} of ${plan.measure}`
  const heading = (column: string) => {
    if (column === 'group' && plan?.group) return plan.group
    if (column === 'value' && measureLabel) return measureLabel
    return column
  }
  return columns.length > 0 && <div className="table-scroll"><table>
      <thead><tr>{columns.map(column => <th key={column} scope="col">{heading(column)}</th>)}</tr></thead>
      <tbody>{result.rows.map((row, index) => <tr key={index}>
        {columns.map(column => <td key={column}>{String(row[column] ?? '—')}</td>)}
      </tr>)}</tbody>
  </table></div>
}

function MessageEvidence({ result, turn, index }: { result: ChatSection; turn: string; index: number }) {
  const definition = result.definition_used
  return <details className="chat-evidence">
    <summary>Sources and SQL</summary>
    {result.source && <p>{result.source.name} · Catalog version {result.source.version}</p>}
    {result.linked_source && <p>{result.linked_source.name} · Catalog version {result.linked_source.version}</p>}
    {result.lookup && <p>Lookup keys · {result.lookup.left_key} → {result.lookup.right_key}</p>}
    {definition?.row_grain && <p>One row · {definition.row_grain}</p>}
    {definition?.entity_id && <p>Distinct {definition.entity} · {definition.entity_id}</p>}
    {definition?.date_column && <p>Trend date · {definition.date_column}{definition.date_meaning && ' · ' + definition.date_meaning}</p>}
    {definition?.metric && <p>{definition.metric.name} · {definition.metric.operation} of {definition.metric.column}
      {definition.metric.unit && ' · ' + definition.metric.unit}</p>}
    <pre><code>{result.sql}</code></pre>
    <CsvDownload path={`/chat/${turn}/evidence.csv?section=${index}`} filename="chat-evidence.csv" label="Download evidence CSV" />
    {!result.show_table && <EvidenceTable result={result} />}
  </details>
}

function starterQuestions(dataset: Dataset) {
  const prompts = [
    { title: 'Summarize the dataset', question: 'Summarize this dataset', icon: 'summary' },
    { title: 'Check the row count', question: 'How many rows are there?', icon: 'count' },
  ]
  const numeric = (dtype: string) => /^(u?int|float|double|decimal|numeric)/i.test(dtype)
  const named = dataset.columns.filter(column => /^[\w -]+$/.test(column.name) && !/(^|[ _-])id$/i.test(column.name))
  const measure = named.find(column => numeric(column.dtype))
  const group = named.find(column => /^(object|string|category|bool)/i.test(column.dtype))
  if (measure && group) prompts.unshift({
    title: 'Make a comparison chart', question: `Total ${measure.name} by ${group.name} as a bar chart`, icon: 'chart',
  })
  return prompts
}

function SessionGuide({ quota, refresh, openHistory }: {
  quota: WorkspaceState['quota']; refresh: () => Promise<void>; openHistory: () => void
}) {
  const deadline = useSyncExternalStore(subscribeGuestDeadline, getGuestDeadline)
  if (!quota) return <div className="chat-session chat-owner-session">
    <p>Your completed chats are saved in History and available after refresh.</p>
    <button type="button" className="chat-text-action" onClick={openHistory}>Open History</button>
  </div>
  return <div className="chat-session">
    <dl className="chat-meters" aria-label="Guest session">
      <div><dt>Prompts left</dt><dd><b>{quota.queries_remaining}</b><span> / {quota.query_limit}</span></dd></div>
      <div><dt>Daily reset</dt><dd><Countdown deadline={Date.parse(quota.reset_at)} label="Time until daily reset" onElapsed={refresh} /></dd></div>
      <div><dt>Workspace expires</dt><dd>{deadline === null ? '—' : <Countdown key={deadline}
        deadline={deadline} label="Time until workspace expiry" compact />}</dd></div>
    </dl>
    <p>After {number(quota.idle_minutes)} minutes idle, this workspace expires. Clear Chat starts fresh. Your remaining prompts carry over until midnight UTC.</p>
  </div>
}

export function Chat({
  workspace, selected, choose, turns, send, stop, reset, pending, restoredPending, stopping, notice, error,
  refresh, navigate, explore, loadEarlier, loadingEarlier,
}: {
  workspace: WorkspaceState; selected: number | null; choose: (id: number | null) => void
  turns: Turn[]; send: (question: string, replyTo: AnswerReference | null) => Promise<boolean>; reset: () => void
  stop: () => void; pending: boolean; restoredPending: boolean; stopping: boolean
  notice: string; error: string; refresh: () => Promise<void>; navigate: (tab: 'Data' | 'History') => void
  explore: (id: number) => void
  loadEarlier?: () => Promise<void>; loadingEarlier: boolean
}) {
  const { datasets, owner, model_enabled: model, quota } = workspace
  const [question, setQuestion] = useState('')
  const [replyTo, setReplyTo] = useState<AnswerReference | null>(null)
  const composer = useRef<HTMLTextAreaElement>(null)
  const transcript = useRef<HTMLDivElement>(null)
  const latestTurn = useRef<HTMLDivElement>(null)
  const awaiting = useRef<string | null>(null)
  const source = datasets.find(dataset => dataset.id === selected)
  const uploads = datasets.filter(dataset => !dataset.demo)
  const demos = datasets.filter(dataset => dataset.demo)
  const starter = source ?? uploads.at(-1) ?? demos[0]
  const working = pending || restoredPending || stopping
  const empty = !turns.length && !pending && !restoredPending
  const lastTurnId = turns.at(-1)?.id

  useEffect(() => {
    const pane = transcript.current
    const last = latestTurn.current
    if (!pane) return
    if (pending || restoredPending) pane.scrollTop = pane.scrollHeight
    else if (last) pane.scrollTop += last.getBoundingClientRect().top - pane.getBoundingClientRect().top - 12
  }, [lastTurnId, pending, restoredPending])

  function useStarter(dataset: Dataset, prompt: string) {
    choose(dataset.id)
    setQuestion(prompt)
    composer.current?.focus()
  }

  async function submit(event: FormEvent) {
    event.preventDefault()
    const text = question.trim()
    if (!text || working || awaiting.current || !datasets.length) return
    awaiting.current = text
    setQuestion('')
    if (await send(text, replyTo)) setReplyTo(null)
    else setQuestion(current => current || text)
    awaiting.current = null
  }

  return <section className="chat-layout" aria-labelledby="chat-title">
    <aside className="chat-sidebar" aria-label="Dataset context">
      <div className="chat-source-picker">
        <label htmlFor="chat-dataset">Dataset</label>
        <select id="chat-dataset" value={selected ?? ''} disabled={working || !datasets.length}
          onChange={event => choose(event.target.value ? Number(event.target.value) : null)}>
          <option value="">{datasets.length ? 'Auto-select dataset' : 'No datasets yet'}</option>
          {uploads.length > 0 && <optgroup label="Your uploads">
            {uploads.map(dataset => <option key={dataset.id} value={dataset.id}>{dataset.name}</option>)}
          </optgroup>}
          {demos.length > 0 && <optgroup label="Demo datasets">
            {demos.map(dataset => <option key={dataset.id} value={dataset.id}>{dataset.name}</option>)}
          </optgroup>}
        </select>
      </div>
      {starter && (empty || source) && <div className="chat-source-profile">
        <p className="chat-source-type"><i aria-hidden="true" />{source ? (source.demo ? 'Selected demo' : 'Selected upload') : 'Starter dataset'}</p>
        <p className="chat-source-name" title={starter.name}>{starter.name}</p>
        <dl>
          <div><dt>Rows</dt><dd>{number(starter.rows)}</dd></div>
          <div><dt>Columns</dt><dd>{number(starter.columns.length)}</dd></div>
        </dl>
        <button type="button" className="chat-text-action" onClick={() => explore(starter.id)}>Open in Explorer</button>
      </div>}
    </aside>
    <div className="chat-workspace">
      <header className="chat-heading">
        <h1 id="chat-title">Chat with your data</h1>
        <button className="secondary chat-reset" type="button" disabled={owner && working}
          onClick={reset}>{owner ? 'New chat' : 'Clear Chat'}</button>
      </header>
      <div className="transcript" ref={transcript}>
        {loadEarlier && <button type="button" className="secondary" disabled={working || loadingEarlier}
          onClick={() => void loadEarlier()}>
          {loadingEarlier ? 'Loading earlier answers…' : 'Load earlier answers'}
        </button>}
        {empty && <div className="empty-chat">
          <div className="chat-welcome-mark" aria-hidden="true"><i /><i /><i /></div>
          <h2>Hi, I’m your data assistant.</h2>
          <p>Ask about a dataset you uploaded or try a demo. Use charts and source rows to check the results.</p>
          {starter ? <div className="chat-starters" aria-label="Starter questions">
            {starterQuestions(starter).map(prompt => <button className="chat-starter" type="button" key={prompt.title}
              disabled={working} onClick={() => useStarter(starter, prompt.question)}>
              <i className={`starter-icon starter-${prompt.icon}`} aria-hidden="true" />
              <span><strong>{prompt.title}</strong><small>{prompt.question}</small></span>
            </button>)}
          </div> : <button className="secondary chat-upload-action" type="button" onClick={() => navigate('Data')}>Upload a dataset</button>}
        </div>}
        <div role="log" aria-label="Conversation">
        {turns.map((turn, turnIndex) => <div className="chat-turn" key={turn.id} ref={turnIndex === turns.length - 1 ? latestTurn : null}>
          <div className="bubble user"><span>You</span><p>{turn.question}</p></div>
          <div className="bubble assistant"><div className="chat-answer-label"><i aria-hidden="true" />Answer {turn.answer_number}</div>
            {(turn.result.sections ?? [turn.result]).map((section, index) => <div className="chat-section" key={index}>
              {turn.result.sections && <h3>Part {index + 1} · {section.question}</h3>}
              {section.follow_up && <span className="chart-note">From answer {section.follow_up.turn}, part {section.follow_up.part}</span>}
              <p className="chat-answer-text">{section.answer}</p>
              {section.chart_note && <p className="chart-note">{section.chart_note}</p>}
              {section.chart && <ResultChart result={section} />}
              {section.show_table && <EvidenceTable result={section} />}
              {section.sql && <MessageEvidence result={section} turn={turn.id} index={index} />}
              {section.sql && <button className="follow-up" type="button"
                aria-label={`Follow up on answer ${turn.answer_number}, part ${index + 1}`} disabled={working}
                onClick={() => { setReplyTo({ turn: turn.answer_number, part: index + 1 }); composer.current?.focus() }}>
                Follow up
              </button>}
            </div>)}
          </div>
        </div>)}
        {pending && <div className="chat-turn">
          <div className="bubble user"><span>You</span><p>{awaiting.current}</p></div>
          <p className="chat-pending" role="status">Checking the data…</p>
        </div>}
        {restoredPending && <p className="chat-pending" role="status">Finishing your saved question…</p>}
        </div>
      </div>
      <form className="composer" onSubmit={submit}>
        {error && <div className="error" role="alert">{error}</div>}
        {notice && <p className="status" role="status">{notice}</p>}
        {replyTo && <div className="reply-context">
          <span>Following up on answer {replyTo.turn}, part {replyTo.part}</span>
          <button type="button" className="follow-up" disabled={working} onClick={() => setReplyTo(null)}>Clear</button>
        </div>}
        <div className="composer-label"><label htmlFor="prompt">Ask a question</label>
          <span>Enter to send</span></div>
        <div className="composer-input">
          <textarea id="prompt" ref={composer} rows={2} maxLength={1200} value={question}
            placeholder={datasets.length ? 'Ask about your data…' : 'Upload a dataset to start'} disabled={!datasets.length}
            aria-describedby={model ? 'chat-model-disclosure' : undefined}
            onChange={event => setQuestion(event.target.value)}
            onKeyDown={event => {
              if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault()
                event.currentTarget.form?.requestSubmit()
              }
            }} />
          {working
            ? <button className="secondary" type="button" disabled={stopping} onClick={stop}>
              {stopping ? 'Stopping…' : 'Stop'}
            </button>
            : <button className="primary" disabled={!datasets.length || !question.trim()}>Send</button>}
        </div>
        {model && <p className="chat-model-disclosure" id="chat-model-disclosure">Model-assisted questions may send your prompt, dataset metadata, and relevant chat context to the configured model.</p>}
        <SessionGuide quota={quota} refresh={refresh} openHistory={() => navigate('History')} />
      </form>
    </div>
  </section>
}
