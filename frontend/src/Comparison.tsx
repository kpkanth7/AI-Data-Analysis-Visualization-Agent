import { useId, useState, type FormEvent } from 'react'
import { CsvDownload } from './CsvDownload'
import { api, json, message, number, publish, RequestError, type Column, type Dataset } from './client'

type Selection = { version: number; group: string; measure: string }
type Evidence = Selection & { name: string; rows: number }
type Group = { group: string; actual: string; target: string; difference: string }
type Result = {
  run_id: string
  answer: string
  unit: string
  actual_source: Evidence
  target_source: Evidence
  groups: Group[]
  actual_total: string
  target_total: string
  difference_total: string
}
type Turn = Result & { question: string }
type Submission = { endpoint: string; body: object; question: string }

const COMPARE_QUESTION = 'How did actuals compare with targets?'
const FOLLOW_UP_QUESTION = 'Which group is furthest above target?'
const signed = (value: string | number) => (Number(value) > 0 ? '+' : '') + number(value)
const numeric = (column: Column) => /^(u?int|float|double|decimal)/i.test(column.dtype)
const sampleOrders = 'order_id,region,order_date,amount\n101,North,2026-01-02,12.75\n101,North,2026-01-02,12.75\n102,North,2026-01-03,-2.50\n103,South,2026-01-04,-3.25\n'
const sampleTargets = 'region,target\nNorth,10.50\nSouth,-1.25\n'

function SourceFields({ title, datasets, selected, setSelection }: {
  title: string; datasets: Dataset[]; selected: Selection | null; setSelection: (selection: Selection | null) => void
}) {
  const id = useId()
  const dataset = datasets.find(item => item.id === selected?.version)
  function selectDataset(id: number) {
    const next = datasets.find(item => item.id === id)
    if (!next) { setSelection(null); return }
    setSelection({
      version: id,
      group: next.columns.find(column => column.name.toLowerCase() === 'region')?.name ?? next.columns[0]?.name ?? '',
      measure: next.columns.find(column => column.name === (title === 'Actuals' ? 'amount' : 'target') && numeric(column))?.name
        ?? next.columns.find(numeric)?.name ?? '',
    })
  }
  return <fieldset className="source-fields">
    <legend>{title}</legend>
    <label htmlFor={id + '-dataset'}>Dataset</label>
    <select id={id + '-dataset'} required value={selected?.version ?? ''} onChange={event => selectDataset(Number(event.target.value))}>
      <option value="">Choose a dataset</option>
      {datasets.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
    </select>
    {selected && dataset && <div className="column-fields">
      <div>
        <label htmlFor={id + '-group'}>Group by</label>
        <select id={id + '-group'} required value={selected.group} onChange={event => setSelection({ ...selected, group: event.target.value })}>
          {dataset.columns.map(column => <option key={column.name}>{column.name}</option>)}
        </select>
      </div>
      <div>
        <label htmlFor={id + '-measure'}>Measure</label>
        <select id={id + '-measure'} required value={selected.measure} onChange={event => setSelection({ ...selected, measure: event.target.value })}>
          <option value="">Choose a number</option>
          {dataset.columns.filter(numeric).map(column => <option key={column.name}>{column.name}</option>)}
        </select>
      </div>
    </div>}
  </fieldset>
}

function ComparisonView({ result }: { result: Turn }) {
  const [selectedGroup, setSelectedGroup] = useState<string | null>(null)
  const domain = Math.max(1, ...result.groups.map(row => Math.abs(Number(row.difference))))
  const detail = result.groups.find(row => row.group === selectedGroup)
  return <article className="comparison">
    <p className="question">{result.question}</p>
    <h2>{result.answer}</h2>
    <dl className="totals">
      <div><dt>Actual</dt><dd>{number(result.actual_total)} <small>{result.unit}</small></dd></div>
      <div><dt>Target</dt><dd>{number(result.target_total)} <small>{result.unit}</small></dd></div>
      <div><dt>Difference</dt><dd className={Number(result.difference_total) < 0 ? 'negative' : 'positive'}>
        {signed(result.difference_total)} <small>{result.unit}</small></dd></div>
    </dl>
    <figure className="plot">
      <figcaption>Actual minus target by group <span>{result.unit}</span></figcaption>
      <div className="chart-axis" aria-hidden="true"><span>Below target</span><span>Above target</span></div>
      {result.groups.map(row => {
        const score = Number(row.difference)
        const width = Math.abs(score) / domain * 50
        return <button type="button" className="chart-row" key={row.group}
          aria-pressed={selectedGroup === row.group}
          onClick={() => setSelectedGroup(current => current === row.group ? null : row.group)}>
          <span className="group-label">{row.group}</span>
          <span className="track" aria-hidden="true">
            <i className={score < 0 ? 'below' : 'above'} style={{ width: width + '%', left: (score < 0 ? 50 - width : 50) + '%' }} />
          </span>
          <strong className={score < 0 ? 'negative' : 'positive'}>{signed(row.difference)}</strong>
        </button>
      })}
      {detail && <p className="chart-detail" role="status">
        {detail.group} recorded {number(detail.actual)} {result.unit} against a target of {number(detail.target)} {result.unit}.
      </p>}
    </figure>
    <details className="evidence">
      <summary>Source evidence</summary>
      <dl className="sources">
        {[result.actual_source, result.target_source].map((source, index) => <div key={source.version}>
          <dt>{index === 0 ? 'Actuals' : 'Targets'}</dt>
          <dd>{source.name} · Version {source.version}</dd>
          <dd>{number(source.rows)} rows · {source.measure} grouped by {source.group}</dd>
        </div>)}
      </dl>
      <div className="table-scroll"><table>
        <thead><tr><th scope="col">Group</th><th scope="col">Actual</th><th scope="col">Target</th><th scope="col">Difference</th></tr></thead>
        <tbody>{result.groups.map(row => <tr key={row.group}><th scope="row">{row.group}</th>
          <td>{number(row.actual)}</td><td>{number(row.target)}</td><td>{signed(row.difference)}</td>
        </tr>)}</tbody>
      </table></div>
    </details>
    <CsvDownload path={'/results/' + result.run_id + '/download'} filename="comparison.csv" label="Download comparison CSV" />
  </article>
}

function FixtureCheck({ result }: { result: Turn }) {
  const expected = { North: 12.5, South: -2 }
  const observations = Object.entries(expected).map(([group, value]) => ({
    group, value, observed: result.groups.find(row => row.group === group)?.difference,
  }))
  const matches = observations.every(row => Number(row.observed) === row.value) && result.groups.length === 2
  return <section className="comparison" aria-label="Ground truth check">
    <h2>Ground truth check</h2>
    <p role="status">{matches ? 'Both groups match the fixture.' : 'The comparison differs from the fixture.'}</p>
    <table><thead><tr><th>Group</th><th>Expected difference</th><th>Observed difference</th></tr></thead>
      <tbody>{observations.map(row => <tr key={row.group}><th scope="row">{row.group}</th>
        <td>{signed(row.value)}</td><td>{row.observed === undefined ? 'Missing' : signed(row.observed)}</td>
      </tr>)}</tbody>
    </table>
  </section>
}

export function Comparison({ datasets, refresh }: { datasets: Dataset[]; refresh: () => Promise<void> }) {
  const [actual, setActual] = useState<Selection | null>(null)
  const [target, setTarget] = useState<Selection | null>(null)
  const [sample, setSample] = useState<[Dataset, Dataset] | null>(null)
  const [unit, setUnit] = useState('')
  const [turns, setTurns] = useState<Turn[]>([])
  const [question, setQuestion] = useState('')
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [retry, setRetry] = useState<Submission | null>(null)
  const result = turns.at(-1)
  const comparison = turns.findLast(turn => turn.question === COMPARE_QUESTION)

  function fail(error: unknown) { setError(message(error)) }

  async function openSample() {
    setBusy('Loading sample datasets')
    setError('')
    try {
      let pair = sample
      if (!pair || !pair.every(source => datasets.some(item => item.id === source.id))) {
        const orders = await publish(new File([sampleOrders], 'sample-orders.csv'))
        const targets = await publish(new File([sampleTargets], 'sample-targets.csv'))
        pair = [orders, targets]
        setSample(pair)
        await refresh()
      }
      setActual({ version: pair[0].id, group: 'region', measure: 'amount' })
      setTarget({ version: pair[1].id, group: 'region', measure: 'target' })
      setUnit('USD')
    } catch (error) { fail(error) }
    finally { setBusy('') }
  }

  async function submit(input: Submission) {
    setBusy('Checking datasets and calculating results')
    setError('')
    setRetry(null)
    try {
      const answer = await api<Result>(input.endpoint, json(input.body))
      await refresh()
      setTurns(current => [...current.filter(turn => turn.run_id !== answer.run_id), { ...answer, question: input.question }])
      setQuestion('')
    } catch (error) {
      fail(error)
      if (!(error instanceof RequestError) || error.status >= 500) setRetry(input)
    } finally { setBusy('') }
  }

  function compare(event: FormEvent) {
    event.preventDefault()
    if (!actual || !target) return
    void submit({
      endpoint: '/comparisons', body: { actual, target, unit, run_id: crypto.randomUUID() }, question: COMPARE_QUESTION,
    })
  }

  function followUp(event: FormEvent) {
    event.preventDefault()
    if (!comparison) return
    if (!/^which (group|region) (is furthest above|exceeded) (its )?target\??$/i.test(question.trim())) {
      setError('This workspace supports “Which group is furthest above target?” as a follow-up.')
      return
    }
    void submit({
      endpoint: '/follow-up', body: { previous_run: comparison.run_id, run_id: crypto.randomUUID() },
      question: question.trim(),
    })
  }

  const fixture = sample && result && result.unit === 'USD'
    && result.actual_source.version === sample[0].id && result.target_source.version === sample[1].id
    && result.actual_source.group === 'region' && result.target_source.group === 'region'
    && result.actual_source.measure === 'amount' && result.target_source.measure === 'target'
  return <section className="panel comparison-panel">
        <div className="intro"><h1>Compare actuals and targets</h1>
          <p>Check a comparison against the expected result for the synthetic fixture, or select your own uploaded datasets.</p>
          <button className="secondary" type="button" disabled={Boolean(busy)} onClick={openSample}>Load verification fixture</button>
        </div>
        <form className="compare-form" onSubmit={compare}>
          <div className="selections">
            <SourceFields title="Actuals" datasets={datasets.filter(dataset => !dataset.demo)} selected={actual} setSelection={setActual} />
            <SourceFields title="Targets" datasets={datasets.filter(dataset => !dataset.demo)} selected={target} setSelection={setTarget} />
          </div>
          <div className="form-actions">
            <label>Shared unit <input required maxLength={20} value={unit} onChange={event => setUnit(event.target.value)} placeholder="e.g. USD" /></label>
            <button className="primary" disabled={Boolean(busy) || !actual || !target || actual.version === target.version}>Run comparison</button>
          </div>
        </form>
        {busy && <p className="status" role="status">{busy}…</p>}
        {error && <div className="error" role="alert">{error}
          {retry && <button type="button" onClick={() => submit(retry)} disabled={Boolean(busy)}>Retry request</button>}
        </div>}
        {result && <ComparisonView key={result.run_id} result={result} />}
        {fixture && result && <FixtureCheck result={result} />}
        {turns.length > 1 && <details className="prior-turns"><summary>Earlier answers ({turns.length - 1})</summary>
          {turns.slice(0, -1).map(turn => <div className="prior-turn" key={turn.run_id}><p>{turn.question}</p><strong>{turn.answer}</strong></div>)}
        </details>}
        {comparison && <form className="follow-up" onSubmit={followUp}>
          <label htmlFor="follow-up">Ask a follow-up</label>
          <div><input id="follow-up" required value={question} onChange={event => setQuestion(event.target.value)} placeholder={FOLLOW_UP_QUESTION} />
            <button className="primary" disabled={Boolean(busy)}>Ask</button></div>
          <button className="suggestion" type="button" onClick={() => setQuestion(FOLLOW_UP_QUESTION)}>{FOLLOW_UP_QUESTION}</button>
        </form>}
    </section>
}
