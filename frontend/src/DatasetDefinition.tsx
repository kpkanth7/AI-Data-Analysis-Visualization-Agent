import { useState, type FormEvent } from 'react'
import { api, json, message, type Dataset, type MetricDefinition, type ReviewedDefinition } from './client'

type MetricDraft = Omit<MetricDefinition, 'aliases' | 'unit'> & { id: number; aliases: string; unit: string }
const operations: MetricDefinition['operation'][] = ['sum', 'average', 'minimum', 'maximum']

export function DatasetDefinitionEditor({ dataset, onSave }: {
  dataset: Dataset; onSave: (definition: ReviewedDefinition) => void
}) {
  const [base, setBase] = useState(dataset.definition?.revision ?? null)
  const [fields, setFields] = useState(() => ({
    row_grain: dataset.definition?.row_grain ?? '',
    entity: dataset.definition?.entity ?? '',
    entity_id: dataset.definition?.entity_id ?? '',
    date_column: dataset.definition?.date_column ?? '',
    date_meaning: dataset.definition?.date_meaning ?? '',
  }))
  const [metrics, setMetrics] = useState<MetricDraft[]>(() => (dataset.definition?.metrics ?? [])
    .map((metric, id) => ({ ...metric, id, aliases: metric.aliases.join(', '), unit: metric.unit ?? '' })))
  const [status, setStatus] = useState<'saving' | 'saved' | ''>('')
  const [error, setError] = useState('')
  const numeric = dataset.columns.filter(column => /^(u?int|float|double|decimal)/i.test(column.dtype))
  const dates = dataset.columns.filter(column => /^datetime/i.test(column.dtype))
  const columns = dataset.columns.map(column => <option key={column.name} value={column.name}>{column.name}</option>)

  function editField(field: keyof typeof fields, value: string) {
    setFields(current => ({ ...current, [field]: value }))
    setStatus('')
  }

  function editMetric(id: number, change: Partial<MetricDraft>) {
    setMetrics(current => current.map(metric => metric.id === id ? { ...metric, ...change } : metric))
    setStatus('')
  }

  async function save(event: FormEvent) {
    event.preventDefault()
    setStatus('saving')
    setError('')
    try {
      const result = await api<ReviewedDefinition>('/datasets/' + dataset.id + '/definition', {
        ...json({
          revision: base,
          definition: {
            row_grain: fields.row_grain.trim() || null,
            entity: fields.entity.trim() || null,
            entity_id: fields.entity_id || null,
            date_column: fields.date_column || null,
            date_meaning: fields.date_column ? fields.date_meaning.trim() || null : null,
            metrics: metrics.map(({ name, column, operation, aliases, unit }) => ({
              name: name.trim(), column, operation, unit: unit.trim() || null,
              aliases: aliases.split(',').map(item => item.trim()).filter(Boolean),
            })),
          },
        }), method: 'PUT',
      })
      setBase(result.revision)
      onSave(result)
      setStatus('saved')
    } catch (error) {
      setStatus('')
      setError(message(error))
    }
  }

  return <details className="dataset-definition">
    <summary>Dataset definition</summary>
    <form onSubmit={save}>
      <fieldset disabled={status === 'saving'}>
        <div className="definition-fields">
          <label>What one row represents<input maxLength={160} value={fields.row_grain}
            onChange={event => editField('row_grain', event.target.value)} placeholder="One invoice line" /></label>
          <label>Entity name<input maxLength={63} value={fields.entity}
            onChange={event => editField('entity', event.target.value)} placeholder="Invoices" /></label>
          <label>Entity ID<select value={fields.entity_id} onChange={event => editField('entity_id', event.target.value)}>
            <option value="">Choose a column</option>{columns}
          </select></label>
          {dates.length > 0 && <label>Trend date<select value={fields.date_column}
            onChange={event => editField('date_column', event.target.value)}>
            <option value="">Choose a date column</option>
            {dates.map(column => <option key={column.name}>{column.name}</option>)}
          </select></label>}
          {fields.date_column && <label>Date meaning<input maxLength={80} value={fields.date_meaning}
            onChange={event => editField('date_meaning', event.target.value)} placeholder="Date payment cleared" /></label>}
        </div>
        {metrics.map((metric, index) => <fieldset key={metric.id} className="definition-metric">
          <legend>Metric {index + 1}</legend>
          <div className="definition-fields">
            <label>Metric name<input required maxLength={63} value={metric.name}
              onChange={event => editMetric(metric.id, { name: event.target.value })} /></label>
            <label>Measure column<select required value={metric.column}
              onChange={event => editMetric(metric.id, { column: event.target.value })}>
              <option value="">Choose a numeric column</option>
              {numeric.map(column => <option key={column.name}>{column.name}</option>)}
            </select></label>
            <label>Calculation<select value={metric.operation}
              onChange={event => editMetric(metric.id, { operation: event.target.value as MetricDefinition['operation'] })}>
              {operations.map(operation => <option key={operation} value={operation}>{operation}</option>)}
            </select></label>
            <label>Unit<input maxLength={32} placeholder="USD" value={metric.unit}
              onChange={event => editMetric(metric.id, { unit: event.target.value })} /></label>
            <label>Aliases (up to 4, separated by commas)<input maxLength={255} value={metric.aliases}
              onChange={event => editMetric(metric.id, { aliases: event.target.value })} /></label>
          </div>
          <button type="button" className="secondary" onClick={() => {
            setMetrics(current => current.filter(item => item.id !== metric.id))
            setStatus('')
          }}>Remove metric {index + 1}</button>
        </fieldset>)}
        <div className="definition-actions">
          {numeric.length > 0 && metrics.length < 6 && <button type="button" className="secondary" onClick={() => {
            setMetrics(current => [...current, {
              id: Math.max(-1, ...current.map(metric => metric.id)) + 1,
              name: '', column: '', operation: 'sum', aliases: '', unit: '',
            }])
            setStatus('')
          }}>Add metric</button>}
          <button type="submit" className="primary">{status === 'saving' ? 'Saving…' : 'Save definition'}</button>
          {status === 'saved' && <span role="status">Definition saved</span>}
        </div>
      </fieldset>
      {error && <p className="error" role="alert">{error}</p>}
    </form>
  </details>
}
