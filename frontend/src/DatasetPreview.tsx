import { number, type Preview } from './client'

export function DatasetPreview({ data, page }: { data: Preview; page: number }) {
  return <section className="preview" aria-labelledby="preview-title">
    <div className="row-between">
      <div><h2 id="preview-title">{data.name}</h2><p>Page {page} · {number(data.rows)} rows</p></div>
    </div>
    <div className="table-scroll"><table>
      <thead><tr>{data.columns.map(column => <th key={column.name} scope="col">{column.name}<small>{column.dtype}</small></th>)}</tr></thead>
      <tbody>{data.preview.map((row, index) => <tr key={index}>
        {data.columns.map(column => <td key={column.name}>{row[column.name] == null ? '—' : String(row[column.name])}</td>)}
      </tr>)}</tbody>
    </table></div>
  </section>
}
