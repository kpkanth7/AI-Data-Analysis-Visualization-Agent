import { useState } from 'react'
import { downloadCsv, message } from './client'

export function CsvDownload({ path, filename, label }: { path: string; filename: string; label: string }) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  async function save() {
    setBusy(true)
    setError('')
    try { await downloadCsv(path, filename) }
    catch (error) { setError(message(error)) }
    finally { setBusy(false) }
  }

  return <div>
    <button type="button" className="download" disabled={busy} onClick={save}>{label}</button>
    {error && <p role="alert">{error}</p>}
  </div>
}
