# Data Analysis Agent

Upload a spreadsheet, explore its columns, and ask questions in plain language. Each calculated answer includes the dataset version, the SQL used, and downloadable evidence so you can check the result.

**Deployed workspace** · _URL pending_

## Workspace tour

| View | What you can do |
| --- | --- |
| **Data** | Upload CSV or values-only XLSX, compare the parsed and cleaned previews, and publish the version you want to analyze. Cleaning drops fully blank rows and exact duplicates. |
| **Explorer** | Browse demos and your uploads, preview rows, and define what a row, date, or metric means for an uploaded version. Open that version in Chat. |
| **Chat** | Pick a starter or write a question. Inspect the chart, table, sources, SQL, and CSV. Use **Follow up** or name an earlier answer and part. |
| **History** | Sign in as the owner, reopen a saved conversation after refresh, and load earlier answers in its transcript. |

**Comparison** is a separate verification view. Select **Load verification fixture** to see the synthetic actuals and targets. The expected totals are **19.75 actual**, **9.25 target**, and **+10.50 difference**. The view shows the observed results and the CSV evidence.

<a id="run-the-local-portfolio-prototype"></a>

## Run locally

Use Python 3.11, Node 22, and PostgreSQL tools (`initdb` and `pg_ctl`). From the repository root, create an isolated Python environment and build the React UI.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-portfolio.txt
npm --prefix frontend ci
npm --prefix frontend run build
```

Start a disposable PostgreSQL instance on a private Unix socket, load the bundled sample datasets, and start the app on loopback.

```bash
portfolio_db="$(mktemp -d /tmp/daa-portfolio.XXXXXX)"
LC_ALL=C initdb -D "$portfolio_db/db" -A trust -U portfolio_local --no-locale -E UTF8
LC_ALL=C pg_ctl -D "$portfolio_db/db" -l "$portfolio_db/postgres.log" \
  -o "-c listen_addresses='' -c unix_socket_directories=$portfolio_db -c unix_socket_permissions=0700" -w start
export DATABASE_URL="postgresql+psycopg2://portfolio_local@/postgres?host=$portfolio_db"
python -m scripts.setup_db --skip-vector-index
python -m scripts.run_workspace
```

Open the [local workspace](http://127.0.0.1:8000). The bundled starters, supported counts and grouped totals, and Comparison work in a checkout with no provider credentials. For owner access, start with `python -m scripts.run_workspace --owner`, enter a fresh disposable password of at least 16 characters, and sign in through History.

To update an existing local workspace database, run `python -m scripts.setup_db --schema-only` before starting the server. To stop the disposable setup, press Ctrl+C in the server terminal, then run `pg_ctl -D "$portfolio_db/db" -m fast -w stop` in the same shell.

## Try a question

Upload `orders.csv` in Data and publish the reviewed version.

```csv
region,amount
North,12
South,8
North,-3
```

Ask **Total amount by region from orders**. The rows are **North 9** and **South 8**. Ask **What about North?** to narrow the result, or **Show answer 1 as a table** to return to both groups. **Sources and SQL** has the exact query and evidence CSV.

In Explorer, a dataset definition can give a metric a business name and aliases. For example, define **Revenue** as the sum of `net_sales` in USD and add **turnover** as an alias. Chat uses the reviewed definition and records it with the evidence.

## Chat, access, and retention

- **Guest workspaces.** Guest tabs are isolated and share a browser quota of ten prompts per UTC day. There are five active upload slots, five admitted uploads and 50 MiB per day, and a 10 MiB per-file limit. An unrelated admitted message uses one prompt and receives a redirect.
- **Reset and expiry.** Clear Chat and guest reload start a new workspace with the same daily quota and reset time. A workspace ends after 30 minutes of inactivity or 24 hours from opening. Old uploads and evidence lose access when the workspace ends.
- **Follow-ups.** Guests have up to ten completed turns of verified plans in the active workspace. The owner planner can use six recent turns and four preceding turns in compact form. Numbered owner answers retain their labels as sources are deleted or earlier pages are loaded. Evidence requires current access to every source version.
- **Stop and retry.** Stop prevents publishing an unfinished answer. A SQL read or model request already underway can finish under its timeout. Guest retries with the same request ID reuse the original response within the five-minute receipt window.
- **Local cleanup.** Run `python -m scripts.cleanup_guest_uploads` to preview expired or retired guest uploads. Add `--apply` to sweep a batch, or use `--apply --watch` in a separate local terminal to sweep every five minutes.

## How an answer is produced

React requests an analysis from FastAPI. LangGraph first tries local rules and can use a typed LangChain planner for harder wording. FastAPI validates source versions, columns, reviewed definitions, and lookup keys. SQLAlchemy compiles the read-only query, PostgreSQL calculates the result, and the result feeds the answer, chart or table, and evidence CSV. A lookup requires one matching right-side row per key so that a join cannot silently double-count the base rows.

### Optional model providers

Use the ignored `.env` file and [.env.example](.env.example) as the settings reference. Start with `--enable-model` to enable the primary planner. Clef Flash is used for unresolved chart choices when its credentials are configured.

| Option | Settings |
| --- | --- |
| OpenAI | `MODEL_PROVIDER=openai`, `OPENAI_API_KEY` |
| DeepSeek | `MODEL_PROVIDER=deepseek`, `DEEPSEEK_API_KEY` |
| Chat Completions-compatible | `MODEL_PROVIDER=compatible`, `MODEL_BASE_URL`, `MODEL_NAME`, `MODEL_API_KEY` |
| Clef Flash chart choice | `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` |

A model-assisted plan may send the question, authorized dataset metadata, reviewed definitions, and bounded conversation plans. Clef Flash receives eligible chart types, group count, axis type, operation, and a coarse display intent. The app uses local chart rules when Clef is unavailable. Shared daily limits are 100 primary planner calls and 200 Clef calls. Provider quotas also apply.

`python -m scripts.benchmark_chart_routing --output /tmp/daa-chart-routing.json` compares local chart policies with synthetic results. The optional `--live` flag and the launcher's `--check-clef` make provider requests.

### Run isolated uploads locally

The default parser checks file structure, size, and resource usage. Local ClamAV scanning can be required with `UPLOAD_SCAN_REQUIRED=true`. For the isolated mode, start `clamd` with fresh official signatures and a private Unix socket accessible to the API. Use `OfficialDatabaseOnly yes`, `FailIfCvdOlderThan 3`, `StreamMaxLength 10M`, `MaxFileSize 10M`, `MaxScanSize 64M`, `MaxThreads 2`, `MaxQueue 4`, `AlertExceedsMax yes`, and `AlertEncrypted yes`.

```bash
docker build -f scripts/upload_parser.Dockerfile -t daa-upload-parser:local .
python -m scripts.run_workspace \
  --upload-scanner-socket /path/to/clamd.sock \
  --upload-parser-image daa-upload-parser:local
```

The API checks the signature age and requires a clean verdict before launching the parser. The parser runs with a read-only image, a non-root user, no outbound network, and a 512 MiB memory limit. FastAPI validates the returned review and row files. This local mode uses the host Docker socket. Public deployment requires a review of launcher permissions and scanner capacity.

## Verify locally

```bash
LC_ALL=C python -m pytest -q
npm --prefix frontend run build
```

The suite covers scoped reads, upload and quota handling, verified answers and exports, conversation recovery, and Streamlit regressions. Integration fixtures create disposable PostgreSQL databases. Keep `initdb` and `pg_ctl` on your path.

## Project layout

| Path | Purpose |
| --- | --- |
| `frontend/` | React and TypeScript workspace |
| `portfolio_api.py` | FastAPI routes for uploads, Chat, History, and Comparison |
| `core/` and `db/` | Typed analysis, dataset definitions, evidence, lifecycle, and PostgreSQL access |
| `scripts/` | Local setup, cleanup, scanner integration, and benchmarks |
| `data/demo/` and `tests/` | Bundled datasets and test fixtures |
| `app.py`, `agent/`, and `ui/` | Original Streamlit app and analysis tools |

### Original Streamlit app

The repository also includes a local Streamlit app with a guided owner cleaning wizard for duplicates, missing values, types, and outliers. It supports CSV and Excel exports and session PDF reports. Use the local PostgreSQL setup above, install `requirements.txt`, and run `streamlit run app.py`. Follow the [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example) template when configuring local owner access.
