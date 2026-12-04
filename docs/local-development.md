# Local development

The React workspace runs on loopback and can answer supported questions with the bundled samples and a disposable PostgreSQL database. The examples below use Python 3.11, Node 22, and the PostgreSQL command-line tools `initdb` and `pg_ctl`.

## Start the workspace

Run from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-portfolio.txt
npm --prefix frontend ci
npm --prefix frontend run build
```

Start a fresh PostgreSQL database on a private Unix socket, load the bundled datasets, and start the app.

```bash
portfolio_db="$(mktemp -d /tmp/daa-portfolio.XXXXXX)"
LC_ALL=C initdb -D "$portfolio_db/db" -A trust -U portfolio_local --no-locale -E UTF8
LC_ALL=C pg_ctl -D "$portfolio_db/db" -l "$portfolio_db/postgres.log" \
  -o "-c listen_addresses='' -c unix_socket_directories=$portfolio_db -c unix_socket_permissions=0700" -w start
export DATABASE_URL="postgresql+psycopg2://portfolio_local@/postgres?host=$portfolio_db"
python -m scripts.setup_db --skip-vector-index
python -m scripts.run_workspace
```

Open the [local workspace](http://127.0.0.1:8000). For owner access, start with `python -m scripts.run_workspace --owner`, enter a fresh disposable password of at least 16 characters, and sign in through History. For an existing local workspace database, run `python -m scripts.setup_db --schema-only` before starting the updated server.

Stop the app with Ctrl+C. In the same shell, run `pg_ctl -D "$portfolio_db/db" -m fast -w stop` to stop the disposable database.

## Try a known answer

Upload the following as `orders.csv` and publish the reviewed version.

```csv
region,amount
North,12
South,8
North,-3
```

Ask **Total amount by region from orders** to get **North 9** and **South 8**. Ask **What about North?** to narrow the result, then **Show answer 1 as a table** to return to both groups. Open **Sources and SQL** to compare the query and CSV. In Comparison, **Load verification fixture** runs the bundled actuals-versus-targets check.

## Run tests and benchmarks

```bash
LC_ALL=C python -m pytest -q
npm --prefix frontend run build
LC_ALL=C python -m pytest -s -q tests/test_comparison.py::test_held_out_primary_planner_evaluation
python -m scripts.benchmark_chart_routing --output /tmp/daa-chart-routing.json
```

Integration tests use disposable PostgreSQL. The planner corpus checks known answers, appropriate clarifications, and unsupported lookups. The chart benchmark uses synthetic results and works without a database or model key. Its optional `--live` flag and the launcher's `--check-clef` make provider requests.

## Optional providers

Use [.env.example](../.env.example) as the settings reference and keep local values in the ignored `.env` file. Start with `--enable-model` to enable the primary planner. Clef Flash is used for unresolved chart choices when its credentials are configured.

| Provider | Settings |
| --- | --- |
| OpenAI | `MODEL_PROVIDER=openai`, `OPENAI_API_KEY` |
| DeepSeek | `MODEL_PROVIDER=deepseek`, `DEEPSEEK_API_KEY` |
| Chat Completions-compatible | `MODEL_PROVIDER=compatible`, `MODEL_BASE_URL`, `MODEL_NAME`, `MODEL_API_KEY` |
| Clef Flash chart choice | `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` |

A model-assisted plan may send the question, authorized dataset metadata, reviewed definitions, and bounded conversation plans. Clef Flash receives eligible chart types, group count, axis type, operation, and display intent. The app uses local chart rules when Clef is unavailable. Shared daily limits are 100 primary planner calls and 200 Clef calls, and provider quotas also apply.

## Guest limits and cleanup

Guest tabs are isolated and share a browser quota of ten prompts per UTC day. There are five active upload slots, five admitted uploads and 50 MiB per day, and a 10 MiB per-file limit. Clear Chat and guest reload start a new workspace with the same daily quota and reset time. Workspaces expire after 30 minutes of inactivity or 24 hours from opening.

Run `python -m scripts.cleanup_guest_uploads` to preview expired or retired guest uploads. Use `--apply` to process one batch, or `--apply --watch` in a separate terminal to sweep every five minutes.

## Run isolated uploads locally

The default parser checks file structure, size, and resource use. Set `UPLOAD_SCAN_REQUIRED=true` to require local ClamAV scanning. For isolated mode, start `clamd` with fresh official signatures on a private Unix socket accessible to the API. Use `OfficialDatabaseOnly yes`, `FailIfCvdOlderThan 3`, `StreamMaxLength 10M`, `MaxFileSize 10M`, `MaxScanSize 64M`, `MaxThreads 2`, `MaxQueue 4`, `AlertExceedsMax yes`, and `AlertEncrypted yes`.

```bash
docker build -f scripts/upload_parser.Dockerfile -t daa-upload-parser:local .
python -m scripts.run_workspace \
  --upload-scanner-socket /path/to/clamd.sock \
  --upload-parser-image daa-upload-parser:local
```

The API checks signature freshness and requires a clean verdict before launching the parser. The parser runs with a read-only image, a non-root user, no outbound network, and a 512 MiB memory limit. FastAPI validates the returned review and row files. This local mode uses the host Docker socket. Public deployment requires review of launcher permissions and scanner capacity.

## Streamlit reference app

The repository also includes a local Streamlit app with a guided owner cleaning wizard and CSV, Excel, and PDF exports. Use the disposable PostgreSQL setup above, install `requirements.txt`, and run `streamlit run app.py`. Use the [configuration template](../.streamlit/secrets.toml.example) to configure local owner access.
