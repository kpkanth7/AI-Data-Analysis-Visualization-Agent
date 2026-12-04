# Data Analysis Agent

A spreadsheet analysis workspace for asking questions in plain language and checking the answers. Upload a CSV or Excel file, review the data you want to publish, and ask about counts, totals, groups, or trends. Each calculated answer links back to the dataset version, read-only SQL, and downloadable evidence.

**Deployed workspace** · _URL pending_

**Development** · [Local setup and verification](docs/local-development.md)

## What you can do

| View | What it does |
| --- | --- |
| **Data** | Review an upload, compare its parsed and cleaned previews, and publish the version you want to analyze. |
| **Explorer** | Browse rows and define what a row, date, or metric means. For example, define revenue as the sum of net sales and use that definition in Chat. |
| **Chat** | Ask a question, narrow an earlier result, or refer to a specific answer and part. Inspect the chart or table, source versions, SQL, and CSV. |
| **History** | Reopen an owner conversation after refresh, load older answers, and continue from stable answer numbers. |

**Comparison** is a separate verification view. Its synthetic actuals and targets fixture should return **19.75 actual**, **9.25 target**, and a **+10.50 difference**. The view shows expected and observed group values side by side.

## Architecture

```mermaid
flowchart TD
    Workspace["React workspace"] --> API["FastAPI<br/>Workspace access and dataset scope"]
    API -->|Upload| Intake["pandas<br/>Parse and review"]
    Intake -->|Publish version| Store[("PostgreSQL<br/>Datasets, definitions, and History")]
    API -->|Chat| Plan["LangGraph<br/>Local rules and verified context"]
    Plan -.-> Model["Optional LangChain planner<br/>Typed plan for harder questions"]
    Plan --> Check["Validate versions, columns, and join keys"]
    Check -->|SQLAlchemy read-only query| Store
    Store -->|Verified result rows| Evidence["Answer, chart or table, and evidence CSV"]
    Evidence --> Workspace
    Store -.->|Authorized transcript| API
```

The workflow gives clear questions a local path and uses a typed model plan for harder wording when a provider is enabled. PostgreSQL calculates the result. A lookup must have unique keys and match every source row before the app includes its totals. The answer, chart or table, and CSV use the same verified rows.

Follow-ups retrieve server-verified plans within the current workspace or owner conversation. The app rechecks source access before reusing evidence. Guest workspaces expire independently of their daily prompt quota, and Clear Chat retires the workspace while preserving that quota.

### What went into building it

| Layer | Tools and role |
| --- | --- |
| Browser and API | **React, TypeScript, and Vite** for the workspace. **FastAPI and Uvicorn** serve the interface and enforce guest and owner access. |
| Planning and display | **LangGraph** coordinates planning, reads, and chart selection. **LangChain and Pydantic** handle structured plans from an optional model provider. **Clef Flash** is an optional chart selector for cases the local rules leave open. |
| Data and evidence | **pandas** prepares upload previews. **SQLAlchemy and PostgreSQL** handle validated reads, versioned datasets, quotas, and owner History. |
| Verification | **pytest** exercises known-answer cases against disposable PostgreSQL. **Playwright and Chrome** verify the guest and owner journeys. |

## Evaluation and performance

I evaluate changes against fixed synthetic datasets and known answers before testing a live model. A case passes when its numbers and source versions match the fixture, or when the app gives the expected clarification or rejection. I also check that displayed rows and CSV evidence agree.

| Local conversation benchmark | Expected outcomes | Planner calls | API latency p50 / p95 |
| --- | --- | --- | --- |
| Guest, six runs through all ten prompts | 48/60 → **60/60** | 18 → 18 | 15.33 / 17.67 ms → 17.78 / 21.27 ms |
| Owner, six runs of five follow-ups | 24/30 → **30/30** | 6 → 6 | 12.60 / 16.00 ms → 14.88 / 19.34 ms |

The table compares the six-turn baseline with the implemented memory design. Timings are per-request wall time from warm, sequential FastAPI test-client calls with a deterministic planner and disposable PostgreSQL. p50 is the median and p95 shows the slower end of the measured requests. The added context resolved earlier references with the same number of planner calls. The new filtered follow-up needed a SQL read, and local response times rose.

The production frontend build and **163 local tests** passed. Browser checks covered all ten guest prompts, Clear Chat and quota preservation, owner reload, and loading the oldest answer in a 101-turn transcript. Live-provider accuracy, token usage, and hosted latency are separate measurements still to be collected. [Known-answer cases](tests/planner_cases.py) · [Chart benchmark](scripts/benchmark_chart_routing.py)

## Observability roadmap

1. **Measure each stage.** On synthetic traffic, correlate the browser submission and rendered answer with API admission, planning, validation, PostgreSQL reads, and chart selection. Record durations, outcome codes, planner calls, and provider-reported tokens when available. Report p50 and p95 separately for local rules, model-assisted requests, and evidence reuse. Use an allowlist of trace fields and synthetic inputs for external experiments. [LangSmith trace masking](https://docs.langchain.com/langsmith/mask-inputs-outputs)
2. **Compare traces and test runs.** Evaluate **LangSmith** first for replaying the fixed corpus as experiments alongside LangGraph traces. Evaluate **Langfuse** if an OpenTelemetry-based trace pipeline or a self-hosted option fits the project. Compare stage visibility, input masking, and token and cost reporting before choosing a tool. [LangSmith evaluation](https://docs.langchain.com/langsmith/evaluation-types) · [Langfuse tracing](https://langfuse.com/docs/observability/data-model) · [Langfuse usage tracking](https://langfuse.com/docs/observability/features/token-and-cost-tracking)
3. **Judge speed alongside accuracy.** Require the known-answer and access checks to pass, then compare browser time to a visible answer and p95 latency on the same workload. Divide total provider spend by the number of correct answers, so failed requests still count toward cost. Record cold starts, warm responses, live inference, and hosted load separately.

The current evaluation uses local fixtures and benchmarks. External tracing is planned.

<a id="run-the-local-portfolio-prototype"></a>

## Run the project

The development guide covers the disposable database, owner sign-in, optional providers, and reproducible checks. [Local development](docs/local-development.md)
