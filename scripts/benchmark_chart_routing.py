"""Compare chart routing on synthetic query results without starting the app."""

import argparse
import json
import math
import statistics
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from time import perf_counter
from typing import Literal
from unittest.mock import patch

import httpx

from core.analysis_workflow import AnalysisStep, ChartKind, ChartSelector, ChartShape, DisplayIntent, DisplayRequest, _charts
from core.clef_charts import configured_clef, select_charts
from core.dataset_chat import QueryPlan

Operation = Literal["sum", "average", "count"]
Display = ChartKind | None
MAX_LIVE_REQUESTS = 10


@dataclass(frozen=True)
class Case:
    name: str
    values: tuple[int | None, ...]
    acceptable_displays: tuple[Display, ...]  # The first choice is preferred.
    intent: DisplayIntent | None = None
    temporal: bool = False
    requested: DisplayRequest | None = None
    operation: Operation = "sum"
    grouped: bool = True
    eligible: bool = False


# Keep these expectations fixed when comparing selectors. Each tuple is one request.
CASES = (
    (Case("quarterly trend", (31, 29, 44, 57), ("line", "bar"), "trend", temporal=True),
     Case("expense mix", (23, 61, 16), ("pie", "bar"), "share_of_total")),
    (Case("signed balances", (45, -32, 17), ("bar",), "comparison"),
     Case("exact unit counts", (5, 8, 12), ("table",), "exact_values", operation="count")),
    (Case("dated signed trend", (-8, 2, 14, -5), ("line", "bar"), "trend", temporal=True),
     Case("regional totals", (21, 27, 33), ("bar", "table"), "comparison")),
    (Case("small share of total", (88, 4, 5, 3), ("pie", "bar"), "share_of_total"),
     Case("large share of total", (16, 2, 19, 8, 14, 11, 4, 20, 6), ("bar", "table"), "share_of_total")),
    (Case("signed share request", (24, -4, 12), ("bar", "table"), "share_of_total"),
     Case("incomplete category", (25, None, 19), ("bar", "table"), "comparison")),
    (Case("exact dated values", (12, 14, 18), ("table",), "exact_values", temporal=True),
     Case("precision with many groups", tuple(range(21, 41)), ("table",), "exact_values", operation="average")),
    (Case("missing date value", (24, None, 32), ("bar", "table"), "trend", temporal=True),
     Case("date comparison", (44, 51, 48), ("bar", "line"), "comparison", temporal=True)),
    (Case("ambiguous intent", (20, 45, 70), ("bar", "table"), eligible=True),
     Case("ambiguous temporal intent", (9, -12, 20), ("line", "bar"), temporal=True)),
    (Case("unspecified signed groups", (40, -25, 12), ("bar", "table"), eligible=True),
     Case("unspecified average by group", (18, 27, 23), ("bar", "table"), operation="average", eligible=True)),
    (Case("average is not additive", (50, 20, 30), ("bar", "table"), "share_of_total", operation="average"),
     Case("zero in share", (0, 40, 60), ("bar", "table"), "share_of_total")),
    (Case("inferred trend before another request", (70, 39, 45), ("line", "bar"), "trend", temporal=True),
     Case("explicit bar for last section", (41, 54, 47), ("bar",), "exact_values", requested="bar", eligible=False)),
    (Case("explicit table", (23, 51, 30), ("table",), requested="table", eligible=False),
     Case("invalid requested pie", (56, -20, 30), ("bar",), requested="pie", eligible=False)),
    (Case("single result group", (17,), (None,), eligible=False),
     Case("no numeric values", (None, None), (None,), eligible=False)),
    (Case("skip chart on grouped result", (91, 20), (None,), requested="none"),
     Case("many groups for a table", tuple(range(25)), ("table",))),
    (Case("ungrouped count", (42,), (None,), operation="count", grouped=False, eligible=False),),
)


def build_state(batch: tuple[Case, ...], selector: ChartSelector | None) -> dict:
    catalog = {}
    steps = []
    sections = []
    for version, case in enumerate(batch, start=1):
        labels = [(date(2026, 1, 1) + timedelta(days=index)).isoformat() if case.temporal else f"Group {index + 1}"
                  for index in range(len(case.values))]
        rows = ([{"group": label, "value": value} for label, value in zip(labels, case.values, strict=True)]
                if case.grouped else [{"value": case.values[0]}])
        dtype = "datetime64[ns]" if case.temporal else "object"
        catalog[version] = {"columns_json": [{"name": "group", "dtype": dtype}]}
        steps.append(AnalysisStep(
            version=version, question=case.name, chart=case.requested, display_intent=case.intent,
            query=QueryPlan(operation=case.operation, group="group" if case.grouped else None),
        ))
        sections.append({"rows": rows, "chart": {"label": "Synthetic result"} if case.grouped else None})
    return {"steps": steps, "sections": sections, "catalog": catalog, "selector": selector}


def display(section: dict) -> Display:
    chart = section["chart"]
    return chart["kind"] if chart else "table" if section.get("show_table") else None


def intent_rules(shapes: dict[str, ChartShape]) -> dict[str, ChartKind]:
    by_intent = {"comparison": "bar", "exact_values": "table", "share_of_total": "pie", "trend": "line"}
    choices = {}
    for section, shape in shapes.items():
        preferred = by_intent.get(shape["intent"])
        if preferred in shape["options"]:
            choices[section] = preferred
    return choices


def latency_ms(timings: list[float]) -> dict:
    if not timings:
        return {"p50_ms": None, "p95_ms": None}
    ordered = sorted(timings)
    return {"p50_ms": round(statistics.median(ordered), 3),
            "p95_ms": round(ordered[math.ceil(0.95 * len(ordered)) - 1], 3)}


def score(mode: str, selector: ChartSelector | None = None) -> dict:
    results = []
    timings = []
    batches = []
    for index, batch in enumerate(CASES, start=1):
        proposed = {}
        accepted = {}

        def record(shapes):
            if proposed:
                raise AssertionError("Chart selection should run once per request.")
            proposed.update(shapes)
            accepted.update(selector(shapes))
            return accepted

        state = build_state(batch, record if selector else None)
        expected_rows = deepcopy([section["rows"] for section in state["sections"]])
        started = perf_counter()
        sections = _charts(state)["sections"]
        elapsed_ms = (perf_counter() - started) * 1000
        timings.append(elapsed_ms)
        if proposed:
            batches.append({"batch": index, "questions": len(proposed), "accepted": len(accepted),
                            "stage_ms": round(elapsed_ms, 3)})
        if [section["rows"] for section in sections] != expected_rows:
            raise AssertionError("A selector changed the source rows.")
        for position, (case, section) in enumerate(zip(batch, sections, strict=True)):
            chosen = display(section)
            key = f"step_{position}"
            eligible = key in proposed
            if selector and eligible != case.eligible:
                raise AssertionError(f"Unexpected chart model eligibility for {case.name}.")
            results.append({"case": case.name, "chosen": chosen, "preferred": case.acceptable_displays[0],
                            "acceptable": chosen in case.acceptable_displays,
                            "preferred_match": chosen == case.acceptable_displays[0],
                            "eligible": case.eligible, "used_suggestion": key in accepted and accepted[key] == chosen})
    return {"mode": mode, "cases": results, "eligible_batches": batches,
            "stage_latency": latency_ms(timings),
            "acceptable": sum(item["acceptable"] for item in results),
            "preferred": sum(item["preferred_match"] for item in results)}


def compare_to_baseline(baseline: dict, candidate: dict) -> dict:
    outcomes = {"changed": 0, "improved": 0, "regressed": 0}
    for original, new in zip(baseline["cases"], candidate["cases"], strict=True):
        outcomes["changed"] += original["chosen"] != new["chosen"]
        original_score = original["acceptable"] + original["preferred_match"]
        new_score = new["acceptable"] + new["preferred_match"]
        outcomes["improved"] += new_score > original_score
        outcomes["regressed"] += new_score < original_score
    return outcomes


def measure_live() -> dict:
    settings = configured_clef()
    requests = []
    post = httpx.post

    def observe(*args, **kwargs):
        started = perf_counter()
        record = {"status": None, "input_tokens": None}
        try:
            response = post(*args, **kwargs)
            record["status"] = response.status_code
            if response.is_success:
                try:
                    tokens = response.json()["result"]["usage"]["input_tokens"]
                except (ValueError, KeyError, TypeError):
                    pass
                else:
                    if type(tokens) is int and tokens >= 0:
                        record["input_tokens"] = tokens
            return response
        finally:
            record["http_ms"] = round((perf_counter() - started) * 1000, 3)
            requests.append(record)

    with patch("core.clef_charts.httpx.post", side_effect=observe):
        result = score("clef", lambda shapes: select_charts(settings, shapes))
    return {**result, "requests": requests,
            "provider_latency": latency_ms([item["http_ms"] for item in requests]),
            "reported_input_tokens": sum(item["input_tokens"] or 0 for item in requests),
            "responses_missing_usage": sum(item["input_tokens"] is None for item in requests)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true",
                        help=f"Opt in to at most {MAX_LIVE_REQUESTS} Workers AI requests.")
    parser.add_argument("--output", type=Path, help="Write the results as JSON to this file.")
    options = parser.parse_args()
    baseline = score("local")
    declined = score("declined", lambda _: {})
    if [item["chosen"] for item in declined["cases"]] != [item["chosen"] for item in baseline["cases"]]:
        raise SystemExit("Fallback changed a local chart decision.")
    candidate = score("intent_rules", intent_rules)
    result = {"case_count": len(baseline["cases"]), "baseline": baseline,
              "declined": declined, "intent_rules": candidate,
              "intent_rules_vs_baseline": compare_to_baseline(baseline, candidate)}
    if options.live:
        if len(declined["eligible_batches"]) > MAX_LIVE_REQUESTS:
            parser.error("The benchmark exceeds its live request budget.")
        try:
            result["live"] = measure_live()
            result["live_vs_baseline"] = compare_to_baseline(baseline, result["live"])
        except ValueError as error:
            parser.error(str(error))
    if options.output:
        options.output.write_text(json.dumps(result, indent=2) + "\n")
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
