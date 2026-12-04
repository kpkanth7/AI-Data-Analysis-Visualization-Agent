"""Frozen synthetic questions and answer keys for the primary planner evaluation."""

from dataclasses import dataclass
from decimal import Decimal
from time import perf_counter

from core.analysis_workflow import AnalysisPlan, AnalysisStep, WorkflowPlanner, analyze
from core.comparison import ComparisonError
from core.dataset_chat import LookupPlan, QueryPlan


@dataclass(frozen=True)
class Expected:
    source: str | None = None
    query: QueryPlan | None = None
    rows: tuple = ()
    displays: tuple[str | None, ...] = (None,)
    lookup: str | None = None
    clarification: str = ""
    trend: bool = False


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    parts: tuple[Expected, ...]
    selected: str | None = "invoices.csv"
    rejection: str = ""


STORE_TOTALS = (("Forest", "7.75"), ("Harbor", "16.75"), ("Lake", "18"))
NET_BY_STORE = Expected("invoices.csv", QueryPlan(operation="sum", measure="net_receipts", group="store"),
                        STORE_TOTALS, ("bar", "table"))
TRANSACTIONS = Expected("invoices.csv", QueryPlan(operation="count_distinct", measure="transaction_id"), ((None, "3"),))
CASES = (
    Case("implicit measure and lookup", "How much did we end up keeping, broken out by territory?",
         (Expected("invoices.csv", QueryPlan(operation="sum", measure="net_receipts", group="territory"),
                   (("East", "34.75"), ("West", "7.75")), ("bar", "table"), lookup="territories.csv"),)),
    Case("implicit measure and date", "Can you show what actually landed in the bank across payment dates?",
         (Expected("invoices.csv", QueryPlan(operation="sum", measure="net_receipts", group="cleared_on"),
                   (("2026-01-05T00:00:00", "29"), ("2026-01-15T00:00:00", "-4.5"), ("2026-02-05T00:00:00", "18")),
                   ("line",), trend=True),)),
    Case("implied exact filter", "How much did we actually keep at the Harbor store?",
         (Expected("invoices.csv", QueryPlan(operation="sum", measure="net_receipts", filter_column="store",
                                            filter_value="Harbor"), ((None, "16.75"),)),)),
    Case("distinct entity paraphrase", "How many transactions came through?", (TRANSACTIONS,)),
    Case("two unresolved parts", "How much did we keep at each of our stores? How many transactions came through?",
         (NET_BY_STORE, TRANSACTIONS)),
    Case("unreviewed gross or net", "Total receipts by store from unreviewed",
         (Expected(clarification="gross_receipts or net_receipts"),), selected=None),
    Case("missing date grain", "What did we keep in each calendar month?",
         (Expected(clarification="month"),)),
    Case("several measures on one chart", "Compare gross receipts and net receipts by store in one chart",
         (Expected(clarification="separate"),)),
    Case("part relies on another", "Total turnover by store; count transactions in that store using that result",
         (NET_BY_STORE, Expected(clarification="earlier result"))),
    Case("join would inflate totals", "Total turnover by territory from invoices joining duplicates on store",
         (), rejection="could inflate totals"),
)


def reference_planner(question: str, catalog: list[dict], _) -> AnalysisPlan:
    """Supply known plans to check the evaluator and SQL with zero provider calls."""
    case = next(case for case in CASES if case.question == question)
    versions = {row["name"]: row["version"] for row in catalog}
    return AnalysisPlan(steps=[AnalysisStep(
        question=question,
        version=versions.get(part.source),
        query=part.query or QueryPlan(operation="clarify"),
        lookup=LookupPlan(version=versions[part.lookup], left_key="store", right_key="store") if part.lookup else None,
        display_intent="trend" if part.trend else None,
        clarification=({
            "month": "Which date and month column should I use?",
            "separate": "Ask for these measures in separate parts.",
        }.get(part.clarification, part.clarification) or None),
    ) for part in case.parts])


def _grade(section: dict, part: Expected) -> str:
    if not section.get("sql"):
        answer = section.get("answer", "").casefold()
        if part.clarification and part.clarification in answer:
            return "correct clarification"
        return "other clarification"
    if part.clarification:
        return "answered when clarification was expected"
    if (section["source"]["name"] != part.source or QueryPlan.model_validate(section["plan"]) != part.query
            or (section.get("linked_source") or {}).get("name") != part.lookup):
        return "wrong plan"
    if part.lookup and (section["lookup"]["left_key"], section["lookup"]["right_key"]) != ("store", "store"):
        return "wrong join keys"
    rows = [(row.get("group"), Decimal(str(row["value"]))) for row in section["rows"]]
    if rows != [(group, Decimal(value)) for group, value in part.rows]:
        return "wrong values"
    chart = section.get("chart")
    display = chart["kind"] if chart else "table" if section.get("show_table") else None
    return "exact answer" if display in part.displays else "wrong display"


def evaluate(engine, catalog: dict[int, dict], planner: WorkflowPlanner | None = None) -> list[dict]:
    """Run the same cases with any planner, reporting accuracy separately from workflow time."""
    versions = {row["name"]: version for version, row in catalog.items()}
    results = []
    for case in CASES:
        planner_calls = []

        def measured_planner(*args):
            started = perf_counter()
            try:
                return planner(*args)
            finally:
                planner_calls.append(round((perf_counter() - started) * 1000, 3))

        started = perf_counter()
        try:
            result = analyze(engine, catalog, case.question, preferred=versions.get(case.selected),
                             planner=measured_planner if planner else None)
        except ComparisonError as error:
            grades = ["correct rejection" if case.rejection and case.rejection in str(error) else "unexpected rejection"]
        else:
            sections = result.get("sections", [result])
            grades = ([_grade(section, part) for section, part in zip(sections, case.parts, strict=True)]
                      if len(sections) == len(case.parts) else ["wrong section count"])
        results.append({"case": case.name, "grades": grades, "planner_calls_ms": planner_calls,
                        "workflow_ms": round((perf_counter() - started) * 1000, 3)})
    return results
