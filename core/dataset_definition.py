"""Reviewed business terms attached to an uploaded dataset version."""

import re
from typing import Annotated, Literal

from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from core.analysis_intent import normalized
from core.comparison import ComparisonError
from core.dataset_chat import QueryPlan

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=63)]


class MetricDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Name
    column: Name
    operation: Literal["sum", "average", "minimum", "maximum"] = "sum"
    aliases: list[Name] = Field(default_factory=list, max_length=4)
    unit: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=32)] | None = None


class DatasetDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    row_grain: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)] | None = None
    entity: Name | None = None
    entity_id: Name | None = None
    date_column: Name | None = None
    date_meaning: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)] | None = None
    metrics: list[MetricDefinition] = Field(default_factory=list, max_length=6)


def validate_definition(definition: DatasetDefinition, columns: list[dict]) -> None:
    types = {column["name"]: column["dtype"] for column in columns}
    physical = {}
    for name in types:
        physical.setdefault(normalized(name), set()).add(name)
    if bool(definition.entity) != bool(definition.entity_id):
        raise ComparisonError("Provide both a name for the entity and its ID column.")
    if definition.entity_id and definition.entity_id not in types:
        raise ComparisonError("Choose an entity ID column from this dataset.")
    if definition.date_column and (
        definition.date_column not in types or not is_datetime64_any_dtype(types[definition.date_column])
    ):
        raise ComparisonError("Choose a date column from this dataset.")
    if definition.date_meaning and not definition.date_column:
        raise ComparisonError("Choose a date column before describing its meaning.")

    used = set()
    for metric in definition.metrics:
        dtype = types.get(metric.column)
        if dtype is None or not is_numeric_dtype(dtype) or is_bool_dtype(dtype):
            raise ComparisonError(f"Choose a numeric column for {metric.name}.")
        for term in (metric.name, *metric.aliases):
            key = normalized(term)
            if not any(character.isalnum() for character in key):
                raise ComparisonError("A metric name or alias needs a letter or number.")
            if key in used or physical.get(key, set()) - {metric.column}:
                raise ComparisonError(f"Use a distinct metric name or alias for {term}.")
            used.add(key)


def _reference(text: str, word: str):
    return re.finditer(r"(?<!\w)" + re.escape(normalized(word)) + r"(?!\w)", text)


def reviewed_metrics(question: str, dataset: dict) -> list[tuple[dict, str]]:
    definition = dataset.get("analysis_definition") or {}
    if not definition.get("metrics"):
        return []
    text = re.split(r"\b(?:by|per|for each|where|from|join|joining)\b", normalized(question), maxsplit=1)[0]
    physical = [(item["name"], match.span()) for item in dataset["columns_json"]
                for match in _reference(text, item["name"])]
    candidates = []
    for metric in definition["metrics"]:
        aliases = sorted((metric["name"], *metric.get("aliases", [])), key=len, reverse=True)
        for alias in aliases:
            if any(not any(left <= match.start() and right >= match.end()
                           and ((left, right) != match.span() or name != metric["column"])
                           for name, (left, right) in physical)
                   for match in _reference(text, alias)):
                candidates.append((metric, alias))
                break
    # More specific reviewed names can contain shorter aliases. Keep both if the user named them separately.
    matches = [(metric, alias, list(_reference(text, alias))) for metric, alias in candidates]
    return [(metric, alias) for metric, alias, occurrences in matches if any(
        not any(other is not metric and longer.start() <= hit.start() and longer.end() >= hit.end()
                and longer.span() != hit.span()
                for other, _, longer_matches in matches for longer in longer_matches)
        for hit in occurrences
    )]


def reviewed_entity(question: str, definition: dict) -> bool:
    entity = definition.get("entity")
    return bool(entity and re.match(
        r"^(?:how many|count(?: the)?) (?:unique |distinct )?" + re.escape(normalized(entity)) + r"(?!\w)",
        normalized(question),
    ))


def apply_definition(text: str, dataset: dict) -> str:
    definition = dataset.get("analysis_definition") or {}
    if not definition:
        return text
    if reviewed_entity(text, definition):
        if match := re.fullmatch(
            r"(?:how many|count(?: the)?) (?:unique |distinct )?" + re.escape(normalized(definition["entity"]))
            + r"(?: (?:are there|did we have|did we make))?(.*)", normalized(text),
        ):
            return f"count unique {definition['entity_id']}{match[1]}"
    metrics = reviewed_metrics(text, dataset)
    if len(metrics) != 1:
        return text
    metric, alias = metrics[0]
    query = normalized(text)
    alias_pattern = r"(?<!\w)" + re.escape(normalized(alias)) + r"(?!\w)"
    if match := re.fullmatch(r"(?:(?:show(?: me)?|what is|what's|give me) (?:the |our )?)?"
                            + alias_pattern + r"(\s+(?:by|per)\s+.+)?", query):
        return f"{metric['operation']} {metric['column']}{match[1] or ''}"
    return re.sub(alias_pattern, lambda _: metric["column"], query, count=1)


def review_plan(question: str, dataset: dict, plan: QueryPlan) -> tuple[dict | None, str | None]:
    definition = dataset.get("analysis_definition") or {}
    if not definition:
        return None, None
    evidence = {"revision": definition["revision"]}
    if definition.get("row_grain"):
        evidence["row_grain"] = definition["row_grain"]
    if reviewed_entity(question, definition):
        if plan.operation != "count_distinct" or plan.measure != definition["entity_id"]:
            return None, f"Count distinct {definition['entity_id']} to count {definition['entity']}."
        evidence["entity"] = definition["entity"]
        evidence["entity_id"] = definition["entity_id"]
    metrics = reviewed_metrics(question, dataset)
    if len(metrics) > 1:
        return None, "This part names several reviewed metrics. Ask for one metric in each part."
    if metrics:
        metric, _ = metrics[0]
        if (plan.operation, plan.measure) != (metric["operation"], metric["column"]):
            return None, (f"{metric['name']} is defined as {metric['operation']} of {metric['column']}. "
                          "If you want a different calculation, name its column.")
        currency = re.search(r"\b(?:in|to)\s+(usd|eur|gbp|inr|cad|aud|jpy)\b", question, re.IGNORECASE)
        if currency and metric.get("unit") and metric["unit"].upper() != currency[1].upper():
            return None, f"{metric['name']} is recorded in {metric['unit']}. Which source should I use for {currency[1].upper()}?"
        evidence["metric"] = metric
    if date := definition.get("date_column"):
        temporal = [item["name"] for item in dataset["columns_json"] if is_datetime64_any_dtype(item["dtype"])]
        if (re.search(r"\b(?:over time|trend|by date)\b", normalized(question))
                and not any(list(_reference(normalized(question), column)) for column in temporal)
                and plan.group != date):
            return None, f"Should I use {date}, the reviewed date for this dataset?"
        if plan.group == date:
            evidence["date_column"] = date
            evidence["date_meaning"] = definition.get("date_meaning")
    return (evidence if len(evidence) > 1 else None), None
