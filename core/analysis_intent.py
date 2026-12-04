"""Check grounded intent before a typed plan reaches SQL."""

import re

from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype

from core.dataset_chat import QueryPlan


def normalized(text: str) -> str:
    return re.sub(r"[_-]+", " ", text.casefold())


def mentions(text: str, name: str) -> bool:
    return re.search(r"(?<!\w)" + re.escape(normalized(name)) + r"(?!\w)", text) is not None


def _measure_phrase(question: str) -> str:
    return re.split(r"\b(?:by|per|for each|grouped by|where|from|join|joining)\b", normalized(question), maxsplit=1)[0]


def metric_alternatives(question: str, datasets: list[dict]) -> tuple[str, dict[str, str]] | None:
    measure = _measure_phrase(question)
    measures = sorted({column["name"] for dataset in datasets for column in dataset["columns_json"]
                       if is_numeric_dtype(column["dtype"]) and not is_bool_dtype(column["dtype"])})
    if any(mentions(measure, name) for name in measures) or re.search(r"\b(?:gross|net)\b", measure):
        return None
    variants = {}
    for name in measures:
        match = re.fullmatch(r"(gross|net) (.+)", normalized(name))
        if match and mentions(measure, match[2]):
            variants.setdefault(match[2], {})[match[1]] = name
    return next(((term, names) for term, names in variants.items() if len(names) == 2), None)


def ambiguity(question: str, datasets: list[dict], *, reviewed_metric: bool = False, reviewed_date: bool = False) -> str | None:
    if not reviewed_metric and (choice := metric_alternatives(question, datasets)):
        metric, names = choice
        return f"For {metric}, should I use {names['gross']} or {names['net']}?"

    if not reviewed_date and re.search(r"\b(?:over time|trend|by date)\b", normalized(question)):
        dates = list(dict.fromkeys(column["name"] for dataset in datasets for column in dataset["columns_json"]
                                  if is_datetime64_any_dtype(column["dtype"])))
        if len(dates) > 1 and not any(mentions(normalized(question), name) for name in dates):
            listed = " or ".join(dates[:3])
            return f"Which date should define the trend? For example, {listed}."
    return None


def plan_mismatch(question: str, dataset: dict, plan: QueryPlan, *,
                  lookup: dict | None = None, reviewed_id: bool = False) -> str | None:
    phrase = _measure_phrase(question)
    if plan.operation == "count" and re.search(r"\b(?:unique|distinct|how many (?:orders|customers|users))\b", phrase):
        return "Which ID column identifies a unique record for this count?"
    if plan.operation in {"summary", "preview", "clarify"}:
        return None
    grouping = re.search(r"\b(?:by|per|for each)\s+(.+)", normalized(question))
    if grouping:
        words = grouping[1].split()
        possible = [(item["name"], normalized(item["name"]).split()) for item in (lookup or dataset)["columns_json"]]
        matches = [name for name, alias in possible if words[:len(alias)] == alias]
        if matches:
            named = max(matches, key=len)
            if plan.group != named:
                return f"Should I group this result by {named}? I could not verify the proposed grouping."
    if plan.operation == "count_distinct":
        entity = re.search(r"\b(orders|customers|users)\b", phrase)
        if entity and not reviewed_id:
            singular = entity[1][:-1]
            ids = {item["name"] for item in dataset["columns_json"]
                   if normalized(item["name"]) in {f"{singular} id", f"{singular} number"}}
            if ids and plan.measure not in ids:
                return f"Which ID should I use to count unique {entity[1]}?"
        return None
    if plan.operation == "count":
        return None
    columns = [item["name"] for item in dataset["columns_json"]
               if is_numeric_dtype(item["dtype"]) and not is_bool_dtype(item["dtype"])]
    mentioned = {name for name in columns if mentions(phrase, name)}
    # Prefer the full named measure when it includes a shorter column name.
    specific = {name for name in mentioned if not any(
        other != name and len(other) > len(name) and mentions(normalized(other), name) for other in mentioned
    )}
    if len(specific) == 1 and plan.measure not in specific:
        name = next(iter(specific))
        return f"Did you mean to calculate {name}? I could not match it to the proposed calculation."
    if len(specific) > 1 and re.search(r"\b(?:compare|both|versus|vs)\b", phrase):
        return "I found multiple requested measures. Ask for each measure in a separate part of the question."
    operations = {operation for operation in ("sum", "average", "minimum", "maximum") if mentions(phrase, operation)}
    if len(operations) == 1 and plan.operation not in operations:
        operation = next(iter(operations))
        return f"Did you mean the {operation}? I could not match it to the proposed calculation."
    return None
