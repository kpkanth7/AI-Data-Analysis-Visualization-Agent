import pytest
from db.postgres import slugify

def test_slugify_basic():
    assert slugify("My Sales Data 2024.csv") == "my_sales_data_2024"
    assert slugify("revenue-report.xlsx") == "revenue_report"

def test_slugify_long_name():
    long = "a" * 100 + ".csv"
    assert len(slugify(long)) <= 63

def test_slugify_edge_cases():
    assert slugify("___.csv") == "dataset"
    assert slugify("123data.csv").startswith("t_")
    result = slugify("a" * 70 + ".csv")
    assert len(result) <= 63
    assert not result.endswith("_")


def test_guest_reservations_are_atomic(postgres_owner, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from db import postgres

    monkeypatch.setattr(postgres, "get_engine", lambda: postgres_owner)
    postgres.ensure_guest_usage_table()
    assert postgres.reserve_guest_query("synthetic", 2)
    assert postgres.reserve_guest_upload("synthetic", 4, 5, 10)

    def contend(operation):
        gate = Barrier(8)

        def attempt(_):
            gate.wait(timeout=5)
            return operation()

        with ThreadPoolExecutor(max_workers=8) as executor:
            return list(executor.map(attempt, range(8)))

    assert sum(contend(lambda: postgres.reserve_guest_query("synthetic", 2))) == 1
    assert sum(contend(lambda: postgres.reserve_guest_upload("synthetic", 6, 5, 10))) == 1
    assert postgres.get_guest_usage("synthetic") == {"queries": 2, "uploads": 2, "upload_bytes": 10}


def test_read_connection_is_read_only_and_bounded(postgres_owner, monkeypatch):
    from sqlalchemy.exc import InternalError
    from db import postgres

    monkeypatch.setattr(postgres, "get_engine", lambda: postgres_owner)
    with postgres_owner.begin() as connection:
        connection.exec_driver_sql("CREATE TABLE synthetic_read_guard (value integer)")
    with postgres.get_read_connection() as connection:
        assert connection.exec_driver_sql("SHOW transaction_read_only").scalar_one() == "on"
        assert connection.exec_driver_sql("SHOW statement_timeout").scalar_one() == "3s"
        assert connection.exec_driver_sql("SHOW search_path").scalar_one() == "pg_catalog"
        with pytest.raises(InternalError) as denied:
            connection.exec_driver_sql("INSERT INTO public.synthetic_read_guard VALUES (1)")
        assert denied.value.orig.pgcode == "25006"


def test_agent_reads_projected_and_filtered_catalog_rows(postgres_owner, monkeypatch):
    import json
    from agent import tools
    from db import postgres

    monkeypatch.setattr(postgres, "get_engine", lambda: postgres_owner)
    monkeypatch.setattr(tools, "_accessible_datasets", lambda: [{
        "slug": "synthetic_sales", "columns_json": [{"name": "Region"}, {"name": "Amount"}],
    }])
    with postgres_owner.begin() as connection:
        connection.exec_driver_sql('CREATE TABLE synthetic_sales ("Region" text, "Amount" integer)')
        connection.exec_driver_sql("INSERT INTO synthetic_sales VALUES (%s, %s), (%s, %s)", ("North", 2, "South", 9))
    request = {"table": "synthetic_sales", "columns": ["Amount"], "equals": {"Region": "North"}}
    assert json.loads(tools.read_dataset.invoke(request)) == {
        "preview": [{"Amount": 2}], "all_rows": [{"Amount": 2}], "truncated": False,
    }
    assert json.loads(tools.read_dataset.invoke({**request, "count_only": True})) == {"total_rows": 1}
    assert json.loads(tools.read_dataset.invoke({"table": "synthetic_sales", "limit": 1}))["truncated"]
