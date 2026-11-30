# Jaffle Shop API -> DuckDB: naive vs. optimized dlt pipeline
# In Colab: !pip install "dlt[duckdb]"  then run this file / paste into cells.

import os
import threading
import time
from datetime import date, timedelta

import dlt
from dlt.sources.helpers.rest_client import RESTClient
from dlt.sources.helpers.rest_client.paginators import HeaderLinkPaginator

BASE_URL = "https://jaffle-shop.scalevector.ai/api/v1"

# Limit orders to 3 months so the comparison runs quickly (same window for both versions).
# Note: the API's end_date is INCLUSIVE, so ranges must not share a boundary day.
ORDERS_START = date(2017, 1, 1)
ORDERS_END = date(2017, 3, 31)


def make_client() -> RESTClient:
    return RESTClient(base_url=BASE_URL, paginator=HeaderLinkPaginator())


# ---------------------------------------------------------------------------
# 1) NAIVE version: one resource per endpoint, yields single rows,
#    small pages, no source grouping, no parallelism, default config
# ---------------------------------------------------------------------------
def naive_resource(endpoint: str):
    @dlt.resource(name=endpoint, write_disposition="replace")
    def _res():
        params = {"page_size": 100}
        if endpoint == "orders":
            params.update(start_date=ORDERS_START.isoformat(), end_date=ORDERS_END.isoformat())
        for page in make_client().paginate(endpoint, params=params):
            for row in page:  # yields row by row -> lots of per-item overhead
                yield row

    return _res


# ---------------------------------------------------------------------------
# 2) OPTIMIZED version
#    - resources grouped into one source
#    - pages yielded as chunks (lists), larger page_size
#    - parallelized=True so resources extract concurrently in a thread pool
#    - orders split into monthly date ranges, fetched in parallel by a transformer
# ---------------------------------------------------------------------------
def month_ranges(start=ORDERS_START, end=ORDERS_END):
    d = start
    while d <= end:
        nxt = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
        last_day = min(nxt - timedelta(days=1), end)  # end_date is inclusive
        yield {"start_date": d.isoformat(), "end_date": last_day.isoformat()}
        d = nxt


@dlt.source
def jaffle_optimized(page_size: int = 1000):
    @dlt.resource(name="customers", write_disposition="replace", parallelized=True)
    def customers():
        for page in make_client().paginate("customers", params={"page_size": page_size}):
            yield page  # whole page = one chunk

    @dlt.resource(name="products", write_disposition="replace", parallelized=True)
    def products():
        for page in make_client().paginate("products", params={"page_size": page_size}):
            yield page

    @dlt.resource(selected=False)
    def order_ranges():
        yield from month_ranges()

    @dlt.transformer(
        data_from=order_ranges, name="orders", write_disposition="replace", parallelized=True
    )
    def orders(date_range):
        print(f"  orders {date_range['start_date']} on {threading.current_thread().name}")
        rows = []
        for page in make_client().paginate("orders", params={**date_range, "page_size": page_size}):
            rows.extend(page)
        yield rows

    return customers, products, orders


# ---------------------------------------------------------------------------
# Timing helper: run extract / normalize / load separately
# ---------------------------------------------------------------------------
def timed_run(pipeline, data) -> dict:
    t = {}
    s = time.perf_counter(); pipeline.extract(data); t["extract"] = time.perf_counter() - s
    s = time.perf_counter(); pipeline.normalize(); t["normalize"] = time.perf_counter() - s
    s = time.perf_counter(); pipeline.load(); t["load"] = time.perf_counter() - s
    t["total"] = sum(t.values())
    return t


def row_counts(pipeline) -> dict:
    return pipeline.last_trace.last_normalize_info.row_counts


def set_naive_config():
    for k in list(os.environ):
        if k.startswith(("EXTRACT__", "NORMALIZE__", "LOAD__", "DATA_WRITER__")):
            del os.environ[k]


def set_optimized_config():
    os.environ["EXTRACT__WORKERS"] = "8"            # threads for parallelized resources
    os.environ["NORMALIZE__WORKERS"] = "3"          # processes for normalize
    os.environ["LOAD__WORKERS"] = "4"               # parallel load jobs
    os.environ["DATA_WRITER__BUFFER_MAX_ITEMS"] = "10000"   # bigger in-memory buffer
    os.environ["DATA_WRITER__FILE_MAX_ITEMS"] = "10000"     # file rotation -> several files to normalize/load in parallel


if __name__ == "__main__":  # needed because NORMALIZE__WORKERS > 1 spawns processes
    endpoints = ["customers", "products", "orders"]

    print("=== NAIVE ===")
    set_naive_config()
    p_naive = dlt.pipeline("jaffle_naive", destination="duckdb", dataset_name="jaffle_naive", dev_mode=True)
    naive_t = timed_run(p_naive, [naive_resource(e)() for e in endpoints])
    naive_rows = row_counts(p_naive)

    print("=== OPTIMIZED ===")
    set_optimized_config()
    p_opt = dlt.pipeline("jaffle_optimized", destination="duckdb", dataset_name="jaffle_opt", dev_mode=True)
    opt_t = timed_run(p_opt, jaffle_optimized())
    opt_rows = row_counts(p_opt)

    print("\nRow counts  naive:", {k: v for k, v in naive_rows.items() if not k.startswith("_dlt")})
    print("Row counts  opt:  ", {k: v for k, v in opt_rows.items() if not k.startswith("_dlt")})
    print(f"\n{'stage':<10}{'naive (s)':>12}{'optimized (s)':>16}{'speedup':>10}")
    for stage in ["extract", "normalize", "load", "total"]:
        print(f"{stage:<10}{naive_t[stage]:>12.1f}{opt_t[stage]:>16.1f}{naive_t[stage] / opt_t[stage]:>9.1f}x")

    print("\nLast trace of optimized run:\n", p_opt.last_trace)
