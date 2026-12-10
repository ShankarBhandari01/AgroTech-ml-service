"""Nightly feature precomputation.

Moves the expensive part of a prediction off the request path. Every registered field gets its ERA5
window, Sentinel-2 history, leaf wetness and rainfall climatology computed once here and written to
`field_features`; a prediction then costs a database read plus a model call.

The old shape made three blocking calls to two free public APIs inside every request, one of which
(the 4-year rainfall climatology) took seconds on a cache miss. A single training backfill was
enough to exhaust Open-Meteo's daily quota — at farmer volume that is a daily outage. Batching also
bounds the upstream call rate to something predictable: one pass per field per night, retried
tomorrow if it fails, instead of unbounded fan-out driven by traffic.

Run: `python -m argotech.jobs.precompute` (cron, nightly, single instance)
"""

from __future__ import annotations

import argparse
import asyncio

from argotech.data import backend_schema, store
from argotech.data.db import SessionLocal
from argotech.serving.container import model_manager
from argotech.serving.pipeline import gather_upstream

# Both APIs are free and rate-limited: sequential with a pause, since parallelism caused the 429s.
DELAY_SECONDS = 1.5


# `list_fields` lives in data/backend_schema.py beside the query the prediction endpoint runs.
list_fields = backend_schema.list_fields


async def run(limit: int | None = None, delay: float = DELAY_SECONDS,
              fields: list[dict] | None = None) -> dict:
    """
    `fields`, when given, is used as-is instead of querying `list_fields` — this is what lets
    `POST /precompute/batch` hand in a Kotlin-supplied field list without this job reading the
    backend's schema. The crontab (`python -m argotech.jobs.precompute`, no batch caller) passes
    nothing and keeps querying `list_fields`, unchanged.

    An empty `fields` list (explicit `[]`, or `list_fields` finding nothing) is a no-op that
    reports zero rather than an error.
    """
    db = SessionLocal()
    try:
        if fields is None:
            # `ensure_schema` is single-instance DDL: safe for the one cron process, not for a batch call
            # that several API replicas may run concurrently.
            store.ensure_schema(db)
            fields = list_fields(db, limit)
        print(f"Precomputing features for {len(fields)} fields ...")

        if not fields:
            summary = {"fields": 0, "ok": 0, "degraded": 0, "failed": 0, "pruned": 0,
                       "degraded_rate": None}
            print(f"Done: {summary}")
            return summary

        # The peer reference is fitted and carried in the artifact; standardising against anything else
        # would store skewed `ndvi_z_peer` values.
        _, _, _, bounds, _, peer_ref = model_manager.agronomic_model()

        ok = failed = 0
        degraded = 0     # succeeded, but with no cloud-free Sentinel-2 scene
        for i, f in enumerate(fields, 1):
            try:
                row, ctx = await gather_upstream(f["latitude"], f["longitude"], f["crop"],
                                                 bounds, peer_ref)
                store.write_features(db, f["field_id"], f["latitude"], f["longitude"],
                                     f["crop"], row, ctx)
                ok += 1
                if ctx["index_source"] != "sentinel-2":
                    degraded += 1
            except Exception as e:  # noqa: BLE001 — one bad field must not end the run
                failed += 1
                print(f"  [{i}/{len(fields)}] {f['field_id']}: {e}")
            if i % 50 == 0:
                print(f"  {i}/{len(fields)} — ok {ok}, degraded {degraded}, failed {failed}")
            await asyncio.sleep(delay)

        pruned = store.prune_features(db)
        # `degraded`: share of fields with no canopy signal tonight (so no learned model); alert on it.
        summary = {"fields": len(fields), "ok": ok, "degraded": degraded,
                   "failed": failed, "pruned": pruned,
                   "degraded_rate": round(degraded / ok, 3) if ok else None}
        print(f"Done: {summary}")
        return summary
    finally:
        db.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="process only the first N fields")
    ap.add_argument("--delay", type=float, default=DELAY_SECONDS)
    args = ap.parse_args()
    asyncio.run(run(args.limit, args.delay))


if __name__ == "__main__":
    main()
