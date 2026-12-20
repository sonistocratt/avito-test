"""Compare buyer intent and forecast demand against the audience-based model."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np

import forecast
import improve
import solve
from solve import DAY, HOUR


MODEL_DAYS = (-12, -9, -8, -5, -3, -1)
DEMAND_DAYS = (-20, -16, -12, -8, -5, -3, -1)
EXTRA = """
    predicted_demand, market_rank, town_rank, last_message_age,
    item_after_message, historical_messages, delayed_fraction, favorite_fraction,
    historical_delay, same_market_messages, same_market_delay, first_to_last,
    touched_after_favorite, favorite_order, dwell_order, choices_after_last_view,
    own_interest_share, personal_favorite_share, demand_relative_to_anchor
"""
FEATURES = improve.ALL + ", " + EXTRA
CONTROL_SCORE = "0.65 * enhanced + 0.25 * previous + 0.1 * base"


def expand(db, cutoff):
    improve.expand(db, cutoff)
    db.execute("""
        CREATE TEMP TABLE demand_only AS
        WITH suggested AS (
            SELECT q.request_id, d.item_id FROM queries q JOIN demand_order d USING (microcat_id, region_id)
            WHERE d.market_rank <= 70
            UNION
            SELECT q.request_id, d.item_id FROM queries q JOIN demand_order d USING (microcat_id, region_id, location_id)
            WHERE d.town_rank <= 45
        )
        SELECT s.* FROM suggested s ANTI JOIN candidate_pool p USING(request_id, item_id)
    """)
    db.execute("INSERT INTO candidate_pool SELECT request_id,item_id,0,0,0 FROM demand_only")


def buyer_intent(db, cutoff):
    # Separate actions before the buyer's first message from later return visits.
    db.execute(f"""
        CREATE TEMP TABLE timelines AS
        WITH events AS (
            SELECT h.*, min(event_time_offset_us) FILTER (WHERE event_type='first_text_message')
                OVER (PARTITION BY user_id, item_id) AS message
            FROM history h SEMI JOIN (SELECT DISTINCT user_id FROM queries) u USING(user_id)
            WHERE event_time_offset_us < {cutoff}
        )
        SELECT user_id,item_id,microcat_id,region_id,min(message) AS message,
            min(event_time_offset_us) FILTER (WHERE event_type='view' AND event_time_offset_us <= message) AS before_message,
            min(event_time_offset_us) FILTER (WHERE event_type='favorite' AND event_time_offset_us <= message) AS saved_before
        FROM events WHERE message IS NOT NULL GROUP BY ALL
    """)
    db.execute(f"""
        CREATE TEMP TABLE habits AS
        SELECT user_id, count(*) AS historical_messages, max(message) AS last_message,
            avg((coalesce(message-before_message,0) > {6*HOUR})::INT) AS delayed_fraction,
            count(saved_before) / count(*) AS favorite_fraction,
            median((message-before_message)/{HOUR}) AS historical_delay
        FROM timelines GROUP BY user_id
    """)
    db.execute(f"""
        CREATE TEMP TABLE market_habits AS
        SELECT user_id, microcat_id, region_id, count(*) AS same_market_messages,
            median((message-before_message)/{HOUR}) AS same_market_delay
        FROM timelines GROUP BY ALL
    """)
    db.execute("""
        CREATE TEMP TABLE relative_interest AS
        SELECT p.user_id,p.item_id,c.microcat_id,c.region_id,
            CASE WHEN p.last_favorite IS NOT NULL THEN row_number() OVER (
                PARTITION BY p.user_id,c.microcat_id,c.region_id ORDER BY p.last_favorite DESC NULLS LAST,p.item_id
            ) END AS favorite_order,
            CASE WHEN b.dwell_total IS NOT NULL THEN row_number() OVER (
                PARTITION BY p.user_id,c.microcat_id,c.region_id ORDER BY b.dwell_total DESC NULLS LAST,p.item_id
            ) END AS dwell_order,
            sum(p.seen_6h) OVER (
                PARTITION BY p.user_id,c.microcat_id,c.region_id ORDER BY p.last_view DESC NULLS LAST,p.item_id
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ) AS choices_after_last_view,
            p.seen_1d / greatest(1,sum(p.seen_1d) OVER market) AS own_interest_share,
            p.favorite_count / greatest(1,sum(p.favorite_count) OVER market) AS personal_favorite_share,
            (p.last_view - p.last_favorite)/3600000000.0 AS touched_after_favorite
        FROM personal p JOIN eligible_catalog c USING(item_id)
        LEFT JOIN browsing b USING(user_id,item_id,microcat_id,region_id)
        WINDOW market AS (PARTITION BY p.user_id,c.microcat_id,c.region_id)
    """)
    db.execute(f"""
        CREATE TEMP TABLE training_rows AS
        SELECT e.*, (n.item_id IS NULL) AS in_control, d.demand_log AS predicted_demand,
            d.market_rank, d.town_rank, ({cutoff}-h.last_message)/{HOUR} AS last_message_age,
            ({cutoff}-h.last_message)/{HOUR} - e.seen_age AS item_after_message,
            h.historical_messages, h.delayed_fraction, h.favorite_fraction, h.historical_delay,
            m.same_market_messages,m.same_market_delay,e.first_personal_age-e.seen_age AS first_to_last,
            ri.touched_after_favorite,ri.favorite_order,ri.dwell_order,ri.choices_after_last_view,
            ri.own_interest_share,ri.personal_favorite_share,d.demand_log-a.demand_log AS demand_relative_to_anchor
        FROM enriched e JOIN queries q USING(request_id)
        LEFT JOIN demand_only n ON n.request_id=e.request_id AND n.item_id=e.item_id
        LEFT JOIN demand_order d ON d.item_id=e.item_id
        LEFT JOIN item_forecast a ON a.item_id=q.anchor_item_id
        LEFT JOIN habits h ON h.user_id=q.user_id
        LEFT JOIN market_habits m ON m.user_id=q.user_id AND m.microcat_id=q.microcat_id AND m.region_id=q.region_id
        LEFT JOIN relative_interest ri ON ri.user_id=q.user_id AND ri.item_id=e.item_id
    """)


def score(db, cache, day, args):
    prior = tuple(d for d in MODEL_DAYS if d < day)
    base_days = {-3: (-8, -5), -1: (-5, -3), 0: (-8, -5, -3, -1)}[day]
    models = [
        improve.fit(args.baseline_cache, base_days, args.threads, "base"),
        improve.fit(args.previous_cache, prior, args.threads, "enriched"),
        improve.fit(args.audience_cache, prior, args.threads, "enriched"),
        improve.fit(cache, prior, args.threads, "intent"),
    ]
    db.execute("""
        CREATE TEMP TABLE assessed(
            request_id VARCHAR,item_id INTEGER,target INTEGER,in_control BOOLEAN,
            base DOUBLE,previous DOUBLE,enhanced DOUBLE,intent DOUBLE)
    """)
    for bucket in range(32):
        frame = db.execute(f"""
            SELECT request_id,item_id,target,in_control,{FEATURES}
            FROM training_rows WHERE hash(request_id)%32=?
        """, [bucket]).fetchdf()
        if frame.empty:
            continue
        features = frame.iloc[:, 4:].to_numpy(dtype=np.float32)
        estimates = frame.iloc[:, :4].copy()
        for name, model in zip(("base", "previous", "enhanced", "intent"), models):
            estimates[name] = model.predict(features[:, :model.n_features_in_],
                                             prediction_type="RawFormulaVal", thread_count=args.threads)
        db.execute("INSERT INTO assessed SELECT * FROM estimates")
    if day:
        db.execute(f"CREATE TEMP TABLE scores AS SELECT request_id,item_id,target,{CONTROL_SCORE} AS score FROM assessed WHERE in_control")
        print("Current audience model:", flush=True)
        reference = solve.validate(db)
        db.execute("DROP TABLE scores")
    db.execute(f"""
        CREATE TEMP TABLE scores AS SELECT request_id,item_id,target,
            0.65 * intent + 0.35 * ({CONTROL_SCORE}) AS score FROM assessed
    """)
    if day:
        print("Demand and buyer intent:", flush=True)
        metric = solve.validate(db)
        (cache / f"validation{day}.txt").write_text(f"{reference} {metric}\n")
    else:
        solve.write_submission(db, args.output, 5_000_000)


def run(args):
    cache = args.cache
    cache.mkdir(parents=True, exist_ok=True)
    args.baseline_cache = args.baseline_cache or cache / "baseline"
    args.previous_cache = args.previous_cache or cache / "previous"
    args.audience_cache = args.audience_cache or cache / "audience"
    for folder in (args.previous_cache, args.audience_cache):
        folder.mkdir(parents=True, exist_ok=True)
    improve.original_splits(args, args.baseline_cache)
    for day in sorted(set(DEMAND_DAYS + MODEL_DAYS + (0,))):
        demand_file = cache / f"demand{day}.npy"
        destinations = {
            "intent": cache / f"intent{day}.npy",
            "previous": args.previous_cache / f"enriched{day}.npy",
            "audience": args.audience_cache / f"enriched{day}.npy",
        }
        need_features = day in MODEL_DAYS and not all(p.is_file() for p in destinations.values())
        need_evaluation = day in (-3, -1, 0) and not (cache / f"validation{day}.txt").exists()
        if not need_features and not need_evaluation and (day not in DEMAND_DAYS or demand_file.exists()):
            continue
        print(f"Cutoff {day}", flush=True)
        with TemporaryDirectory(dir=cache) as tmp, duckdb.connect(config={
            "threads": args.threads, "memory_limit": "4GB", "preserve_insertion_order": False,
            "temp_directory": tmp,
        }) as db:
            for name in ("history","catalog"):
                db.read_parquet(f"{name}.parquet").create_view(name)
            forecast.activity(db, day*DAY)
            if day in DEMAND_DAYS:
                forecast.sample(db, day, demand_file)
            if not (need_features or need_evaluation):
                continue
            past = [cache / f"demand{d}.npy" for d in DEMAND_DAYS if d < day]
            forecast.predict(db, past[-3:], args.threads)
            solve.build_queries(db, day*DAY, args.requests, bool(day), last_active=True)
            solve.build_candidates(db, day*DAY, bool(day), expand)
            improve.enrich(db, day*DAY)
            buyer_intent(db, day*DAY)
            if day:
                for name, destination in destinations.items():
                    if destination.exists():
                        continue
                    cols, eligible = {"intent": (FEATURES, "true"), "audience": (improve.ALL, "in_control"),
                                      "previous": (improve.PREVIOUS, "in_previous")}[name]
                    frame = db.execute(f"""
                        SELECT 1 / sqrt(least(r.total_relevant, 10)) AS weight,target,{cols}
                        FROM training_rows JOIN relevant r USING (request_id)
                        WHERE {eligible} AND (target=1 OR hash(request_id,item_id)%14=0)
                        ORDER BY request_id,item_id
                    """).fetchdf()
                    solve.cache_array(frame.to_numpy(dtype=np.float32), destination)
                    del frame
            if need_evaluation:
                score(db, cache, day, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--baseline-cache", type=Path)
    parser.add_argument("--previous-cache", type=Path)
    parser.add_argument("--audience-cache", type=Path)
    parser.add_argument("--requests", default="requests.parquet")
    parser.add_argument("--output", type=Path, default=Path("answer_demand.csv"))
    run(parser.parse_args())
