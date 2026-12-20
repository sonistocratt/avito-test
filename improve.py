"""Time-split training and paired evaluation against the original classifier."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
from catboost import CatBoostClassifier

import solve
from audience import SIGNALS, add_audiences
from solve import DAY, HOUR


EXTRA = """
    peer_votes, peer_contacts, strongest_peer, num_peers,
    dwell_last, dwell_max, dwell_total, last_view_rank, active_sessions,
    first_personal_age, last_group_gap, last_other_contact_gap,
    user_recent_contacts, user_recent_favorites, category, group_inventory,
    local_inventory, options_seen_6h, group_favorites, group_items,
    item_distinct_buyers, item_recent_buyers, item_views_hour, item_msgs_6h,
    item_distinct_favorites, last_item_contact_age, last_item_favorite_age,
    local_contact_share, local_favorite_share, favored_location,
    item_age_vs_anchor, same_catalog_location, peer_contact_rank
"""
PREVIOUS = solve.FEATURES.strip() + ", " + EXTRA
ALL = PREVIOUS + ", " + ", ".join(SIGNALS)


def expand(db, cutoff):
    db.execute("CREATE TEMP TABLE original AS SELECT request_id, item_id FROM candidate_pool")
    db.execute(f"""
        CREATE TEMP TABLE peer_history AS
        SELECT h.user_id, h.item_id, h.microcat_id, h.region_id,
            max(h.event_time_offset_us) AS ts, count(*)::INTEGER AS visits,
            bool_or(h.event_type = 'first_text_message') AS contact,
            bool_or(h.event_type = 'favorite') AS favorite
        FROM history h SEMI JOIN user_groups USING (microcat_id, region_id)
        WHERE event_time_offset_us >= {cutoff - 14 * DAY} AND event_time_offset_us < {cutoff}
        GROUP BY ALL
    """)
    db.execute(f"""
        CREATE TEMP TABLE peer_seeds AS
        SELECT p.*, (1.0 + p.favorite::INT + p.contact::INT)
            / sqrt(1.0 + ({cutoff} - p.ts) / {DAY})
            / pow(4 + i.views_7d, 0.45) AS strength
        FROM peer_history p SEMI JOIN user_groups USING (user_id, microcat_id, region_id)
        JOIN item_stats i USING (item_id)
        QUALIFY row_number() OVER (
            PARTITION BY user_id, microcat_id, region_id ORDER BY ts DESC, item_id
        ) <= 35
    """)
    db.execute("""
        CREATE TEMP TABLE peer_sizes AS
        SELECT user_id, microcat_id, region_id, count(*) AS size
        FROM peer_history GROUP BY ALL
    """)
    db.execute(f"""
        CREATE TEMP TABLE peers AS
        WITH matched AS (
            SELECT s.user_id, s.microcat_id, s.region_id, p.user_id AS peer,
                sum(s.strength * (1 + p.contact::INT + p.favorite::INT)
                    / sqrt(1 + abs(s.ts - p.ts) / {DAY})) AS overlap,
                count(*) AS matches
            FROM peer_seeds s JOIN peer_history p USING (item_id, microcat_id, region_id)
            WHERE s.user_id <> p.user_id GROUP BY ALL
        )
        SELECT m.*, overlap * sqrt(matches) / sqrt(5 + z.size) AS similarity
        FROM matched m JOIN peer_sizes z ON m.peer = z.user_id
            AND m.microcat_id = z.microcat_id AND m.region_id = z.region_id
        QUALIFY row_number() OVER (
            PARTITION BY m.user_id, m.microcat_id, m.region_id ORDER BY similarity DESC, peer
        ) <= 35
    """)
    db.execute(f"""
        CREATE TEMP TABLE peer_items AS
        WITH voted AS (
            SELECT p.user_id, p.microcat_id, p.region_id, h.item_id,
                sum(p.similarity * (1 + h.contact::INT * 3 + h.favorite::INT)
                    / sqrt(1 + ({cutoff} - h.ts) / {DAY})) AS peer_votes,
                sum(p.similarity * h.contact::INT) AS peer_contacts,
                max(p.similarity) AS strongest_peer, count(*) AS num_peers
            FROM peers p JOIN peer_history h ON h.user_id = p.peer
                AND h.microcat_id = p.microcat_id AND h.region_id = p.region_id
            SEMI JOIN eligible_catalog c USING (item_id)
            WHERE h.ts >= {cutoff - 7 * DAY} GROUP BY ALL
        )
        SELECT *, row_number() OVER (
            PARTITION BY user_id, microcat_id, region_id ORDER BY peer_contacts DESC, peer_votes DESC, item_id
        ) AS peer_contact_rank FROM voted
        QUALIFY peer_contact_rank <= 45 OR row_number() OVER (
            PARTITION BY user_id, microcat_id, region_id ORDER BY peer_votes DESC, item_id
        ) <= 65
    """)
    db.execute("""
        INSERT INTO candidate_pool
        SELECT q.request_id, p.item_id, 0, 0, 0
        FROM queries q JOIN peer_items p USING (user_id, microcat_id, region_id)
        ANTI JOIN original o ON o.request_id = q.request_id AND o.item_id = p.item_id
    """)
    add_audiences(db, cutoff)


def enrich(db, cutoff):
    # Measure dwell only until the next observed action (or the cutoff).
    # Long gaps between sessions should not count as hours spent on a listing.
    db.execute(f"""
        CREATE TEMP TABLE browsing AS
        WITH events AS (
            SELECT h.*, lead(event_time_offset_us, 1, {cutoff}) OVER (
                PARTITION BY user_id ORDER BY event_time_offset_us, event_type, item_id
            ) AS next_ts
            FROM history h SEMI JOIN (SELECT DISTINCT user_id FROM queries) u USING (user_id)
            WHERE event_time_offset_us < {cutoff} AND event_time_offset_us >= {cutoff - 14 * DAY}
        ), views AS (
            SELECT *, least((next_ts - event_time_offset_us) / 1000000.0, 900.0) AS dwell
            FROM events WHERE event_type = 'view'
        ), aggregated AS (
            SELECT user_id, item_id, microcat_id, region_id,
                arg_max(dwell, event_time_offset_us) AS dwell_last, max(dwell) AS dwell_max,
                sum(dwell) AS dwell_total, min(event_time_offset_us) AS first_view,
                max(event_time_offset_us) AS last_view,
                count(DISTINCT event_time_offset_us // {HOUR}) AS active_sessions
            FROM views GROUP BY ALL
        )
        SELECT *, row_number() OVER (
            PARTITION BY user_id, microcat_id, region_id ORDER BY last_view DESC, item_id
        ) AS last_view_rank
        FROM aggregated
    """)
    db.execute(f"""
        CREATE TEMP TABLE profile AS
        SELECT p.user_id, p.microcat_id, p.region_id, max(p.ts) AS last_group,
            max(p.ts) FILTER (WHERE p.contact) AS last_contact_item_activity,
            count_if(p.contact AND p.ts >= {cutoff - DAY}) AS user_recent_contacts,
            count_if(p.favorite AND p.ts >= {cutoff - DAY}) AS user_recent_favorites,
            count_if(p.ts >= {cutoff - 6 * HOUR}) AS options_seen_6h,
            count_if(p.favorite) AS group_favorites, count(*) AS group_items
        FROM peer_history p SEMI JOIN user_groups USING (user_id, microcat_id, region_id)
        GROUP BY ALL
    """)
    db.execute("""
        CREATE TEMP TABLE geography AS
        SELECT p.user_id, p.microcat_id, p.region_id, c.location_id,
            count_if(p.contact) AS contacts, count_if(p.favorite) AS favorites,
            row_number() OVER (
                PARTITION BY p.user_id, p.microcat_id, p.region_id
                ORDER BY sum(p.visits) DESC, max(p.ts) DESC, c.location_id
            ) AS location_rank
        FROM peer_history p SEMI JOIN user_groups USING (user_id, microcat_id, region_id)
        JOIN eligible_catalog c USING (item_id)
        GROUP BY p.user_id, p.microcat_id, p.region_id, c.location_id
    """)
    db.execute(f"""
        CREATE TEMP TABLE demand AS
        SELECT item_id, count(*) AS item_distinct_buyers,
            count_if(ts >= {cutoff - DAY}) AS item_recent_buyers,
            count_if(ts >= {cutoff - HOUR}) AS item_views_hour,
            count_if(contact AND ts >= {cutoff - 6 * HOUR}) AS item_msgs_6h,
            count_if(favorite) AS item_distinct_favorites,
            max(ts) FILTER (WHERE contact) AS last_contact, max(ts) FILTER (WHERE favorite) AS last_fav
        FROM peer_history GROUP BY item_id
    """)
    db.execute("""
        CREATE TEMP TABLE inventory AS
        SELECT microcat_id, region_id, location_id, count(*) AS local_inventory,
            sum(count(*)) OVER (PARTITION BY microcat_id, region_id) AS group_inventory
        FROM eligible_catalog GROUP BY microcat_id, region_id, location_id
    """)
    db.execute(f"""
        CREATE TEMP TABLE enriched AS
        SELECT f.*, (o.item_id IS NOT NULL) AS in_baseline, pi.peer_votes, pi.peer_contacts,
            pi.strongest_peer, pi.num_peers, b.dwell_last, b.dwell_max, b.dwell_total, b.last_view_rank,
            b.active_sessions, ({cutoff} - b.first_view) / {HOUR} AS first_personal_age,
            (pf.last_group - b.last_view) / {HOUR} AS last_group_gap,
            (pf.last_contact_item_activity - b.last_view) / {HOUR} AS last_other_contact_gap,
            pf.user_recent_contacts, pf.user_recent_favorites, q.microcat_id AS category,
            inv.group_inventory, inv.local_inventory, pf.options_seen_6h, pf.group_favorites, pf.group_items,
            d.item_distinct_buyers, d.item_recent_buyers, d.item_views_hour, d.item_msgs_6h,
            d.item_distinct_favorites, ({cutoff} - d.last_contact) / {HOUR} AS last_item_contact_age,
            ({cutoff} - d.last_fav) / {HOUR} AS last_item_favorite_age,
            g.contacts / (1 + f.user_group_contacts) AS local_contact_share,
            g.favorites / (1 + pf.group_favorites) AS local_favorite_share,
            g.location_rank AS favored_location, (ai.first_event - ci.first_event) / {HOUR} AS item_age_vs_anchor,
            (q.region_id = c.location_id)::INT AS same_catalog_location, pi.peer_contact_rank,
            a.audience_score, a.anchor_affinity, a.audience_rank,
            (o.item_id IS NOT NULL OR pi.item_id IS NOT NULL) AS in_previous
        FROM features f JOIN queries q USING (request_id)
        JOIN eligible_catalog c ON c.item_id = f.item_id
        LEFT JOIN original o ON o.request_id = f.request_id AND o.item_id = f.item_id
        LEFT JOIN audiences a ON a.request_id = f.request_id AND a.item_id = f.item_id
        LEFT JOIN peer_items pi ON pi.user_id = q.user_id AND pi.item_id = f.item_id
            AND pi.microcat_id = q.microcat_id AND pi.region_id = q.region_id
        LEFT JOIN browsing b ON b.user_id = q.user_id AND b.item_id = f.item_id
            AND b.microcat_id = q.microcat_id AND b.region_id = q.region_id
        LEFT JOIN profile pf ON pf.user_id = q.user_id AND pf.microcat_id = q.microcat_id AND pf.region_id = q.region_id
        LEFT JOIN geography g ON g.user_id = q.user_id AND g.microcat_id = q.microcat_id
            AND g.region_id = q.region_id AND g.location_id = c.location_id
        LEFT JOIN inventory inv ON inv.microcat_id = q.microcat_id AND inv.region_id = q.region_id
            AND inv.location_id = c.location_id
        LEFT JOIN demand d ON d.item_id = f.item_id
        LEFT JOIN item_stats ai ON ai.item_id = q.anchor_item_id
        LEFT JOIN item_stats ci ON ci.item_id = f.item_id
    """)


def fit(cache, days, threads, prefix):
    split = np.concatenate([np.load(cache / f"{prefix}{day}.npy", mmap_mode="r") for day in days])
    if prefix == "base":
        return solve.fit_model([split], threads)
    model = CatBoostClassifier(iterations=660, depth=7, learning_rate=0.1, random_seed=42,
                               verbose=False, thread_count=threads, allow_writing_files=False)
    # NDCG gives each query one vote regardless of its number of contacts.
    model.fit(split[:, 2:], split[:, 1], sample_weight=split[:, 0])
    return model


def predict(db, models, threads):
    db.execute("CREATE TEMP TABLE scored(request_id VARCHAR, item_id INTEGER, target INT, in_previous BOOLEAN, base DOUBLE, previous DOUBLE, enhanced DOUBLE)")
    for part in range(32):
        frame = db.execute(f"""
            SELECT request_id, item_id, target, in_previous, {ALL}
            FROM enriched WHERE hash(request_id) % 32 = ?
        """, [part]).fetchdf()
        if len(frame):
            x = frame.iloc[:, 4:].to_numpy(dtype=np.float32)
            baseline, previous, enhanced = models
            scores = frame.iloc[:, :4].assign(
                base=baseline.predict(x[:, :baseline.n_features_in_], prediction_type="RawFormulaVal", thread_count=threads),
                previous=previous.predict(x[:, :previous.n_features_in_], prediction_type="RawFormulaVal", thread_count=threads),
                enhanced=enhanced.predict(x, prediction_type="RawFormulaVal", thread_count=threads),
            )
            db.execute("INSERT INTO scored SELECT * FROM scores")


def original_splits(args, cache):
    cache.mkdir(parents=True, exist_ok=True)
    for day in (-8, -5, -3, -1):
        destination = cache / f"base{day}.npy"
        if destination.exists():
            continue
        with TemporaryDirectory(dir=cache) as tmp, duckdb.connect(config={
            "threads": args.threads, "memory_limit": "4GB", "preserve_insertion_order": False,
            "temp_directory": tmp,
        }) as db:
            for table in ("history", "catalog"):
                db.read_parquet(f"{table}.parquet").create_view(table)
            solve.build_queries(db, day * DAY, args.requests, True)
            solve.build_candidates(db, day * DAY, True)
            frame = db.execute(f"""
                SELECT target, {solve.FEATURES} FROM features
                WHERE target = 1 OR hash(request_id,item_id) % 8 = 0
                ORDER BY request_id,item_id
            """).fetchdf()
            solve.cache_array(frame.to_numpy(dtype=np.float32), destination)


def run(args):
    args.cache.mkdir(parents=True, exist_ok=True)
    baseline_cache = args.baseline_cache or args.cache / "baseline"
    original_splits(args, baseline_cache)
    for day in (-12, -9, -8, -5, -3, -1, 0):
        train_days = {-3: (-8, -5), -1: (-5, -3), 0: (-8, -5, -3, -1)}.get(day)
        previous_cache = args.previous_cache or args.cache / "previous"
        previous_cache.mkdir(parents=True, exist_ok=True)
        destinations = {
            "previous": previous_cache / f"enriched{day}.npy",
            "enriched": args.cache / f"enriched{day}.npy",
        }
        if day < -3 and all(path.exists() for path in destinations.values()):
            continue
        if day in (-3, -1) and (args.cache / f"evaluation{day}.txt").exists():
            continue
        with TemporaryDirectory(dir=args.cache) as tmp, duckdb.connect(config={
            "threads": args.threads, "memory_limit": "4GB", "preserve_insertion_order": False,
            "temp_directory": tmp,
        }) as db:
            for table in ("history", "catalog"):
                db.read_parquet(f"{table}.parquet").create_view(table)
            print(f"Building candidates at cutoff {day}", flush=True)
            solve.build_queries(db, day * DAY, args.requests, bool(day), last_active=True)
            solve.build_candidates(db, day * DAY, bool(day), expand)
            enrich(db, day * DAY)
            if day:
                # Persist only sampled training rows; validation always uses the full set.
                for prefix, destination in destinations.items():
                    if destination.exists():
                        continue
                    columns = PREVIOUS if prefix == "previous" else ALL
                    restriction = "in_previous AND" if prefix == "previous" else ""
                    sql = f"""SELECT 1 / sqrt(least(r.total_relevant, 10)) AS weight, target, {columns}
                        FROM enriched JOIN relevant r USING (request_id)
                        WHERE {restriction} (target = 1 OR hash(request_id,item_id) % 14 = 0)"""
                    frame = db.execute(sql + " ORDER BY request_id,item_id").fetchdf()
                    solve.cache_array(frame.to_numpy(dtype=np.float32), destination)
                    del frame
            if train_days:
                print(f"Fitting and scoring cutoff {day}", flush=True)
                prior_days = tuple(d for d in (-12, -9, -8, -5, -3, -1) if d < day)
                models = [fit(baseline_cache, train_days, args.threads, "base"),
                          fit(previous_cache, prior_days, args.threads, "enriched"),
                          fit(args.cache, prior_days, args.threads, "enriched")]
                predict(db, models, args.threads)
                if day:
                    base_query = "SELECT request_id,item_id,target,0.2 * base + 0.8 * previous AS score FROM scored WHERE in_previous"
                    print("Archived version:", flush=True)
                    db.execute("CREATE TEMP TABLE scores AS " + base_query)
                    baseline_metric = solve.validate(db)
                    db.execute("DROP TABLE scores")
                db.execute("""
                    CREATE TEMP TABLE scores AS SELECT request_id,item_id,target,
                        0.65 * enhanced + 0.25 * previous + 0.1 * base AS score FROM scored
                """)
                if day:
                    print("Enhanced classifier:", flush=True)
                    metric = solve.validate(db)
                    (args.cache / f"evaluation{day}.txt").write_text(f"{baseline_metric} {metric}\n")
                else:
                    solve.write_submission(db, args.output, 5_000_000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--baseline-cache", type=Path, help="Original training splits for paired baseline evaluation")
    parser.add_argument("--previous-cache", type=Path, help="Training splits from the archived version")
    parser.add_argument("--requests", default="requests.parquet")
    parser.add_argument("--output", type=Path, default=Path("answer_improved.csv"))
    run(parser.parse_args())
