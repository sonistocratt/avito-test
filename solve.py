import argparse
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import duckdb
import numpy as np
from catboost import CatBoostClassifier, CatBoostRanker, Pool


DAY = 86_400_000_000
HOUR = DAY // 24
TRAIN_DAYS = (-5, -3)
VALIDATION_DAY = -1
FEATURES = """
    same_location, user_location_share, seen_count, favorite_count,
    seen_age, favorite_age, before_anchor, seen_6h, seen_1d, seen_7d,
    views_6h, views_1d, views_7d, views_all, favorites_1d, favorites_7d,
    messages_1d, messages_7d, messages_all, item_age, latest_item_age,
    message_rate, anchor_coview, neighbor_coview, neighbor_support,
    anchor_age, user_group_views, user_group_contacts
"""


def build_queries(db, cutoff, request_file, training, last_active=False):
    if training:
        db.execute(f"""
            CREATE OR REPLACE TEMP TABLE future AS
            SELECT DISTINCT h.user_id, h.item_id, c.microcat_id, c.region_id
            FROM history h
            JOIN catalog c USING (item_id)
            WHERE h.event_type = 'first_text_message'
                AND h.event_time_offset_us >= {cutoff}
                AND h.event_time_offset_us < {cutoff + DAY}
        """)
        db.execute(f"""
            CREATE OR REPLACE TEMP TABLE raw_queries AS
            SELECT h.user_id, h.item_id AS anchor_item_id,
                max(h.event_time_offset_us) AS anchor_view_offset_us
            FROM history h
            SEMI JOIN future f USING (user_id, microcat_id, region_id)
            WHERE h.event_type = 'view'
                AND h.event_time_offset_us >= {cutoff - 6 * HOUR}
                AND h.event_time_offset_us < {cutoff}
            GROUP BY h.user_id, h.item_id
        """)
        if last_active:
            # Public requests use the latest viewed catalog item per user,
            # catalog microcategory and catalog region in the six-hour window.
            db.execute(f"""
                CREATE OR REPLACE TEMP TABLE raw_queries AS
                SELECT h.user_id, h.item_id AS anchor_item_id,
                    max(h.event_time_offset_us) AS anchor_view_offset_us
                FROM history h JOIN catalog c USING (item_id)
                SEMI JOIN future f ON f.user_id = h.user_id
                    AND f.microcat_id = c.microcat_id AND f.region_id = c.region_id
                WHERE h.event_type = 'view'
                    AND h.event_time_offset_us >= {cutoff - 6 * HOUR}
                    AND h.event_time_offset_us < {cutoff}
                GROUP BY h.user_id, h.item_id, c.microcat_id, c.region_id
                QUALIFY row_number() OVER (
                    PARTITION BY h.user_id, c.microcat_id, c.region_id
                    ORDER BY anchor_view_offset_us DESC, h.item_id
                ) = 1
            """)
        request_id = "concat('r_', r.user_id, '_', r.anchor_item_id)"
    else:
        db.execute("CREATE OR REPLACE TEMP TABLE raw_queries AS FROM read_parquet(?)", [request_file])
        request_id = "r.request_id"

    # Inactive anchors can still be resolved from their view in history.
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE anchor_history AS
        SELECT h.item_id,
            arg_max(h.microcat_id, (h.event_time_offset_us, h.microcat_id)) AS microcat_id,
            arg_max(h.region_id, (h.event_time_offset_us, h.region_id)) AS region_id,
            arg_max(h.location_id, (h.event_time_offset_us, h.location_id)) AS location_id
        FROM history h
        SEMI JOIN (
            SELECT r.anchor_item_id FROM raw_queries r
            ANTI JOIN catalog c ON c.item_id = r.anchor_item_id
        ) missing ON missing.anchor_item_id = h.item_id
        WHERE h.event_time_offset_us < {cutoff}
        GROUP BY h.item_id
    """)
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE queries AS
        SELECT {request_id} AS request_id, r.user_id, r.anchor_item_id,
            r.anchor_view_offset_us,
            coalesce(c.microcat_id, h.microcat_id) AS microcat_id,
            coalesce(c.region_id, h.region_id) AS region_id,
            coalesce(c.location_id, h.location_id) AS location_id
        FROM raw_queries r
        LEFT JOIN catalog c ON c.item_id = r.anchor_item_id
        LEFT JOIN anchor_history h ON h.item_id = r.anchor_item_id
    """)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE user_groups AS
        SELECT DISTINCT user_id, microcat_id, region_id FROM queries
    """)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE eligible_catalog AS
        SELECT c.* FROM catalog c SEMI JOIN user_groups USING (microcat_id, region_id)
    """)


def collect_history(db, cutoff):
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE personal AS
        SELECT user_id, item_id,
            count(*) FILTER (WHERE event_type = 'view') AS seen_count,
            count(*) FILTER (WHERE event_type = 'favorite') AS favorite_count,
            count(*) FILTER (WHERE event_type = 'first_text_message') AS contact_count,
            max(event_time_offset_us) FILTER (WHERE event_type = 'view') AS last_view,
            max(event_time_offset_us) FILTER (WHERE event_type = 'favorite') AS last_favorite,
            count(*) FILTER (WHERE event_type = 'view' AND event_time_offset_us >= {cutoff - 6 * HOUR}) AS seen_6h,
            count(*) FILTER (WHERE event_type = 'view' AND event_time_offset_us >= {cutoff - DAY}) AS seen_1d,
            count(*) FILTER (WHERE event_type = 'view' AND event_time_offset_us >= {cutoff - 7 * DAY}) AS seen_7d
        FROM history SEMI JOIN (SELECT DISTINCT user_id FROM user_groups) u USING (user_id)
        WHERE event_time_offset_us < {cutoff}
        GROUP BY user_id, item_id
    """)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE user_locations AS
        SELECT p.user_id, c.microcat_id, c.region_id, c.location_id,
            sum(p.seen_7d) AS location_views
        FROM personal p JOIN eligible_catalog c USING (item_id)
        GROUP BY ALL
    """)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE group_activity AS
        SELECT p.user_id, c.microcat_id, c.region_id,
            sum(p.seen_7d) AS group_views, sum(p.contact_count) AS group_contacts
        FROM personal p JOIN eligible_catalog c USING (item_id)
        GROUP BY ALL
    """)
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE item_stats AS
        SELECT item_id,
            count(*) FILTER (WHERE event_type = 'view' AND event_time_offset_us >= {cutoff - 6 * HOUR})::INTEGER AS views_6h,
            count(*) FILTER (WHERE event_type = 'view' AND event_time_offset_us >= {cutoff - DAY})::INTEGER AS views_1d,
            count(*) FILTER (WHERE event_type = 'view' AND event_time_offset_us >= {cutoff - 7 * DAY})::INTEGER AS views_7d,
            count(*) FILTER (WHERE event_type = 'view')::INTEGER AS views_all,
            count(*) FILTER (WHERE event_type = 'favorite' AND event_time_offset_us >= {cutoff - DAY})::INTEGER AS favorites_1d,
            count(*) FILTER (WHERE event_type = 'favorite' AND event_time_offset_us >= {cutoff - 7 * DAY})::INTEGER AS favorites_7d,
            count(*) FILTER (WHERE event_type = 'first_text_message' AND event_time_offset_us >= {cutoff - DAY})::INTEGER AS messages_1d,
            count(*) FILTER (WHERE event_type = 'first_text_message' AND event_time_offset_us >= {cutoff - 7 * DAY})::INTEGER AS messages_7d,
            count(*) FILTER (WHERE event_type = 'first_text_message')::INTEGER AS messages_all,
            min(event_time_offset_us) AS first_event,
            max(event_time_offset_us) AS last_event
        FROM history SEMI JOIN eligible_catalog USING (item_id)
        WHERE event_time_offset_us < {cutoff}
        GROUP BY item_id
    """)


def collect_neighbors(db, cutoff):
    db.execute("""
        CREATE OR REPLACE TEMP TABLE seeds AS
        SELECT request_id, anchor_item_id AS seed, true AS is_anchor FROM queries
        UNION ALL
        SELECT q.request_id, c.item_id, false
        FROM personal p JOIN eligible_catalog c USING (item_id)
        JOIN queries q ON q.user_id = p.user_id
            AND q.microcat_id = c.microcat_id AND q.region_id = c.region_id
        WHERE c.item_id <> q.anchor_item_id
        QUALIFY row_number() OVER (
            PARTITION BY q.request_id
            ORDER BY greatest(p.last_view, p.last_favorite) DESC NULLS LAST, c.item_id
        ) <= 5
    """)
    # Use two-hour blocks and allow pairs across adjacent blocks. Only pairs
    # close in time and in the same category and region contribute.
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE session_items AS
        SELECT item_id, user_id, microcat_id, region_id,
            event_time_offset_us // {2 * HOUR} AS block,
            max(event_time_offset_us) AS ts,
            bool_or(event_type = 'first_text_message') AS contacted
        FROM history
        SEMI JOIN user_groups USING (microcat_id, region_id)
        WHERE event_time_offset_us >= {cutoff - 10 * DAY}
            AND event_time_offset_us < {cutoff}
        GROUP BY item_id, user_id, microcat_id, region_id, block
        QUALIFY row_number() OVER (
            PARTITION BY user_id, microcat_id, region_id, block
            ORDER BY ts DESC, item_id
        ) <= 60
    """)
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE neighbors AS
        WITH seed_events AS (
            SELECT s.*, s.block + delta AS candidate_block
            FROM session_items s SEMI JOIN seeds ON seeds.seed = s.item_id
            CROSS JOIN (VALUES (-1), (0), (1)) blocks(delta)
        ), pairs AS (
            SELECT a.item_id AS seed, b.item_id,
                count(*) + 3 * count_if(b.contacted)
                    + count_if(a.ts >= {cutoff - 2 * DAY}) AS support
            FROM seed_events a
            JOIN session_items b ON a.user_id = b.user_id
                AND a.microcat_id = b.microcat_id AND a.region_id = b.region_id
                AND a.candidate_block = b.block
            SEMI JOIN eligible_catalog c ON c.item_id = b.item_id
            WHERE a.item_id <> b.item_id AND abs(a.ts - b.ts) <= {2 * HOUR}
            GROUP BY a.item_id, b.item_id
        ), scored AS (
            SELECT p.*, support / pow(5 + coalesce(i.views_7d, 0), 0.35) AS similarity
            FROM pairs p LEFT JOIN item_stats i USING (item_id)
        )
        SELECT * FROM scored
        QUALIFY row_number() OVER (
            PARTITION BY seed ORDER BY similarity DESC, item_id
        ) <= 30
    """)
    db.execute("DROP TABLE session_items")


def build_candidates(db, cutoff, training, expand=None):
    collect_history(db, cutoff)
    collect_neighbors(db, cutoff)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE popular AS
        WITH scored AS (
            SELECT c.*, coalesce(
                2 * i.views_6h + i.views_1d + 0.15 * i.views_7d
                + 6 * i.favorites_1d + 3 * i.messages_1d + i.messages_7d, 0
            ) AS popularity
            FROM eligible_catalog c LEFT JOIN item_stats i USING (item_id)
        )
        SELECT *, row_number() OVER regional AS regional_rank,
            row_number() OVER local AS local_rank
        FROM scored
        WINDOW regional AS (
            PARTITION BY microcat_id, region_id ORDER BY popularity DESC, item_id
        ), local AS (
            PARTITION BY microcat_id, region_id, location_id ORDER BY popularity DESC, item_id
        )
        QUALIFY regional_rank <= 85 OR local_rank <= 35
    """)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE candidate_pool AS
        WITH sources AS (
            SELECT q.request_id, p.item_id, 0.0 AS anchor_similarity,
                0.0 AS neighbor_similarity, 0 AS support
            FROM queries q JOIN popular p USING (microcat_id, region_id)
            WHERE p.regional_rank <= 85 OR (p.location_id = q.location_id AND p.local_rank <= 35)
            UNION ALL
            SELECT q.request_id, c.item_id, 0.0, 0.0, 0
            FROM queries q
            JOIN personal p USING (user_id)
            JOIN eligible_catalog c ON c.item_id = p.item_id
                AND c.microcat_id = q.microcat_id AND c.region_id = q.region_id
            WHERE p.contact_count = 0
            UNION ALL
            SELECT s.request_id, n.item_id,
                CASE WHEN s.is_anchor THEN n.similarity ELSE 0.0 END,
                CASE WHEN s.is_anchor THEN 0.0 ELSE n.similarity END, n.support
            FROM seeds s JOIN neighbors n USING (seed)
        )
        SELECT request_id, item_id, max(anchor_similarity) AS anchor_coview,
            max(neighbor_similarity) AS neighbor_coview, max(support) AS neighbor_support
        FROM sources GROUP BY request_id, item_id
    """)
    if expand is not None:
        expand(db, cutoff)
    label_join = ""
    label = "0"
    if training:
        db.execute("""
            CREATE OR REPLACE TEMP TABLE labels AS
            SELECT q.request_id, f.item_id
            FROM queries q JOIN future f USING (user_id, microcat_id, region_id)
            LEFT JOIN personal p ON p.user_id = q.user_id AND p.item_id = f.item_id
            WHERE f.item_id <> q.anchor_item_id AND coalesce(p.contact_count, 0) = 0
        """)
        label_join = """
            JOIN relevant r ON r.request_id = s.request_id
            LEFT JOIN labels l ON l.request_id = s.request_id AND l.item_id = s.item_id
        """
        label = "CAST(l.item_id IS NOT NULL AS INTEGER)"
    else:
        db.execute("CREATE OR REPLACE TEMP TABLE labels (request_id VARCHAR, item_id INTEGER)")
    db.execute("""
        CREATE OR REPLACE TEMP TABLE relevant AS
        SELECT request_id, count(*)::INTEGER AS total_relevant FROM labels GROUP BY request_id
    """)
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE features AS
        SELECT s.request_id, s.item_id, {label} AS target,
            (c.location_id = q.location_id)::INTEGER AS same_location,
            coalesce(ul.location_views, 0) / greatest(ga.group_views, 1) AS user_location_share,
            coalesce(p.seen_count, 0) AS seen_count,
            coalesce(p.favorite_count, 0) AS favorite_count,
            ({cutoff} - p.last_view) / {HOUR} AS seen_age,
            ({cutoff} - p.last_favorite) / {HOUR} AS favorite_age,
            (q.anchor_view_offset_us - p.last_view) / {HOUR} AS before_anchor,
            coalesce(p.seen_6h, 0) AS seen_6h,
            coalesce(p.seen_1d, 0) AS seen_1d,
            coalesce(p.seen_7d, 0) AS seen_7d,
            coalesce(i.views_6h, 0) AS views_6h,
            coalesce(i.views_1d, 0) AS views_1d,
            coalesce(i.views_7d, 0) AS views_7d,
            coalesce(i.views_all, 0) AS views_all,
            coalesce(i.favorites_1d, 0) AS favorites_1d,
            coalesce(i.favorites_7d, 0) AS favorites_7d,
            coalesce(i.messages_1d, 0) AS messages_1d,
            coalesce(i.messages_7d, 0) AS messages_7d,
            coalesce(i.messages_all, 0) AS messages_all,
            ({cutoff} - i.first_event) / {HOUR} AS item_age,
            ({cutoff} - i.last_event) / {HOUR} AS latest_item_age,
            coalesce(i.messages_7d, 0) / (20 + coalesce(i.views_7d, 0)) AS message_rate,
            s.anchor_coview, s.neighbor_coview, s.neighbor_support,
            ({cutoff} - q.anchor_view_offset_us) / {HOUR} AS anchor_age,
            coalesce(ga.group_views, 0) AS user_group_views,
            coalesce(ga.group_contacts, 0) AS user_group_contacts
        FROM candidate_pool s JOIN queries q USING (request_id)
        JOIN eligible_catalog c ON c.item_id = s.item_id
            AND c.microcat_id = q.microcat_id AND c.region_id = q.region_id
        {label_join}
        LEFT JOIN personal p ON p.user_id = q.user_id AND p.item_id = s.item_id
        LEFT JOIN item_stats i ON i.item_id = s.item_id
        LEFT JOIN user_locations ul ON ul.user_id = q.user_id
            AND ul.microcat_id = c.microcat_id AND ul.region_id = c.region_id
            AND ul.location_id = c.location_id
        LEFT JOIN group_activity ga ON ga.user_id = q.user_id
            AND ga.microcat_id = c.microcat_id AND ga.region_id = c.region_id
        WHERE s.item_id <> q.anchor_item_id AND coalesce(p.contact_count, 0) = 0
    """)


def fit_model(training, threads):
    data = np.concatenate(training)
    model = CatBoostClassifier(
        iterations=420, depth=7, learning_rate=0.1, random_seed=42,
        thread_count=threads, verbose=False, allow_writing_files=False,
    )
    model.fit(data[:, 1:], data[:, 0])
    return model


def ranking_sample(db):
    frame = db.execute(f"""
        WITH retrieved_positives AS (
            SELECT DISTINCT request_id FROM features WHERE target = 1
        ), sampled AS (
            SELECT f.*, row_number() OVER hard AS hard_rank,
                row_number() OVER random AS random_rank
            FROM features f SEMI JOIN retrieved_positives USING (request_id)
            WINDOW hard AS (
                PARTITION BY request_id
                ORDER BY (seen_6h > 0) DESC, (favorite_count > 0) DESC,
                    (seen_count > 0) DESC, same_location DESC NULLS LAST,
                    greatest(anchor_coview, neighbor_coview) DESC,
                    (views_6h + favorites_1d * 2 + messages_1d) DESC, item_id
            ), random AS (
                PARTITION BY request_id ORDER BY hash(request_id, item_id), item_id
            )
        )
        SELECT dense_rank() OVER (ORDER BY request_id) AS group_id,
            target, {FEATURES}
        FROM sampled WHERE target = 1 OR hard_rank <= 24 OR random_rank <= 24
        ORDER BY request_id, item_id
    """).fetchdf()
    return frame.to_numpy(dtype=np.float32)


def fit_ranker(training, threads):
    data = np.concatenate(training)
    groups = data[:, 0].astype(np.int32)
    offset = 0
    start = 0
    for split in training:
        end = start + len(split)
        groups[start:end] += offset
        offset = groups[end - 1]
        start = end
    pool = Pool(data[:, 2:], label=data[:, 1], group_id=groups)
    model = CatBoostRanker(
        loss_function="PairLogit", iterations=260, depth=6, learning_rate=0.1,
        random_seed=42, thread_count=threads, verbose=False, allow_writing_files=False,
    )
    model.fit(pool)
    return model


def score(db, model, ranker=None):
    db.execute("""
        CREATE OR REPLACE TEMP TABLE predictions (
            request_id VARCHAR, item_id INTEGER, target INTEGER,
            classifier_score DOUBLE, ranker_score DOUBLE
        )
    """)
    partitions = 16
    for partition in range(partitions):
        frame = db.execute(f"""
            SELECT request_id, item_id, target, {FEATURES}
            FROM features WHERE hash(request_id) % ? = ?
        """, [partitions, partition]).fetchdf()
        if frame.empty:
            continue
        features = frame.iloc[:, 3:].to_numpy(dtype=np.float32)
        scored = frame.iloc[:, :3].assign(
            classifier_score=model.predict(features, prediction_type="RawFormulaVal"),
            ranker_score=ranker.predict(features) if ranker else 0.0,
        )
        db.execute("INSERT INTO predictions SELECT * FROM scored")


def select_scores(db, classifier_weight, ranker_weight):
    db.execute(f"""
        CREATE OR REPLACE TEMP VIEW scores AS
        SELECT request_id, item_id, target,
            classifier_score * {classifier_weight} + ranker_score * {ranker_weight} AS score
        FROM predictions
    """)


def validate(db):
    ndcg, recall, size = db.execute("""
        WITH ranked AS (
            SELECT *, row_number() OVER (
                PARTITION BY request_id ORDER BY score DESC, item_id
            ) AS rank
            FROM scores
        ), hits AS (
            SELECT request_id,
                sum(target / log2(rank + 1)) FILTER (WHERE rank <= 10) AS dcg,
                sum(target) FILTER (WHERE rank <= 100) AS hits_100
            FROM ranked GROUP BY request_id
        ), ideal AS (
            SELECT request_id, total_relevant, sum(1 / log2(rank + 1)) AS idcg
            FROM relevant, range(1, least(total_relevant, 10) + 1) AS positions(rank)
            GROUP BY request_id, total_relevant
        )
        SELECT avg(coalesce(dcg, 0) / idcg),
            avg(coalesce(hits_100, 0) / total_relevant), count(*)
        FROM ideal LEFT JOIN hits USING (request_id)
    """).fetchone()
    print(f"Validation: NDCG@10={ndcg:.5f}; Recall@100={recall:.5f}; queries={size}", flush=True)
    return ndcg


def write_submission(db, output, max_bytes):
    # A heavily contacted group can exhaust the candidate lists even when
    # other eligible catalog entries are still available.
    db.execute("""
        INSERT INTO scores
        WITH incomplete AS (
            SELECT q.request_id, 10 - count(s.item_id) AS missing
            FROM queries q LEFT JOIN scores s USING (request_id)
            GROUP BY q.request_id HAVING count(s.item_id) < 10
        ), fallback AS (
            SELECT q.request_id, c.item_id,
                row_number() OVER (
                    PARTITION BY q.request_id
                    ORDER BY coalesce(i.views_1d, 0) DESC,
                        (c.location_id = q.location_id) DESC NULLS LAST, c.item_id
                ) AS rank
            FROM incomplete m JOIN queries q USING (request_id)
            JOIN eligible_catalog c USING (microcat_id, region_id)
            LEFT JOIN personal p ON p.user_id = q.user_id AND p.item_id = c.item_id
            LEFT JOIN item_stats i ON i.item_id = c.item_id
            ANTI JOIN scores s ON s.request_id = q.request_id AND s.item_id = c.item_id
            WHERE c.item_id <> q.anchor_item_id AND coalesce(p.contact_count, 0) = 0
            QUALIFY rank <= m.missing
        )
        SELECT request_id, item_id, 0, -1000000.0 - rank FROM fallback
    """)
    invalid = db.execute("""
        WITH selected AS (
            SELECT request_id, item_id FROM scores
            QUALIFY row_number() OVER (
                PARTITION BY request_id ORDER BY score DESC, item_id
            ) <= 10
        )
        SELECT count(*)
        FROM selected s JOIN queries q USING (request_id)
        LEFT JOIN catalog c ON c.item_id = s.item_id
        LEFT JOIN personal p ON p.user_id = q.user_id AND p.item_id = s.item_id
        WHERE c.microcat_id IS DISTINCT FROM q.microcat_id
            OR c.region_id IS DISTINCT FROM q.region_id OR c.item_id IS NULL
            OR s.item_id = q.anchor_item_id OR coalesce(p.contact_count, 0) > 0
    """).fetchone()[0]
    if invalid:
        raise ValueError(f"{invalid} invalid recommendations")
    rows = db.execute("""
        WITH ranked AS (
            SELECT request_id, item_id, row_number() OVER (
                PARTITION BY request_id ORDER BY score DESC, item_id
            ) AS rank FROM scores
            QUALIFY rank <= 10
        )
        SELECT q.request_id, coalesce(string_agg(r.item_id::VARCHAR, ' ' ORDER BY rank), '')
        FROM queries q LEFT JOIN ranked r USING (request_id)
        GROUP BY q.request_id ORDER BY q.request_id
    """).fetchall()
    expected = db.execute("SELECT count(*) FROM raw_queries").fetchone()[0]
    if len(rows) != expected or any(len(set(ids.split())) != len(ids.split()) for _, ids in rows):
        raise ValueError("Submission has missing requests or duplicate item IDs")
    temporary_output = output.with_suffix(output.suffix + ".tmp")
    try:
        with temporary_output.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(("request_id", "item_ids"))
            writer.writerows(rows)
        size = temporary_output.stat().st_size
        if max_bytes and size > max_bytes:
            raise ValueError(f"Submission is {size} bytes, above the {max_bytes} byte limit")
        temporary_output.replace(output)
    finally:
        temporary_output.unlink(missing_ok=True)
    counts = np.bincount([len(ids.split()) for _, ids in rows], minlength=11)
    print(f"{output}: {len(rows)} requests, {size} bytes; row counts by list length: {counts.tolist()}", flush=True)


def run(args, temp_dir):
    checkpoint_dir = args.checkpoint_dir
    if checkpoint_dir:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(config={
        "threads": args.threads, "memory_limit": args.memory,
        "temp_directory": temp_dir, "preserve_insertion_order": False,
    }) as db:
        db.read_parquet(str(args.data / "history.parquet")).create_view("history")
        db.read_parquet(str(args.data / "catalog.parquet")).create_view("catalog")
        request_file = str(args.data / args.requests)
        training = []
        rank_training = []
        weights = (1.0, 0.0)
        for day in (*TRAIN_DAYS, VALIDATION_DAY):
            checkpoint = checkpoint_dir / f"split-{day}.npy" if checkpoint_dir else None
            rank_checkpoint = checkpoint_dir / f"rank-{day}.npy" if checkpoint_dir else None
            saved_split = checkpoint and checkpoint.exists()
            saved_rank = rank_checkpoint and rank_checkpoint.exists()
            if not args.optimize_ranking and saved_split:
                print(f"Restoring temporal split at day {day}", flush=True)
                training.append(np.load(checkpoint, mmap_mode="r"))
                continue
            if args.optimize_ranking and day != VALIDATION_DAY and saved_split and saved_rank:
                print(f"Restoring temporal split at day {day}", flush=True)
                training.append(np.load(checkpoint, mmap_mode="r"))
                rank_training.append(np.load(rank_checkpoint, mmap_mode="r"))
                continue
            print(f"Building temporal split at day {day}", flush=True)
            build_queries(db, day * DAY, request_file, training=True)
            build_candidates(db, day * DAY, training=True)
            if day == VALIDATION_DAY:
                ranker = fit_ranker(rank_training, args.threads) if args.optimize_ranking else None
                score(db, fit_model(training, args.threads), ranker)
                best = -1.0
                for candidate in [(1.0, 0.0), (1.0, 0.75), (1.0, 1.5), (0.0, 1.0)] if ranker else [weights]:
                    print(f"Classifier and ranker weights: {candidate}", flush=True)
                    select_scores(db, *candidate)
                    metric = validate(db)
                    if metric > best:
                        weights, best = candidate, metric
                del ranker
            if saved_split:
                split = np.load(checkpoint, mmap_mode="r")
            else:
                frame = db.execute(f"""
                    SELECT target, {FEATURES}
                    FROM features
                    WHERE target = 1 OR hash(request_id, item_id) % 8 = 0
                    ORDER BY request_id, item_id
                """).fetchdf()
                split = cache_array(frame.to_numpy(dtype=np.float32), checkpoint)
                del frame
            training.append(split)
            if args.optimize_ranking:
                ranked = np.load(rank_checkpoint, mmap_mode="r") if saved_rank else cache_array(
                    ranking_sample(db), rank_checkpoint
                )
                rank_training.append(ranked)

        model = fit_model(training, args.threads)
        ranker = fit_ranker(rank_training, args.threads) if weights[1] else None
        del training, rank_training
        print(f"Building recommendations for {args.requests}", flush=True)
        build_queries(db, 0, request_file, training=False)
        build_candidates(db, 0, training=False)
        score(db, model, ranker)
        select_scores(db, *weights)
        db.execute("CREATE OR REPLACE TEMP TABLE submission_scores AS FROM scores")
        db.execute("DROP VIEW scores")
        db.execute("ALTER TABLE submission_scores RENAME TO scores")
        write_submission(db, args.output, args.max_bytes)


def cache_array(data, path):
    if not path:
        return data
    temporary = path.with_suffix(".tmp.npy")
    np.save(temporary, data)
    temporary.replace(path)
    return np.load(path, mmap_mode="r")


def main():
    parser = argparse.ArgumentParser(description="Rank eligible marketplace listings.")
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--requests", default="requests.parquet")
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--max-bytes", type=int, default=5_000_000)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--memory", default="4GB")
    parser.add_argument("--temp-dir", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path, help="Reuse splits from this run's inputs and code")
    parser.add_argument("--optimize-ranking", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="avito-", dir=args.temp_dir) as temp_dir:
        run(args, temp_dir)


if __name__ == "__main__":
    main()
