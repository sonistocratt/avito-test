"""Forecast next-day message volume from listing activity before a cutoff."""
import numpy as np
from catboost import CatBoostRegressor

from solve import DAY, HOUR, cache_array


FEATURES = """
    microcat_id, capital_location, views_hour, views_6h, views_day, views_3d,
    views_week, fav_6h, fav_day, fav_3d, fav_week, msg_6h, msg_day, msg_3d,
    msg_week, last_view_age, last_fav_age, last_msg_age, observed_age,
    acceleration, conversion, favorite_rate
"""


def activity(db, cutoff):
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE activity AS
        WITH counts AS (
            SELECT item_id,
                count_if(event_type='view' AND event_time_offset_us >= {cutoff - HOUR}) AS views_hour,
                count_if(event_type='view' AND event_time_offset_us >= {cutoff - 6 * HOUR}) AS views_6h,
                count_if(event_type='view' AND event_time_offset_us >= {cutoff - DAY}) AS views_day,
                count_if(event_type='view' AND event_time_offset_us >= {cutoff - 3 * DAY}) AS views_3d,
                count_if(event_type='view') AS views_week,
                count_if(event_type='favorite' AND event_time_offset_us >= {cutoff - 6 * HOUR}) AS fav_6h,
                count_if(event_type='favorite' AND event_time_offset_us >= {cutoff - DAY}) AS fav_day,
                count_if(event_type='favorite' AND event_time_offset_us >= {cutoff - 3 * DAY}) AS fav_3d,
                count_if(event_type='favorite') AS fav_week,
                count_if(event_type='first_text_message' AND event_time_offset_us >= {cutoff - 6 * HOUR}) AS msg_6h,
                count_if(event_type='first_text_message' AND event_time_offset_us >= {cutoff - DAY}) AS msg_day,
                count_if(event_type='first_text_message' AND event_time_offset_us >= {cutoff - 3 * DAY}) AS msg_3d,
                count_if(event_type='first_text_message') AS msg_week,
                ({cutoff} - max(event_time_offset_us) FILTER (WHERE event_type='view')) / {HOUR} AS last_view_age,
                ({cutoff} - max(event_time_offset_us) FILTER (WHERE event_type='favorite')) / {HOUR} AS last_fav_age,
                ({cutoff} - max(event_time_offset_us) FILTER (WHERE event_type='first_text_message')) / {HOUR} AS last_msg_age,
                ({cutoff} - min(event_time_offset_us)) / {HOUR} AS observed_age
            FROM history
            WHERE event_time_offset_us >= {cutoff - 7 * DAY} AND event_time_offset_us < {cutoff}
            GROUP BY item_id
        )
        SELECT c.*, x.* EXCLUDE(item_id), (c.location_id=c.region_id)::INTEGER AS capital_location,
            (2 + views_day) / (6 + views_week - views_day) AS acceleration,
            (0.25 + msg_3d) / (8 + views_3d) AS conversion,
            (0.5 + fav_3d) / (8 + views_3d) AS favorite_rate
        FROM counts x JOIN catalog c USING (item_id)
    """)


def sample(db, day, destination):
    if destination.exists():
        return
    labels = db.execute(f"""
        WITH contacts AS (
            SELECT item_id, count(DISTINCT user_id) AS n FROM history
            WHERE event_type = 'first_text_message'
                AND event_time_offset_us >= {day * DAY} AND event_time_offset_us < {(day + 1) * DAY}
            GROUP BY item_id
        )
        SELECT CASE WHEN n IS NULL THEN 18 ELSE 1 END AS weight, least(coalesce(n,0), 30) AS target,
            {FEATURES}
        FROM activity LEFT JOIN contacts USING (item_id)
        WHERE n IS NOT NULL OR hash(item_id, {day}) % 18 = 0 ORDER BY item_id
    """).fetchdf().to_numpy(dtype=np.float32)
    cache_array(labels, destination)


def predict(db, paths, threads):
    data = np.concatenate([np.load(path, mmap_mode="r") for path in paths])
    model = CatBoostRegressor(loss_function="Poisson", iterations=380, depth=6, learning_rate=0.09,
                              thread_count=threads, random_seed=42, verbose=False, allow_writing_files=False)
    model.fit(data[:, 2:], data[:, 1], sample_weight=data[:, 0])
    db.execute("CREATE TEMP TABLE item_forecast(item_id INTEGER, demand_log DOUBLE)")
    for bucket in range(16):
        frame = db.execute(f"SELECT item_id, {FEATURES} FROM activity WHERE hash(item_id) % 16 = ?", [bucket]).fetchdf()
        if not frame.empty:
            estimates = frame.iloc[:, :1].assign(demand_log=model.predict(
                frame.iloc[:, 1:].to_numpy(dtype=np.float32), prediction_type="RawFormulaVal", thread_count=threads
            ))
            db.execute("INSERT INTO item_forecast SELECT * FROM estimates")
    db.execute("""
        CREATE TEMP TABLE demand_order AS
        SELECT c.*, d.demand_log,
            row_number() OVER (PARTITION BY microcat_id, region_id
                ORDER BY demand_log DESC, c.item_id) AS market_rank,
            row_number() OVER (PARTITION BY microcat_id, region_id, location_id
                ORDER BY demand_log DESC, c.item_id) AS town_rank
        FROM item_forecast d JOIN catalog c USING (item_id)
    """)
