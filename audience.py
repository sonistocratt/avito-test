"""Retrieve listings with similar audiences inside a category and region."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from solve import DAY


SIGNALS = ["audience_score", "anchor_affinity", "audience_rank"]


def item_vectors(matrix):
    # Randomized SVD of buyer–listing interactions, without a dense
    # listing-by-listing matrix. Fix both the seed and the ordering of IDs.
    rank = min(40, min(matrix.shape) - 1)
    rng = np.random.default_rng(42)
    sketch = rng.standard_normal((matrix.shape[1], rank + 6), dtype=np.float32)
    for _ in range(2):
        buyers = matrix @ sketch
        basis, _ = np.linalg.qr(matrix.T @ buyers, mode="reduced")
        sketch = basis
    projected = matrix @ sketch
    eigenvalues, rotation = np.linalg.eigh(projected.T @ projected)
    basis = sketch @ rotation[:, -rank:]
    basis *= np.maximum(eigenvalues[-rank:], 1e-8) ** 0.125
    norms = np.maximum(np.linalg.norm(basis, axis=1), 1e-8)
    return np.ascontiguousarray(basis / norms[:, None])


def group_scores(events, queries, candidates, cutoff):
    buyers, u = np.unique(events.user_id.to_numpy(), return_inverse=True)
    items, i = np.unique(events.item_id.to_numpy(), return_inverse=True)
    if len(buyers) < 12 or len(items) < 20:
        return []
    age = (cutoff - events.ts.to_numpy()) / DAY
    weight = ((1 + np.log1p(events.visits.to_numpy()) + events.favorite.to_numpy()
               + 2 * events.contact.to_numpy()) / np.sqrt(1 + age)).astype(np.float32)
    row_scale = np.maximum(np.bincount(u, weights=weight), 1) ** -0.5
    col_scale = np.maximum(np.bincount(i, weights=weight), 1) ** -0.42
    matrix = csr_matrix(((weight * row_scale[u] * col_scale[i]).astype(np.float32),
                         (u, i)), shape=(len(buyers), len(items)))
    vectors = item_vectors(matrix)
    # Recent actions represent current intent better than the full two-week
    # profile used to learn item similarity.
    recent = csr_matrix(((weight / (0.25 + age)).astype(np.float32), (u, i)), shape=matrix.shape)
    lookup = pd.Index(items)
    user_lookup = pd.Index(buyers)
    result = []
    for start in range(0, len(queries), 48):
        batch = queries.iloc[start:start + 48]
        buyer = user_lookup.get_indexer(batch.user_id)
        anchor = lookup.get_indexer(batch.anchor_item_id)
        valid = (buyer >= 0) & (anchor >= 0)
        if not valid.any():
            continue
        batch, buyer, anchor = batch[valid], buyer[valid], anchor[valid]
        profile = recent[buyer] @ vectors
        profile /= np.maximum(np.linalg.norm(profile, axis=1, keepdims=True), 1e-8)
        scores = (0.8 * profile + 0.2 * vectors[anchor]) @ vectors.T
        for row, request in enumerate(batch.request_id):
            score = scores[row]
            take = min(64, len(items))
            top = np.argpartition(-score, take - 1)[:take]
            top = top[np.lexsort((items[top], -score[top]))]
            other = lookup.get_indexer(candidates.get(request, ()))
            indices = np.union1d(top, other[other >= 0])
            ranks = np.full(len(indices), np.nan, dtype=np.float32)
            ranks[np.searchsorted(indices, top)] = np.arange(1, take + 1)
            result.append(pd.DataFrame({
                "request_id": request, "item_id": items[indices],
                "audience_score": score[indices],
                "anchor_affinity": vectors[indices] @ vectors[anchor[row]],
                "audience_rank": ranks,
            }))
    return result


def add_audiences(db, cutoff):
    db.execute("""
        CREATE TEMP TABLE audiences (
            request_id VARCHAR, item_id INTEGER, audience_score FLOAT,
            anchor_affinity FLOAT, audience_rank FLOAT
        )
    """)
    db.execute("""
        CREATE TEMP TABLE partitions AS
        SELECT DISTINCT microcat_id, region_id, hash(microcat_id, region_id) % 32 AS bucket
        FROM queries
    """)
    # Process independent markets in buckets so interaction matrices fit in RAM.
    db.execute("""
        CREATE TEMP TABLE active_interactions AS
        SELECT p.*, g.bucket
        FROM peer_history p JOIN partitions g USING (microcat_id, region_id)
        JOIN eligible_catalog c USING (item_id, microcat_id, region_id)
        ORDER BY bucket, microcat_id, region_id
    """)
    db.execute("""
        CREATE TEMP TABLE audience_requests AS
        SELECT q.*, bucket FROM queries q JOIN partitions USING (microcat_id, region_id)
    """)
    db.execute("""
        CREATE TEMP TABLE audience_existing AS
        SELECT p.request_id, p.item_id, q.bucket
        FROM candidate_pool p JOIN audience_requests q USING (request_id)
        ORDER BY bucket
    """)
    keys = ["microcat_id", "region_id"]
    for bucket in range(32):
        queries = db.execute("FROM audience_requests WHERE bucket = ? ORDER BY request_id", [bucket]).fetchdf()
        if queries.empty:
            continue
        history = db.execute("FROM active_interactions WHERE bucket = ? ORDER BY user_id, item_id", [bucket]).fetchdf()
        existing = db.execute("FROM audience_existing WHERE bucket = ?", [bucket]).fetchdf()
        candidates = existing.groupby("request_id").item_id.agg(list).to_dict()
        query_groups = queries.groupby(keys)
        parts = []
        for key, events in history.groupby(keys, sort=False):
            parts.extend(group_scores(events, query_groups.get_group(key), candidates, cutoff))
        if parts:
            records = pd.concat(parts, ignore_index=True)
            db.execute("INSERT INTO audiences SELECT * FROM records")
    db.execute("""
        INSERT INTO candidate_pool
        SELECT a.request_id, a.item_id, 0, 0, 0 FROM audiences a
        ANTI JOIN candidate_pool p USING (request_id, item_id)
        WHERE a.audience_rank IS NOT NULL
    """)
