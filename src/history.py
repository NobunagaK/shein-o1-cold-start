"""Forward-only tier priors for listing-time groups."""

import numpy as np
import pandas as pd


TIERS = ("D", "C", "B", "A", "S")
GROUPS = ("fulfillment_mode", "shop_main_cate", "cate_code", "shop_id")
PSEUDOCOUNT = 20
GAIN = np.array([0, 1, 3, 7, 15]) / 15
COST_DIFFERENCE = np.array([-4, -3, 0, 8, 12])


def _batches(items):
    batches = items["listing_batch"].astype("string")
    if not batches.str.fullmatch(r"B[0-9]{2}", na=False).all():
        raise ValueError("Historical priors require a listing batch in B01, B02, ... format")
    return batches


def fit_history(train):
    """Persist only tier counts per batch and group; exclude product identifiers."""
    batches = _batches(train)
    if not train["tier"].isin(TIERS).all():
        raise ValueError("Historical priors require valid training tiers")
    groups = [key for key in GROUPS if key in train]
    by_batch = {}
    for batch, rows in train.groupby(batches, sort=True):
        counts = {"total": rows["tier"].value_counts().reindex(TIERS, fill_value=0).tolist()}
        for key in groups:
            table = pd.crosstab(rows[key].astype("string"), rows["tier"])
            table = table.reindex(columns=TIERS, fill_value=0)
            counts[key] = dict(zip(table.index, table.to_numpy().tolist()))
        by_batch[batch] = counts
    return {"groups": groups, "through_batch": max(by_batch), "by_batch": by_batch}


def transform_history(items, history):
    """Apply smoothed tier distributions computed strictly before each scoring batch."""
    batches = _batches(items)
    groups = history["groups"]
    columns = [f"prior_{key}_{metric}" for key in groups for metric in ("gain", "cost_difference")]
    columns += [f"prior_p_{tier}" for tier in TIERS]
    values = np.empty((len(items), len(columns)), dtype=np.float32)
    total = np.zeros(len(TIERS), dtype=int)
    counts = {key: {} for key in groups}
    by_batch = history["by_batch"]
    pending = iter(sorted(by_batch))
    next_batch = next(pending, None)
    zero = np.zeros(len(TIERS), dtype=int)

    for batch, positions in items.groupby(batches, sort=True).indices.items():
        while next_batch is not None and next_batch < batch:
            earlier = by_batch[next_batch]
            total += earlier["total"]
            for key in groups:
                for entity, delta in earlier[key].items():
                    counts[key][entity] = counts[key].get(entity, zero) + delta
            next_batch = next(pending, None)

        global_prior = (total + PSEUDOCOUNT / len(TIERS)) / (total.sum() + PSEUDOCOUNT)
        prior = np.broadcast_to(global_prior, (len(positions), len(TIERS)))
        rows = items.iloc[positions]
        for i, key in enumerate(groups):
            ids = rows[key].astype("string")
            local = np.asarray([counts[key].get(entity, zero) for entity in ids])
            # Unknown groups inherit the parent distribution, including new shops.
            prior = (local + PSEUDOCOUNT * prior) / (local.sum(axis=1, keepdims=True) + PSEUDOCOUNT)
            values[positions, 2 * i] = prior @ GAIN
            values[positions, 2 * i + 1] = prior @ COST_DIFFERENCE
        values[positions, -len(TIERS):] = prior
    return pd.DataFrame(values, columns=columns, index=items.index)
