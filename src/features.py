"""Build listing-time tabular features with a training-only attribute vocabulary."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer


# An explicit list keeps tier, item/store/supplier IDs and any auxiliary scores out.
# cate_code is a categorical leaf identifier; its numerical order has no meaning.
ITEM_FEATURES = (
    "cate_code", "cate_group", "supplier_region", "fulfillment_mode", "price",
    "has_price_ref", "n_attr_rows", "n_attr_types", "is_complete", "score_band",
    "onsale_band", "follow_band", "is_old_shop", "is_fashion_shop", "is_quality_shop",
    "is_potential_shop", "is_mid_price_shop", "shop_level", "shop_main_cate", "supplier_layer",
)
CATEGORICAL = {
    "cate_code", "cate_group", "supplier_region", "fulfillment_mode", "score_band",
    "onsale_band", "follow_band", "shop_level", "shop_main_cate", "supplier_layer",
    "hit_rate_band",
}
SNAPSHOTS = (
    ("shop_hist_monthly.csv", "shop_id", ["cum_sku", "hit_rate_band", "gmv_band"]),
    ("category_trend.csv", "cate_code", ["demand_index", "supply_count"]),
)


def _tokens(text):
    return [token for token in text.split("；") if token]


def fit_schema(train_df):
    """Fit at most 140 binary tokens, each appearing in at least 25 training rows."""
    documents = train_df["attr_vals"].fillna("")
    terms = []
    if len(documents) >= 25:
        vectorizer = CountVectorizer(analyzer=_tokens, min_df=25, max_features=140, binary=True)
        try:
            vectorizer.fit(documents)
        except ValueError as exc:
            # A small or all-empty training batch may have no qualifying attributes.
            if "empty vocabulary" not in str(exc) and "no terms remain" not in str(exc):
                raise
        else:
            terms = vectorizer.get_feature_names_out().tolist()
    return {"item_features": [col for col in ITEM_FEATURES if col in train_df], "terms": terms}


def transform(items_df, data_dir, schema):
    """Join only the snapshot for the item's own listing batch, retaining its input order."""
    data_dir = Path(data_dir)
    item_features = schema["item_features"]
    keys = ["listing_batch", "shop_id", "cate_code"]
    columns = list(dict.fromkeys(item_features + keys))
    data = items_df[columns].copy()
    predictors = list(item_features)
    for filename, entity, fields in SNAPSHOTS:
        snapshot = pd.read_csv(data_dir / filename, usecols=[entity, "batch"] + fields)
        snapshot = snapshot.rename(columns={"batch": "listing_batch"})
        data = data.merge(
            snapshot, how="left", on=[entity, "listing_batch"], sort=False, validate="many_to_one"
        )
        predictors.extend(fields)
    data = data[predictors].copy()
    data.index = items_df.index
    for field in predictors:
        if field in CATEGORICAL:
            data[field] = data[field].astype("string").astype(object).where(data[field].notna(), np.nan)
        else:
            data[field] = pd.to_numeric(data[field], errors="raise")

    terms = schema["terms"]
    if not terms:
        return data
    vectorizer = CountVectorizer(analyzer=_tokens, vocabulary=terms, binary=True, dtype=np.int8)
    matrix = vectorizer.transform(items_df["attr_vals"].fillna(""))
    flags = pd.DataFrame(
        matrix.toarray(), columns=[f"tok_{idx}" for idx in range(len(terms))], index=items_df.index
    )
    return pd.concat([data, flags], axis=1)
