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


def _positive_prices(series):
    prices = pd.to_numeric(series, errors="coerce")
    return prices.where(np.isfinite(prices) & prices.gt(0))


def fit_schema(train_df, profile="base", min_df=25, max_terms=140, history_priors=False):
    """Learn the attribute vocabulary and any price references from the training fold."""
    if profile not in {"base", "listing_context"}:
        raise ValueError(f"Unknown feature profile: {profile!r}")
    if any(type(value) is not int or value < 1 for value in (min_df, max_terms)):
        raise ValueError("min_df and max_terms must be positive integers")
    if type(history_priors) is not bool:
        raise ValueError("history_priors must be true or false")
    documents = train_df.get("attr_vals", pd.Series(dtype=str)).fillna("")
    terms = []
    if len(documents) >= min_df:
        vectorizer = CountVectorizer(analyzer=_tokens, min_df=min_df, max_features=max_terms, binary=True)
        try:
            vectorizer.fit(documents)
        except ValueError as exc:
            # A small or all-empty training batch may have no qualifying attributes.
            if "empty vocabulary" not in str(exc) and "no terms remain" not in str(exc):
                raise
        else:
            terms = vectorizer.get_feature_names_out().tolist()
    schema = {
        "profile": profile,
        "item_features": [col for col in ITEM_FEATURES if col in train_df],
        "terms": terms,
    }
    if profile == "listing_context" and "price" in train_df:
        prices = _positive_prices(train_df["price"])
        schema["global_price_median"] = float(prices.median()) if prices.notna().any() else None
        if "cate_code" in train_df:
            summaries = prices.groupby(train_df["cate_code"].astype("string")).agg(["count", "median"])
            # Leaf categories with only a few quotes use the fold-wide reference.
            schema["category_price_medians"] = summaries.loc[summaries["count"] >= 5, "median"].to_dict()
    if profile == "listing_context":
        schema["has_attribute_text"] = "attr_vals" in train_df
    if history_priors:
        from .history import fit_history
        schema["history_priors"] = fit_history(train_df)
    return schema


def _listing_context(data, items, schema):
    if "price" in data:
        prices = _positive_prices(data.pop("price"))
        categories = items["cate_code"].astype("string")
        reference = categories.map(schema.get("category_price_medians", {})).astype(float)
        if schema["global_price_median"] is not None:
            reference = reference.fillna(schema["global_price_median"])
        data["log_price"] = np.log1p(prices)
        data["log_price_vs_category"] = np.log(prices) - np.log(reference)
        if "has_price_ref" not in data:
            data["has_price_ref"] = prices.notna().astype(np.int8)
    for name in ("cum_sku", "supply_count"):
        count = data.pop(name)
        data["log_" + name] = np.log1p(count.where(count >= 0))
    for name in ("n_attr_rows", "n_attr_types"):
        if name in data:
            data[name] = data[name].where(data[name] >= 0)
    if schema["has_attribute_text"]:
        counts = items["attr_vals"].fillna("").map(
            lambda text: len({part.strip() for part in _tokens(text) if part.strip()})
        )
        data["attr_value_count"] = counts.where(counts > 0)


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
    if schema.get("profile", "base") == "listing_context":
        _listing_context(data, items_df, schema)
    if "history_priors" in schema:
        from .history import transform_history
        data = pd.concat([data, transform_history(items_df, schema["history_priors"])], axis=1)

    terms = schema["terms"]
    if not terms:
        return data
    vectorizer = CountVectorizer(analyzer=_tokens, vocabulary=terms, binary=True, dtype=np.int8)
    matrix = vectorizer.transform(items_df["attr_vals"].fillna(""))
    flags = pd.DataFrame(
        matrix.toarray(), columns=[f"tok_{idx}" for idx in range(len(terms))], index=items_df.index
    )
    return pd.concat([data, flags], axis=1)
