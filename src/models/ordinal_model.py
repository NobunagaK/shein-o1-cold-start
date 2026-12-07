"""Ordinal LightGBM for the listing-time O1 task. Portable inference and training."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer


PARAMS = {
    "objective": "binary", "learning_rate": 0.045, "num_leaves": 15,
    "min_data_in_leaf": 50, "lambda_l2": 3.0, "num_threads": 1,
    "deterministic": True, "force_col_wise": True, "seed": 2026, "verbosity": -1,
}
EXCLUDED = ["item_id", "shop_id", "supplier_id", "listing_batch", "attr_vals",
            "is_similar", "is_kol_shop", "q", "tier"]
TIER = {"D": 0, "C": 1, "B": 2, "A": 3, "S": 4}


def words(value):
    return [word for word in value.split("；") if word]


def snapshots(items, data_dir):
    data_dir = Path(data_dir)
    history = pd.read_csv(data_dir / "shop_hist_monthly.csv").rename(columns={"batch": "listing_batch"})
    trends = pd.read_csv(data_dir / "category_trend.csv").rename(columns={"batch": "listing_batch"})
    frame = items.merge(history, how="left", on=["shop_id", "listing_batch"], validate="many_to_one")
    return frame.merge(trends, how="left", on=["cate_code", "listing_batch"], validate="many_to_one")


def _matrix(frame, attributes):
    base = frame.drop(columns=EXCLUDED, errors="ignore").reset_index(drop=True)
    terms = pd.DataFrame(attributes.toarray(), dtype="int8",
                         columns=["tok_" + str(i) for i in range(attributes.shape[1])])
    return pd.concat([base, terms], axis=1)


def training_features(items, data_dir):
    frame = snapshots(items, data_dir)
    frame["q"] = frame.listing_batch + "/" + frame.shop_main_cate.fillna("ALL")
    frame = frame.sort_values("q", kind="stable").reset_index(drop=True)
    vectorizer = CountVectorizer(analyzer=words, min_df=25, max_features=140, binary=True)
    attributes = vectorizer.fit_transform(frame.attr_vals.fillna(""))
    matrix = _matrix(frame, attributes)
    categories = {}
    for name in matrix.select_dtypes(include=["object", "string"]).columns:
        levels = sorted(matrix[name].dropna().unique())
        categories[name] = levels
        matrix[name] = pd.Categorical(matrix[name], categories=levels)
    schema = {"columns": list(matrix.columns), "tokens": vectorizer.get_feature_names_out().tolist(),
              "categories": categories}
    return matrix, frame.tier.map(TIER).to_numpy(), schema


def inference_features(items, data_dir, schema):
    frame = snapshots(items, data_dir)
    vectorizer = CountVectorizer(analyzer=words, vocabulary=schema["tokens"], binary=True)
    matrix = _matrix(frame, vectorizer.transform(frame.attr_vals.fillna("")))
    for name, levels in schema["categories"].items():
        matrix[name] = pd.Categorical(matrix[name], categories=levels)
    return matrix.loc[:, schema["columns"]]


def fit_boosters(matrix, y, rounds):
    return [lgb.train(dict(PARAMS), lgb.Dataset(matrix, label=(y >= threshold)), num_boost_round=rounds)
            for threshold in range(1, 5)]


def save_model(model_dir, schema, boosters, rounds):
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "features.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
    (model_dir / "manifest.json").write_text(json.dumps({"model":"ordinal_lightgbm", "num_boost_round":rounds},
                                                       indent=2) + "\n", encoding="utf-8")
    for i, booster in enumerate(boosters, 1):
        booster.save_model(str(model_dir / ("threshold_%d.txt" % i)), num_iteration=rounds)


def predict_matrix(item_ids, matrix, boosters, rounds=None):
    qs = [booster.predict(matrix, num_iteration=rounds, num_threads=1) for booster in boosters]
    q = np.sort(np.stack(qs, axis=1), axis=1)[:, ::-1]
    p = np.column_stack([1-q[:, 0], q[:, 0]-q[:, 1], q[:, 1]-q[:, 2], q[:, 2]-q[:, 3], q[:, 3]])
    score = p @ np.array([0, 1, 3, 7, 15]) / 15
    decision = np.where(12*p[:, 4]+8*p[:, 3] >= 3*p[:, 1]+4*p[:, 0], "放行", "驳回")
    return pd.DataFrame(dict(item_id=item_ids, score=score, decision=decision))


def predict_frame(items, data_dir, model_dir):
    model_dir = Path(model_dir)
    schema = json.loads((model_dir / "features.json").read_text(encoding="utf-8"))
    boosters = [lgb.Booster(model_file=str(model_dir / ("threshold_%d.txt" % i))) for i in range(1, 5)]
    return predict_matrix(items.item_id, inference_features(items, data_dir, schema), boosters)


def write_predictions(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
