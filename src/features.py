import pandas as pd

# ponytail: ordinal codes, not one-hot (109 category columns would become thousands).


def fit_preprocessor(X_train, drop_cols):
    keep_cols = [c for c in X_train.columns if c not in drop_cols]
    medians = {}
    cat_categories = {}
    for c in keep_cols:
        if X_train[c].dtype.name == "category" or X_train[c].dtype == object:
            cat_categories[c] = list(X_train[c].astype("category").cat.categories)
        else:
            medians[c] = X_train[c].median()
    return {"keep_cols": keep_cols, "medians": medians, "cat_categories": cat_categories}


def apply_preprocessor(X, artifacts):
    X = X[artifacts["keep_cols"]].copy()
    for c, categories in artifacts["cat_categories"].items():
        # unseen or missing values get code -1
        X[c] = pd.Categorical(X[c], categories=categories).codes.astype(float)
    for c, fill_value in artifacts["medians"].items():
        X[c] = X[c].fillna(fill_value)
    return X
