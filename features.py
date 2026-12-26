import numpy as np
import pandas as pd


def prepare_features(df):
    df = df.copy()

    df["log_wage"] = np.log(df["wage"])

    df["gender"] = df["gender"].map({"male": 0, "female": 1})
    df["union"] = df["union"].map({"no": 0, "yes": 1})

    for col in ["education", "age"]:
        df[col + "_z"] = (df[col] - df[col].mean()) / df[col].std()

    dummies = pd.get_dummies(df["occupation"], prefix="occupation",
                             drop_first=True, dtype=int)
    df = pd.concat([df, dummies], axis=1)

    return df.drop(columns=["wage", "education", "age", "occupation"])