def preprocess(df):
    X = df.drop("churn", axis=1)
    y = df["churn"]
    return X, y
