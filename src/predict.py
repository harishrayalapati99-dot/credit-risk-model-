import joblib
import pandas as pd
from config import MODEL_PATH

def predict(data):
    model = joblib.load(MODEL_PATH)
    df = pd.DataFrame([data])
    return int(model.predict(df)[0])
