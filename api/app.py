from fastapi import FastAPI
from pydantic import BaseModel
import sys, os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from predict import predict

app = FastAPI()

class InputData(BaseModel):
    tenure: float
    monthly_charges: float
    total_charges: float

@app.post("/predict")
def get_prediction(data: InputData):
    result = predict(data.dict())
    return {"churn_prediction": result}
