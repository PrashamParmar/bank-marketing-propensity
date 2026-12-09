from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from predict import InvalidRecord, load_model, predict

state = {}


@asynccontextmanager
async def lifespan(app):
    state["model"], state["meta"] = load_model()
    yield
    state.clear()


app = FastAPI(title="Term deposit propensity", lifespan=lifespan)


class Customer(BaseModel):
    age: int = Field(ge=16, le=110)
    job: str
    marital: str
    education: str
    default: str
    housing: str
    loan: str
    contact: str
    month: str
    day_of_week: str
    campaign: int = Field(ge=1)
    pdays: int = Field(ge=0)
    previous: int = Field(ge=0)
    poutcome: str
    emp_var_rate: float = Field(alias="emp.var.rate")
    cons_price_idx: float = Field(alias="cons.price.idx")
    cons_conf_idx: float = Field(alias="cons.conf.idx")
    euribor3m: float
    nr_employed: float = Field(alias="nr.employed")


class Prediction(BaseModel):
    prediction: str
    probability: float
    threshold: float
    unseen_categories: dict[str, str] | None = None


@app.get("/health")
def health():
    meta = state["meta"]
    return {"status": "ok", "model": meta["model"], "threshold": meta["threshold"]}


@app.post("/predict", response_model=Prediction, response_model_exclude_none=True)
def predict_customer(customer: Customer):
    record = customer.model_dump(by_alias=True)
    try:
        return predict(record, state["model"], state["meta"]["threshold"])[0]
    except InvalidRecord as err:
        raise HTTPException(status_code=422, detail=str(err))
