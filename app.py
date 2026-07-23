# api_app.py
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

MODEL_DIR = "./spam_transformer_combined_final"

app = FastAPI(title="Spam Classifier API")

# Load model and tokenizer once at startup
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

id2label = {0: "ham", 1: "spam"}

class PredictRequest(BaseModel):
    text: str

class PredictResponse(BaseModel):
    text: str
    predicted_label: str
    ham_probability: float
    spam_probability: float


def predict_spam_internal(text: str) -> PredictResponse:
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    # DistilBERT does not use token_type_ids; drop if present
    if "token_type_ids" in inputs:
        inputs.pop("token_type_ids")

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        pred_id = torch.argmax(probs, dim=1).item()

    return PredictResponse(
        text=text,
        predicted_label=id2label[pred_id],
        ham_probability=float(probs[0][0].item()),
        spam_probability=float(probs[0][1].item())
    )


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    return predict_spam_internal(request.text)


if __name__ == "__main__":
    # Run: python api_app.py
    uvicorn.run(app, host="0.0.0.0", port=8002)
