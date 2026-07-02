from fastapi import FastAPI
import joblib
from pydantic import BaseModel
from langdetect import detect
import requests
ar_model = joblib.load(r"models\spam_ar_nb_976.joblib")
en_model = joblib.load(r"models\spam_eng_nb_994.joblib")
labels = ['normal','spam']
app = FastAPI()

class Text(BaseModel):
    text: str

@app.get("/")
async def read_root():
    return {"message": "Spam detection API is running"}

@app.post("/predict")
async def predict_spam(email: Text):
    lang = detect(email.text)
    if lang == 'en':
        prediction = en_model.predict([email.text])
    elif lang == 'ar':
        prediction = ar_model.predict([email.text])
    else:
        return {"error": f"unsupported language detected: {lang}"}
    return {"language": lang, "prediction": labels[prediction[0]]}