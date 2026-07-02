# Spam Detection Project

This project builds and serves a spam email classifier for both English and Arabic messages. It uses a scikit-learn pipeline with TF-IDF features and a Multinomial Naive Bayes classifier, along with custom preprocessing for each language.

## Overview

- Trains a spam detection model from email datasets
- Supports English and Arabic text preprocessing
- Saves trained models as joblib files
- Exposes predictions through a FastAPI REST API

## Project Structure

- model_training/model.ipynb - training notebook for model development
- model_training/pre_pipline.py - custom preprocessing transformer
- data/ - input email datasets
- models/ - serialized trained models
- main.py - FastAPI application for predictions

## Requirements

Install the required Python packages:

```bash
pip install pandas scikit-learn joblib seaborn matplotlib fastapi pydantic langdetect requests nltk pyarabic
```

The preprocessing module downloads the required NLTK resources on first use.

## Training the Model

Open and run the notebook in model_training/model.ipynb to train the English and Arabic models. The notebook saves the trained models into the models folder.

## Running the API

Start the FastAPI server with:

```bash
uvicorn main:app --reload
```

Then open the API documentation at:

- http://127.0.0.1:8000/docs

### Example Request

```bash
curl -X POST "http://127.0.0.1:8000/predict"   -H "Content-Type: application/json"   -d '{"text": "Hello, this is a regular message."}'
```

## Prediction Behavior

The API detects the language of the input text and sends it to the matching model:

- English text -> English classifier
- Arabic text -> Arabic classifier

The response returns the detected language and a prediction label of either normal or spam.

## Notes

- Make sure the model files exist in the models folder before starting the API
- If you move the project, update file paths if needed
