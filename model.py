from pathlib import Path
import joblib

MODEL_PATH = Path("models/sms_spam_pipeline.joblib")


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. "
            "Run `python train_model.py` first."
        )
    return joblib.load(MODEL_PATH)


def predict_message(model, message: str):
    prediction = str(model.predict([message])[0])
    probabilities = model.predict_proba([message])[0]
    classes = list(model.classes_)
    spam_index = classes.index("spam")
    spam_probability = float(probabilities[spam_index])
    return prediction, spam_probability
