# SMS Spam Detection and Classification Using Machine Learning

A Python project that classifies SMS messages as **spam** or **ham (genuine)**
using TF-IDF and two machine-learning algorithms: Logistic Regression and
Multinomial Naive Bayes. It exposes a FastAPI `/predict` endpoint and stores
prediction logs in SQLite.

## Project structure

```text
sms_spam_detection_project/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── model.py
│   └── database.py
├── tests/
│   └── test_api.py
├── models/                  # created after training
├── data/                    # downloaded dataset is stored here
├── train_model.py
├── analyze_predictions.py
├── requirements.txt
└── README.md
```

## 1. Requirements

- Python 3.10 or newer
- Internet connection for the first dataset download

## 2. Create and activate a virtual environment

Windows Command Prompt:

```cmd
python -m venv .venv
.venv\Scripts\activate
```

PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

## 4. Download data and train the models

```bash
python train_model.py
```

The script downloads the UCI SMS Spam Collection dataset automatically
on its first run, unless a local `SMSSpamCollection` file or `spam.csv`
is already present. It splits the data into training and test sets,
trains TF-IDF + Logistic Regression and TF-IDF + Multinomial Naive Bayes,
prints precision, recall, F1-score and confusion matrices, and saves the
trained models in the `models/` folder.

Dataset source:
https://archive.ics.uci.edu/dataset/228/sms+spam+collection

## 5. Start the FastAPI server

```bash
uvicorn app.main:app --reload
```

Open the interactive API documentation:

http://127.0.0.1:8000/docs

## 6. Test the `/predict` endpoint

In the Swagger page (`/docs`), open POST `/predict`, click **Try it out**,
and submit:

```json
{
  "message": "Congratulations! You have won a free prize. Call now."
}
```

Example response structure:

```json
{
  "message": "Congratulations! You have won a free prize. Call now.",
  "prediction": "spam",
  "spam_probability": 0.98,
  "saved_record_id": 1
}
```

The exact probability and prediction depend on the trained model.

A genuine-message example:

```json
{
  "message": "Hi, are we meeting at college tomorrow?"
}
```

## 7. View stored prediction logs

Open:

http://127.0.0.1:8000/predictions

The API writes each prediction to `predictions.db` in SQLite.

You can also query the database using SQL:

```sql
SELECT * FROM predictions;
```

Count spam and ham predictions:

```sql
SELECT prediction, COUNT(*)
FROM predictions
GROUP BY prediction;
```

## 8. Analyse stored predictions

After making some API requests, run:

```bash
python analyze_predictions.py
```

It creates:
- `prediction_records_export.csv`
- `prediction_counts.png`

This analysis describes the predictions made by the API. It is not a
ground-truth evaluation; precision, recall and F1-score are calculated
separately during model training using the held-out labelled test set.

## 9. Run unit tests

```bash
pytest -v
```

## Important notes

- The default API model is Logistic Regression. Both trained model pipelines
  are saved so you can compare or switch models.
- TF-IDF is fitted during training and reused during prediction through the
  saved scikit-learn pipeline.
- The 97.7% F1-score sometimes quoted in project descriptions is not guaranteed.
  Your actual score is printed by `train_model.py` and depends on the split,
  preprocessing and model settings. Use your own measured result on your resume.
- This is an educational project. Do not treat model predictions as guaranteed
  or use it as the sole filter for important messages.
