# Email Spam / Ham Classifier

TF-IDF + Naive Bayes spam classifier with a Streamlit app.

## Setup

Requires Python 3.10 or newer.

```bash
git clone https://github.com/Rsign1279/ml-spam-classifier.git
cd ml-spam-classifier
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
jupyter notebook SpamClassifier.ipynb
streamlit run SpamClassifier.py
```

## Notes

- `SpamModel.h5` is a Python pickle. Only load pickle files you trust.

The saved model was created with scikit-learn 1.6.1, so use that version to load it.

## Files

- `SpamClassifier.ipynb`
- `SpamClassifier.py`
- `SpamModel.h5`
- `spam.csv`
