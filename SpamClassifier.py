import streamlit as st
import pandas as pd
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer

st.title("Email Spam or Ham Categorizer!")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, "SpamModel.h5"), "rb") as f:
    model = pickle.load(f)

df = pd.read_csv(os.path.join(BASE_DIR, "spam.csv"), encoding='ISO-8859-1')

num_duplicate_rows = df.duplicated().sum()
columns_to_drop = ['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4']
df.drop(columns_to_drop, axis=1, inplace=True)
df.drop_duplicates(inplace=True)

df.rename(columns={'v1': 'Label', 'v2': 'Content'}, inplace=True)

vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7)
vectorizer.fit(df["Content"])

user_input = st.text_area("Enter your email's text:")

if st.button("Categorize!"):
    if user_input.strip():
        user_input_vector = vectorizer.transform([user_input])
        prediction = model.predict(user_input_vector)[0]

        if prediction.lower() == "spam":
            result = "Spam"
        else:
            result = "Ham"

        st.write(f"Category: {result}")
    else:
        st.write("Please enter some text.")