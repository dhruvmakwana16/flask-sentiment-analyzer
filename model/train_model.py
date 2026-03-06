import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import joblib

data = {
"text":[
"I love this",
"This is amazing",
"I hate this",
"This is bad",
"I feel great",
"This is terrible"
],
"sentiment":[
"positive",
"positive",
"negative",
"negative",
"positive",
"negative"
]
}

df = pd.DataFrame(data)

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["text"])

model = MultinomialNB()
model.fit(X, df["sentiment"])

#joblib.dump((model,vectorizer),"sentiment_model.pkl")
joblib.dump((model, vectorizer), "model/sentiment_model.pkl")


print("Model trained and saved")