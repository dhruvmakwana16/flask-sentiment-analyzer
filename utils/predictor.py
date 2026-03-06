import joblib

model, vectorizer = joblib.load("model/sentiment_model.pkl")

def predict_sentiment(text):

    text_vector = vectorizer.transform([text])
    prediction = model.predict(text_vector)

    return prediction[0]