from flask import Flask, render_template, request
from utils.predictor import predict_sentiment

app = Flask(__name__)

@app.route("/", methods=["GET","POST"])
def home():

    prediction = None

    if request.method == "POST":
        text = request.form["text"]
        prediction = predict_sentiment(text)

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)