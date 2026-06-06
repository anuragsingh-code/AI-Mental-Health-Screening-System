from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load model
with open("models/model.pkl", "rb") as f:
    model = pickle.load(f)

# Load vectorizer
with open("models/vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Load label encoder
with open("models/label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        text = request.form["text"]

        text_vectorized = vectorizer.transform([text])

        pred = model.predict(text_vectorized)

        prediction = label_encoder.inverse_transform(pred)[0]

    return render_template("index.html",
                           prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)