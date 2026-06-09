from flask import Flask, render_template, request, session, send_file
import pickle
import io
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

app = Flask(__name__)
app.secret_key = "mental_health_project_key"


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
    confidence = None

    if request.method == "POST":

        text = request.form["text"]

        text_vectorized = vectorizer.transform([text])

        pred = model.predict(text_vectorized)

        prediction = label_encoder.inverse_transform(pred)[0]

        probabilities = model.predict_proba(text_vectorized)

        confidence = round(max(probabilities[0]) * 100, 2)

        # Store AI results
        session["prediction"] = prediction
        session["confidence"] = confidence

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence
    )


@app.route("/phq9", methods=["GET", "POST"])
def phq9():

    score = None
    severity = None

    if request.method == "POST":

        score = 0

        for i in range(1, 10):
            score += int(request.form[f"q{i}"])

        if score <= 4:
            severity = "Minimal Depression"

        elif score <= 9:
            severity = "Mild Depression"

        elif score <= 14:
            severity = "Moderate Depression"

        elif score <= 19:
            severity = "Moderately Severe Depression"

        else:
            severity = "Severe Depression"

        # Store PHQ-9 results
        session["phq_score"] = score
        session["severity"] = severity

    return render_template(
        "phq9.html",
        score=score,
        severity=severity
    )


@app.route("/report")
def report():

    prediction = session.get("prediction")
    confidence = session.get("confidence")

    phq_score = session.get("phq_score")
    severity = session.get("severity")

    recommendation = (
        "Consider consulting a mental health professional "
        "if symptoms persist or worsen."
    )

    return render_template(
        "report.html",
        prediction=prediction,
        confidence=confidence,
        phq_score=phq_score,
        severity=severity,
        recommendation=recommendation
    )


@app.route("/download_report")
def download_report():

    buffer = io.BytesIO()

    doc = SimpleDocTemplate(buffer)

    styles = getSampleStyleSheet()

    elements = []

    # Title
    elements.append(
        Paragraph(
            "Mental Health Screening Report",
            styles["Title"]
        )
    )

    elements.append(Spacer(1, 20))

    # AI Results
    elements.append(
        Paragraph(
            f"<b>AI Prediction:</b> {session.get('prediction', 'N/A')}",
            styles["BodyText"]
        )
    )

    elements.append(
        Paragraph(
            f"<b>Confidence:</b> {session.get('confidence', 'N/A')}%",
            styles["BodyText"]
        )
    )

    elements.append(Spacer(1, 20))

    # PHQ-9 Results
    elements.append(
        Paragraph(
            f"<b>PHQ-9 Score:</b> {session.get('phq_score', 'N/A')}",
            styles["BodyText"]
        )
    )

    elements.append(
        Paragraph(
            f"<b>Severity:</b> {session.get('severity', 'N/A')}",
            styles["BodyText"]
        )
    )

    elements.append(Spacer(1, 20))

    # Recommendation
    elements.append(
        Paragraph(
            "<b>Recommendation:</b> Consider consulting a mental health professional if symptoms persist or worsen.",
            styles["BodyText"]
        )
    )

    elements.append(Spacer(1, 20))

    # Disclaimer
    elements.append(
        Paragraph(
            "<b>Disclaimer:</b> This report is intended for educational purposes only and should not replace professional medical advice.",
            styles["BodyText"]
        )
    )

    doc.build(elements)

    buffer.seek(0)

    return send_file(
        buffer,
        as_attachment=True,
        download_name="Mental_Health_Report.pdf",
        mimetype="application/pdf"
    )


if __name__ == "__main__":
    app.run(debug=True)