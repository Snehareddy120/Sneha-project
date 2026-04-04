from flask import Flask, render_template, request
import pickle
import pandas as pd
import base64
import cv2
import numpy as np

# Load model
model = pickle.load(open("sentiment_model.pkl","rb"))
vectorizer = pickle.load(open("tfidf_vectorizer.pkl","rb"))

app = Flask(__name__)

# =========================
# SKIN DETECTION FUNCTION
# =========================
def detect_skin_from_image(image):

    img = cv2.resize(image, (100,100))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    brightness = np.mean(gray)

    if brightness > 170:
        return "Oily"
    elif brightness < 100:
        return "Dry"
    else:
        return "Normal"


def recommend_product_skin(skin):

    if skin == "Oily":
        return "Oil-free moisturizer"
    elif skin == "Dry":
        return "Hydrating cream"
    else:
        return "Balanced skincare"

# =========================
# ROUTES
# =========================

@app.route("/")
def home():
    return render_template("home.html")


@app.route("/customer")
def customer():
    return render_template("customer.html")


@app.route("/company")
def company():
    return render_template("company.html")


# =========================
# SENTIMENT PREDICTION
# =========================
@app.route("/predict", methods=["POST"])
def predict():

    review = request.form["review"]

    review_vec = vectorizer.transform([review])
    prediction = model.predict(review_vec)[0]

    probs = model.predict_proba(review_vec)[0]
    confidence = round(max(probs)*100,2)

    if prediction == "Positive":
        rating = "⭐⭐⭐⭐⭐"
    elif prediction == "Neutral":
        rating = "⭐⭐⭐"
    else:
        rating = "⭐"

    return render_template(
        "customer.html",
        review=review,
        sentiment=prediction,
        confidence=confidence,
        rating=rating
    )


# =========================
# BATCH PREDICTION
# =========================
@app.route("/batch_predict", methods=["POST"])
def batch_predict():

    file = request.files["file"]
    df = pd.read_csv(file)

    vec = vectorizer.transform(df["review_text"])
    df["Sentiment"] = model.predict(vec)

    results = df[["review_text","Sentiment"]].values.tolist()

    return render_template("company.html", results=results)


# =========================
# SKIN PAGE
# =========================
@app.route("/skin")
def skin_page():
    return render_template("skin.html")


# =========================
# CAMERA CAPTURE
# =========================
@app.route('/capture', methods=['POST'])
def capture():

    data = request.form.get('image')

    if not data or ',' not in data:
        return render_template("skin.html",
                               skin="No Image",
                               product="Click Capture first")

    encoded_data = data.split(',')[1]
    nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    skin = detect_skin_from_image(img)
    product = recommend_product_skin(skin)

    return render_template("skin.html",
                           skin=skin,
                           product=product)


# =========================
# MANUAL SKIN SELECT
# =========================
@app.route("/recommend", methods=["POST"])
def recommend():

    skin_type = request.form["skin"]

    if skin_type == "Oily":
        products = ["Oil-free moisturizer", "Salicylic acid face wash"]
    elif skin_type == "Dry":
        products = ["Hydrating moisturizer", "Hyaluronic acid serum"]
    elif skin_type == "Sensitive":
        products = ["Aloe vera moisturizer", "Gentle cleanser"]
    else:
        products = ["Light moisturizer", "Vitamin C serum"]

    return render_template("skin.html", skin_type=skin_type, products=products)


# =========================
# RUN APP
# =========================
import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)