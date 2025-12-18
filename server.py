from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from ai_models.salary_prediction.utils.models import (
    predict_salary as predict_salary_model,
)
import os

# Configure Flask to use 'views' folder as template directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(BASE_DIR, "views")

app = Flask(__name__, template_folder=TEMPLATE_DIR)
CORS(app)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict_salary", methods=["POST"])
def predict_salary():
    data = request.get_json()
    prediction = float(predict_salary_model(data))

    return jsonify({"prediction": prediction})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7777, debug=True)
