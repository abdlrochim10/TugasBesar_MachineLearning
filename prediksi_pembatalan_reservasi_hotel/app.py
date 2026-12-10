from flask import Flask, render_template, request
import joblib
import pandas as pd
import os

app = Flask(__name__)
MODEL_FILE = "hotel_cancellation_model.pkl"

OPTIONS = {
    "meal": ["BB", "FB", "HB", "SC", "Undefined"],
    "market_segment": ["Online TA", "Offline TA/TO", "Direct", "Groups", "Corporate", "Complementary", "航空", "Undefined"],
    "deposit_type": ["No Deposit", "Non Refund", "Refundable"],
    "customer_type": ["Transient", "Transient-Party", "Contract", "Group"],
}

def load_artifact():
    if not os.path.exists(MODEL_FILE):
        return None
    return joblib.load(MODEL_FILE)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    form_data = {
        "lead_time": "30",
        "adults": "2",
        "children": "0",
        "meal": "BB",
        "market_segment": "Online TA",
        "deposit_type": "No Deposit",
        "customer_type": "Transient",
        "previous_cancellations": "0",
        "booking_changes": "0",
        "total_of_special_requests": "0",
    }

    if request.method == "POST":
        for key in form_data:
            form_data[key] = request.form.get(key, form_data[key])

        try:
            artifact = load_artifact()
            if artifact is None:
                raise FileNotFoundError(
                    "Model belum tersedia. Jalankan train_model.py terlebih dahulu."
                )

            numeric = [
                "lead_time", "adults", "children", "previous_cancellations",
                "booking_changes", "total_of_special_requests"
            ]
            row = {}
            for key in numeric:
                row[key] = float(form_data[key])
            for key in ["meal", "market_segment", "deposit_type", "customer_type"]:
                row[key] = form_data[key]

            input_df = pd.DataFrame([row], columns=artifact["features"])
            prediction = int(artifact["model"].predict(input_df)[0])
            probability = artifact["model"].predict_proba(input_df)[0]
            cancel_probability = float(probability[1]) * 100

            result = {
                "label": "Berpotensi Dibatalkan" if prediction == 1 else "Tidak Berpotensi Dibatalkan",
                "cancel_probability": round(cancel_probability, 2),
                "is_cancel": prediction
            }
        except Exception as exc:
            error = str(exc)

    return render_template("index.html", result=result, error=error,
                           form_data=form_data, options=OPTIONS)

if __name__ == "__main__":
    app.run(debug=True)
