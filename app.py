from flask import Flask, render_template, request, redirect, url_for, send_from_directory, flash
from pathlib import Path
import json
import pickle
from collections import Counter

from sklearn.metrics import accuracy_score, classification_report

from rag_sentence_classifier import (
    extract_zip,
    parse_dataset,
    split_by_paragraph,
    SimpleRAGClassifier
)

app = Flask(__name__)
app.secret_key = "rag_secret_key"

BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
WORK_DIR = BASE_DIR / "work_rag"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = BASE_DIR / "rag_model.pkl"

UPLOAD_DIR.mkdir(exist_ok=True)
WORK_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

trained_model = None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/run", methods=["POST"])
def run_model():
    global trained_model

    if "zip_file" not in request.files:
        flash("No file uploaded")
        return redirect(url_for("index"))

    file = request.files["zip_file"]

    if file.filename == "":
        flash("Please select a ZIP file")
        return redirect(url_for("index"))

    if not file.filename.endswith(".zip"):
        flash("Only ZIP file is allowed")
        return redirect(url_for("index"))

    zip_path = UPLOAD_DIR / file.filename
    file.save(zip_path)

    root = extract_zip(zip_path, WORK_DIR)
    df = parse_dataset(root)

    train_df, test_df = split_by_paragraph(df)

    model = SimpleRAGClassifier()
    model.fit(train_df)

    trained_model = model

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    predictions = model.predict(test_df["sentence"].tolist())

    result_df = test_df.reset_index(drop=True).copy()
    result_df["predicted_label"] = [p["predicted_label"] for p in predictions]
    result_df["confidence"] = [p["confidence"] for p in predictions]
    result_df["supervised_label"] = [p["supervised_label"] for p in predictions]
    result_df["retrieved_context"] = [
        json.dumps(p["retrieved_context"], ensure_ascii=False)
        for p in predictions
    ]

    train_df.to_csv(OUTPUT_DIR / "train_sentences.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "test_sentences.csv", index=False)
    result_df.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    accuracy = accuracy_score(result_df["label"], result_df["predicted_label"])

    report_text = classification_report(
        result_df["label"],
        result_df["predicted_label"],
        zero_division=0
    )

    report_dict = classification_report(
        result_df["label"],
        result_df["predicted_label"],
        zero_division=0,
        output_dict=True
    )

    report_rows = []

    for label, values in report_dict.items():
        if label == "accuracy":
            continue

        report_rows.append({
            "label": label,
            "precision": round(values["precision"], 2),
            "recall": round(values["recall"], 2),
            "f1_score": round(values["f1-score"], 2),
            "support": int(values["support"])
        })

    label_counts = dict(Counter(df["label"]))

    summary = (
        f"Dataset size: {len(df)} labeled sentences across "
        f"{df.paragraph_id.nunique()} paragraphs\n"
        f"Train sentences: {len(train_df)}\n"
        f"Test sentences: {len(test_df)}\n"
        f"Labels: {label_counts}\n\n"
        f"Accuracy: {accuracy:.4f}\n\n"
        f"Classification Report:\n{report_text}"
    )

    with open(OUTPUT_DIR / "evaluation_summary.txt", "w", encoding="utf-8") as f:
        f.write(summary)

    lines = []

    for paragraph_id, group in result_df.groupby("paragraph_id"):
        lines.append(f"Paragraph {paragraph_id}")
        lines.append("-" * 80)

        for _, row in group.iterrows():
            lines.append(f"Sentence: {row['sentence']}")
            lines.append(
                f"Sentence Type: {row['predicted_label']} | "
                f"Confidence: {row['confidence']}"
            )
            lines.append("")

        lines.append("")

    with open(OUTPUT_DIR / "predicted_output_format.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return render_template(
        "result.html",
        total_sentences=len(df),
        total_paragraphs=df.paragraph_id.nunique(),
        train_count=len(train_df),
        test_count=len(test_df),
        accuracy=round(accuracy, 4),
        report_rows=report_rows
    )


@app.route("/predict", methods=["GET", "POST"])
def predict():
    global trained_model

    prediction = None
    sentence = ""

    if request.method == "POST":
        sentence = request.form.get("sentence")

        if trained_model is None:
            if MODEL_PATH.exists():
                with open(MODEL_PATH, "rb") as f:
                    trained_model = pickle.load(f)
            else:
                flash("Please upload dataset and run model first.")
                return redirect(url_for("index"))

        prediction = trained_model.predict_one(sentence)

    return render_template(
        "predict.html",
        sentence=sentence,
        prediction=prediction
    )


@app.route("/download/<filename>")
def download_file(filename):
    return send_from_directory(
        OUTPUT_DIR,
        filename,
        as_attachment=True
    )


if __name__ == "__main__":
    app.run(debug=True)