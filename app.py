import gradio as gr
import pandas as pd
import joblib
import spaces

model = joblib.load("fraud_model.joblib")
scaler = joblib.load("scaler.joblib")

FEATURE_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

examples_df = pd.read_csv("examples.csv")


def label_for_row(row):
    tag = "Fraud" if row["Class"] == 1 else "Legitimate"
    return f"{tag} — Amount: ${row['Amount']:.2f}"


choices = [label_for_row(row) for _, row in examples_df.iterrows()]


@spaces.GPU(duration=15)
def predict_from_example(choice):
    idx = choices.index(choice)
    row = examples_df.iloc[idx]
    X_row = row[FEATURE_COLUMNS].to_frame().T.astype(float)
    X_row[["Time", "Amount"]] = scaler.transform(X_row[["Time", "Amount"]])
    proba = model.predict_proba(X_row)[0, 1]
    actual = "Fraud" if row["Class"] == 1 else "Legitimate"
    return f"Predicted fraud probability: {proba:.4f}\nActual label: {actual}"


@spaces.GPU(duration=15)
def predict_from_csv(file):
    df_in = pd.read_csv(file.name)
    missing = [c for c in FEATURE_COLUMNS if c not in df_in.columns]
    if missing:
        return pd.DataFrame({"error": [f"Missing columns: {missing}"]})
    df_scaled = df_in.copy()
    df_scaled[["Time", "Amount"]] = scaler.transform(df_scaled[["Time", "Amount"]])
    probas = model.predict_proba(df_scaled[FEATURE_COLUMNS])[:, 1]
    df_in["fraud_probability"] = probas
    return df_in


with gr.Blocks(title="Credit Card Fraud Detector") as demo:
    gr.Markdown(
        "# 💳 Credit Card Fraud Detector\n"
        "XGBoost model trained on the Kaggle credit card fraud dataset "
        "(284,807 transactions, 0.17% fraud), weighted with `scale_pos_weight` "
        "to address the class imbalance. ROC-AUC: 0.97 on held-out test data."
    )

    with gr.Tab("Try a sample transaction"):
        dropdown = gr.Dropdown(choices=choices, label="Pick a transaction from the test set")
        btn = gr.Button("Predict", variant="primary")
        output = gr.Textbox(label="Result", lines=3)
        btn.click(fn=predict_from_example, inputs=dropdown, outputs=output)

    with gr.Tab("Upload your own CSV"):
        gr.Markdown(
            "CSV must have columns: `Time`, `V1`-`V28`, `Amount` "
            "(same format as the Kaggle dataset — no `Class` column needed)."
        )
        file_input = gr.File(label="Upload CSV", file_types=[".csv"])
        csv_btn = gr.Button("Predict", variant="primary")
        csv_output = gr.Dataframe()
        csv_btn.click(fn=predict_from_csv, inputs=file_input, outputs=csv_output)

if __name__ == "__main__":
    demo.launch()
