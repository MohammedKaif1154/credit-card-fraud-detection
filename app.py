
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import shap
import matplotlib.pyplot as plt



PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "fraud_detection_model.joblib"
)


st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)


@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model_bundle = joblib.load(MODEL_PATH)

    model = model_bundle["model"]
    threshold = model_bundle["threshold"]
    feature_names = model_bundle["feature_names"]

    return model, threshold, feature_names


try:
    model, threshold, feature_names = load_model()

except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()

@st.cache_resource
def load_explainer(_model):

    return shap.TreeExplainer(_model)


try:
    explainer = load_explainer(model)

except Exception as error:
    st.error(f"Unable to initialize SHAP explainer: {error}")
    st.stop()


st.title("💳 Credit Card Fraud Detection System")

st.markdown(
    """
    ### Machine Learning Based Fraud Detection

    Detect potentially fraudulent credit card transactions
    using a trained XGBoost classification model.

    Understand individual predictions using SHAP explainability.
    """
)

st.divider()

col1, col2, col3 = st.columns(3)

col1.metric("Algorithm", "XGBoost")

col2.metric(
    "Classification Threshold",
    f"{threshold:.2f}"
)

col3.metric("Input Features", len(feature_names))

st.divider()


def make_predictions(input_data):

    # Maintain original training feature order
    input_data = input_data[feature_names]

    # Calculate fraud probabilities
    probabilities = model.predict_proba(input_data)[:, 1]

    # Apply saved threshold
    predictions = (
        probabilities >= threshold
    ).astype(int)

    return predictions, probabilities


manual_tab, csv_tab = st.tabs(
    [
        "✍️ Manual Prediction",
        "📄 CSV File Prediction"
    ]
)


with manual_tab:

    st.subheader("Enter Transaction Details")

    st.info(
        """
        Enter values for all 30 features.

        V1 to V28 are anonymized PCA-transformed features
        from the original credit card dataset.
        """
    )

    with st.form("manual_prediction_form"):

        input_values = {}

        st.markdown("#### Transaction Information")

        col1, col2 = st.columns(2)

        with col1:

            if "Time" in feature_names:

                input_values["Time"] = st.number_input(
                    "Transaction Time",
                    value=0.0,
                    format="%.6f"
                )

            if "Amount" in feature_names:

                input_values["Amount"] = st.number_input(
                    "Transaction Amount",
                    min_value=0.0,
                    value=0.0,
                    format="%.6f"
                )

        st.markdown("#### PCA Features")

        feature_columns = st.columns(4)

        pca_features = [
            name for name in feature_names
            if name not in ["Time", "Amount"]
        ]

        for index, feature in enumerate(pca_features):

            with feature_columns[index % 4]:

                input_values[feature] = st.number_input(
                    feature,
                    value=0.0,
                    format="%.6f",
                    key=f"manual_{feature}"
                )

        submitted = st.form_submit_button(
            "Predict Transaction",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame(
            [[input_values[name] for name in feature_names]],
            columns=feature_names
        )

        try:

            predictions, probabilities = make_predictions(
                input_df
            )

            fraud_probability = float(probabilities[0])
            prediction = int(predictions[0])

            st.divider()

            st.subheader("Prediction Result")

            col1, col2 = st.columns(2)

            col1.metric(
                "Fraud Probability",
                f"{fraud_probability * 100:.2f}%"
            )

            col2.metric(
                "Classification Threshold",
                f"{threshold * 100:.0f}%"
            )

            st.progress(fraud_probability)

            if prediction == 1:

                st.error(
                    "⚠️ Potential Fraudulent Transaction Detected"
                )

            else:

                st.success(
                    "✅ Transaction Classified as Legitimate"
                )

            st.caption(
                "This is a model prediction, not a definitive "
                "confirmation of fraud."
            )

            st.divider()

            st.subheader(
                "🔍 SHAP Prediction Explanation"
            )

            st.write(
                "Understand which features influenced "
                "the model's prediction."
            )

            with st.spinner(
                "Generating SHAP explanation..."
            ):

                shap_explanation = explainer(input_df)

            shap.plots.waterfall(
                shap_explanation[0],
                max_display=12,
                show=False
            )

            fig = plt.gcf()

            st.pyplot(
                fig,
                clear_figure=True
            )

            plt.close(fig)

            st.caption(
                "Red features push the model output toward fraud. "
                "Blue features push it away from fraud. "
                "These are model contributions, not proof of fraud."
            )

        except Exception as error:

            st.error(
                f"Prediction or SHAP explanation failed: {error}"
            )


with csv_tab:

    st.subheader("Upload Transaction CSV")

    st.info(
        """
        Upload a CSV containing the 30 model input features:
        Time, V1–V28 and Amount.

        The Class column is optional and will not be used
        for prediction.
        """
    )

    uploaded_file = st.file_uploader(
        "Choose a transaction CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            uploaded_df = pd.read_csv(uploaded_file)

            st.write("Uploaded Dataset Preview")

            st.dataframe(
                uploaded_df.head(),
                use_container_width=True
            )

            # Remove target column if supplied
            prediction_df = uploaded_df.drop(
                columns=["Class"],
                errors="ignore"
            )

            # Check required features
            missing_features = [
                feature
                for feature in feature_names
                if feature not in prediction_df.columns
            ]

            if missing_features:

                st.error(
                    "Missing required features: "
                    + ", ".join(missing_features)
                )

            else:

                # Maintain feature order
                prediction_df = prediction_df[feature_names]

                # Convert values to numeric
                prediction_df = prediction_df.apply(
                    pd.to_numeric,
                    errors="coerce"
                )

                if prediction_df.isnull().any().any():

                    st.error(
                        "CSV contains missing or non-numeric "
                        "feature values. Please clean the file."
                    )

                elif prediction_df.empty:

                    st.error(
                        "The uploaded CSV contains no transactions."
                    )

                else:

                    st.success(
                        f"{len(prediction_df)} transactions "
                        "loaded successfully."
                    )

                    if st.button(
                        "Predict All Transactions",
                        use_container_width=True
                    ):

                        predictions, probabilities = make_predictions(
                            prediction_df
                        )

                        results_df = uploaded_df.copy()

                        results_df["Fraud_Probability"] = probabilities

                        results_df["Prediction"] = predictions

                        results_df["Prediction_Label"] = [
                            "Fraud" if value == 1 else "Legitimate"
                            for value in predictions
                        ]

                        st.divider()

                        st.subheader("Prediction Summary")

                        total_transactions = len(results_df)

                        fraud_count = int(predictions.sum())

                        legitimate_count = (
                            total_transactions - fraud_count
                        )

                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "Total Transactions",
                            total_transactions
                        )

                        col2.metric(
                            "Potential Fraud",
                            fraud_count
                        )

                        col3.metric(
                            "Legitimate",
                            legitimate_count
                        )

                        st.subheader("Prediction Results")

                        st.dataframe(
                            results_df,
                            use_container_width=True
                        )

                        # Download results
                        csv_output = results_df.to_csv(
                            index=False
                        ).encode("utf-8")

                        st.download_button(
                            label="📥 Download Prediction Results",
                            data=csv_output,
                            file_name="fraud_predictions.csv",
                            mime="text/csv",
                            use_container_width=True
                        )

        except Exception as error:

            st.error(
                f"Error processing CSV: {error}"
            )

st.divider()

st.markdown(
    """
    <div style="text-align:center;">
        <p><b>Credit Card Fraud Detection System</b></p>
        <p>Powered by Python, XGBoost, SHAP and Streamlit</p>
        <p>Machine Learning Project</p>
    </div>
    """,
    unsafe_allow_html=True
)
