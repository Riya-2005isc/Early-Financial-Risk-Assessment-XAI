
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Bank Risk Assessment Dashboard",
    page_icon="🏦",
    layout="wide"
)

# =====================================================
# 2. LOAD TRAINED MODEL
# =====================================================

@st.cache_resource
def load_model():
    return joblib.load("Indian_Banks_Final_Risk_Model.joblib")


try:
    bundle = load_model()

    model = bundle["model"]
    feature_columns = bundle["feature_columns"]

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# =====================================================
# 3. HELPER FUNCTIONS
# =====================================================

def normalize_column(column):

    column = str(column).strip().lower()

    column = column.replace("₹", "")
    column = column.replace("rs.", "")
    column = column.replace("inr", "")

    column = re.sub(r"[^a-z0-9]+", "_", column)
    column = re.sub(r"_+", "_", column)

    return column.strip("_")


def colour_risk(value):

    if value == "HIGH RISK":
        return "background-color: #ffcccc; color: #990000; font-weight: bold"

    elif value == "LOW RISK":
        return "background-color: #ccffcc; color: #006600; font-weight: bold"

    return ""


# =====================================================
# 4. DASHBOARD HEADER
# =====================================================

st.title("🏦 Bank Risk Assessment Dashboard")

st.write(
    "An Explainable AI Framework for Early Financial "
    "Risk Assessment of Indian Listed Banks."
)

st.info(
    "This application predicts whether a bank may experience "
    "an increase in Gross NPA in the following financial year. "
    "It does not predict bank failure."
)

st.divider()


# =====================================================
# 5. UPLOAD DATASET
# =====================================================

uploaded_file = st.file_uploader(
    "Upload Bank Financial Dataset",
    type=["csv", "xlsx"]
)


if uploaded_file is not None:

    try:

        # -------------------------------------------------
        # READ CSV OR EXCEL
        # -------------------------------------------------

        if uploaded_file.name.lower().endswith(".csv"):

            data = pd.read_csv(uploaded_file)

        else:

            excel_file = pd.ExcelFile(uploaded_file)

            if "Master_Data_Updated" in excel_file.sheet_names:

                data = pd.read_excel(
                    uploaded_file,
                    sheet_name="Master_Data_Updated"
                )

            else:

                st.error(
                    "Master_Data_Updated worksheet not found."
                )

                st.write(
                    "Available worksheets:",
                    excel_file.sheet_names
                )

                st.stop()

        data.columns = data.columns.astype(str).str.strip()

        st.success("Dataset uploaded successfully!")

        st.subheader("Uploaded Dataset")

        st.dataframe(
            data.head(10),
            use_container_width=True
        )

        st.caption(f"Total uploaded records: {len(data)}")


        # =================================================
        # 6. MATCH MODEL FEATURES
        # =================================================

        normalized_columns = {
            normalize_column(col): col
            for col in data.columns
        }

        matched_columns = {}
        missing_columns = []

        for feature in feature_columns:

            normalized_feature = normalize_column(feature)

            if normalized_feature in normalized_columns:

                matched_columns[feature] = (
                    normalized_columns[normalized_feature]
                )

            else:

                missing_columns.append(feature)

        if missing_columns:

            st.error("Required model features are missing.")

            st.write("Missing features:", missing_columns)

            st.write("Available columns:", list(data.columns))

            st.stop()


        # =================================================
        # 7. PREPARE MODEL INPUT
        # =================================================

        X = pd.DataFrame(index=data.index)

        for feature in feature_columns:

            original_column = matched_columns[feature]

            X[feature] = pd.to_numeric(
                data[original_column],
                errors="coerce"
            )

        # Remove rows where all model features are missing

        valid_mask = ~X.isna().all(axis=1)

        X_valid = X.loc[valid_mask].copy()

        data_valid = data.loc[valid_mask].copy()

        if X_valid.empty:

            st.error("No valid financial records found.")

            st.stop()


        # =================================================
        # 8. ACTUAL DATASET LABELS
        # =================================================

        has_actual_labels = "Risk_Target" in data_valid.columns

        if has_actual_labels:

            actual_labels = pd.to_numeric(
                data_valid["Risk_Target"],
                errors="coerce"
            )

            actual_labels = actual_labels.where(
                actual_labels.isin([0, 1])
            )

        else:

            actual_labels = None


        # =================================================
        # 9. RISK CLASSIFICATION THRESHOLD
        # =================================================

        st.divider()

        st.subheader("⚙️ Risk Classification Settings")

        threshold = st.slider(
            "Select Risk Classification Threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.50,
            step=0.05,
            help=(
                "Records with a predicted class-1 score at or "
                "above this threshold are classified as High Risk."
            )
        )


        # =================================================
        # 10. MODEL PREDICTIONS
        # =================================================

        if not hasattr(model, "predict_proba"):

            st.error(
                "The loaded model does not support predict_proba."
            )

            st.stop()

        probabilities_all = model.predict_proba(X_valid)

        model_classes = list(model.classes_)

        if 1 not in model_classes:

            st.error(
                "The trained model does not contain class 1."
            )

            st.stop()

        class_1_index = model_classes.index(1)

        probabilities = probabilities_all[:, class_1_index]

        predictions = (
            probabilities >= threshold
        ).astype(int)


        # =================================================
        # 11. CREATE RESULTS
        # =================================================

        results = data_valid.copy()

        results["Predicted_Class"] = predictions

        results["Risk_Score_%"] = (
            probabilities * 100
        ).round(2)

        results["Risk_Level"] = np.where(
            predictions == 1,
            "HIGH RISK",
            "LOW RISK"
        )

        results["Assessment"] = np.where(
            predictions == 1,
            "Higher deterioration signal",
            "Lower deterioration signal"
        )

        # Keep actual dataset labels separate

        if has_actual_labels:

            results["Actual_Risk_Level"] = np.where(
                actual_labels == 1,
                "HIGH RISK",
                np.where(
                    actual_labels == 0,
                    "LOW RISK",
                    "UNKNOWN"
                )
            )


        # =================================================
        # 12. DASHBOARD SUMMARY
        # =================================================

        st.divider()

        st.header("📊 Risk Assessment Overview")

        total_records = len(results)

        if "Bank" in results.columns:

            total_banks = results["Bank"].nunique()

        else:

            total_banks = total_records

        predicted_high = int((predictions == 1).sum())

        predicted_low = int((predictions == 0).sum())

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Records",
            total_records
        )

        col2.metric(
            "Banks Represented",
            total_banks
        )

        col3.metric(
            "Predicted High Risk",
            predicted_high
        )

        col4.metric(
            "Predicted Low Risk",
            predicted_low
        )


        # =================================================
        # 13. ACTUAL VS PREDICTED DISTRIBUTION
        # =================================================

        st.divider()

        st.subheader("📈 Actual vs Predicted Risk Distribution")

        if has_actual_labels:

            actual_valid = actual_labels.dropna().astype(int)

            actual_high = int((actual_valid == 1).sum())

            actual_low = int((actual_valid == 0).sum())

            distribution = pd.DataFrame(
                {
                    "Actual Dataset Labels": [
                        actual_high,
                        actual_low
                    ],
                    "Model Predictions": [
                        predicted_high,
                        predicted_low
                    ]
                },
                index=["High Risk", "Low Risk"]
            )

            st.bar_chart(distribution)

            col1, col2 = st.columns(2)

            col1.metric(
                "Actual High Risk Labels",
                actual_high
            )

            col2.metric(
                "Actual Low Risk Labels",
                actual_low
            )

            st.caption(
                "Actual labels come from Risk_Target in the uploaded "
                "dataset. Predictions come from the trained model."
            )

        else:

            prediction_distribution = pd.DataFrame(
                {
                    "Records": [
                        predicted_high,
                        predicted_low
                    ]
                },
                index=["High Risk", "Low Risk"]
            )

            st.bar_chart(prediction_distribution)

            st.info(
                "This dataset does not contain Risk_Target. "
                "Only model predictions are displayed."
            )


        # =================================================
        # 14. MODEL EVALUATION
        # =================================================

        if has_actual_labels:

            evaluation_mask = actual_labels.notna()

            y_true = actual_labels[evaluation_mask].astype(int)

            y_pred = results.loc[
                evaluation_mask,
                "Predicted_Class"
            ]

            if len(y_true) > 0:

                st.divider()

                st.subheader("📋 Model Evaluation")

                col1, col2, col3, col4 = st.columns(4)

                col1.metric(
                    "Accuracy",
                    f"{accuracy_score(y_true, y_pred) * 100:.2f}%"
                )

                col2.metric(
                    "Precision",
                    f"{precision_score(y_true, y_pred, zero_division=0) * 100:.2f}%"
                )

                col3.metric(
                    "Recall",
                    f"{recall_score(y_true, y_pred, zero_division=0) * 100:.2f}%"
                )

                col4.metric(
                    "F1 Score",
                    f"{f1_score(y_true, y_pred, zero_division=0) * 100:.2f}%"
                )

                st.caption(
                    "These metrics compare model predictions with "
                    "the uploaded Risk_Target labels. Synthetic or "
                    "training-derived test data should not be used "
                    "to claim independent model performance."
                )


        # =================================================
        # 15. BANK-WISE RISK SUMMARY
        # =================================================

        st.divider()

        st.subheader("🏦 Bank-wise Risk Assessment")

        if "Bank" in results.columns:

            bank_summary = (
                results.groupby("Bank")
                .agg(
                    Total_Records=("Risk_Level", "count"),

                    High_Risk_Records=(
                        "Predicted_Class",
                        lambda x: int((x == 1).sum())
                    ),

                    Low_Risk_Records=(
                        "Predicted_Class",
                        lambda x: int((x == 0).sum())
                    ),

                    Average_Risk_Score=(
                        "Risk_Score_%",
                        "mean"
                    )
                )
                .reset_index()
            )

            bank_summary["Average_Risk_Score"] = (
                bank_summary["Average_Risk_Score"].round(2)
            )

            st.dataframe(
                bank_summary,
                use_container_width=True
            )


        # =================================================
        # 16. DETAILED RISK RESULTS
        # =================================================

        st.divider()

        st.subheader("🔍 Detailed Risk Assessment")

        styled_results = results.style.map(
            colour_risk,
            subset=["Risk_Level"]
        )

        st.dataframe(
            styled_results,
            use_container_width=True
        )


        # =================================================
        # 17. INDIVIDUAL BANK ANALYSIS
        # =================================================

        st.divider()

        st.subheader("🏦 Individual Bank Analysis")

        if "Bank" in results.columns:

            bank_names = sorted(
                results["Bank"].dropna().unique().tolist()
            )

            selected_bank = st.selectbox(
                "Select Bank",
                bank_names
            )

            bank_data = results[
                results["Bank"] == selected_bank
            ]

            st.write(f"Selected Bank: **{selected_bank}**")

            if "Financial_Year" in bank_data.columns:

                record_options = {}

                for idx, row in bank_data.iterrows():

                    year = str(row["Financial_Year"])

                    label = f"{year} | Record {idx + 1}"

                    record_options[label] = idx

                selected_record_label = st.selectbox(
                    "Select Financial Year / Record",
                    list(record_options.keys())
                )

                selected_index = record_options[
                    selected_record_label
                ]

            else:

                selected_index = bank_data.index[0]

            selected_record = results.loc[selected_index]

            score = float(selected_record["Risk_Score_%"])

            risk_level = selected_record["Risk_Level"]

            st.metric(
                "Model Risk Score",
                f"{score:.2f}%"
            )

            if risk_level == "HIGH RISK":

                st.error(
                    "🔴 HIGH RISK: Higher deterioration signal"
                )

            else:

                st.success(
                    "🟢 LOW RISK: Lower deterioration signal"
                )

            st.write("Financial details:")

            st.dataframe(
                bank_data.loc[[selected_index]],
                use_container_width=True
            )


        # =================================================
        # 18. EXPLAINABLE AI - FEATURE CONTRIBUTIONS
        # =================================================

        st.divider()

        st.subheader("🧠 Explainable AI - Key Risk Factors")

        st.write(
            "This section shows the contribution of financial "
            "features to the Logistic Regression model's output."
        )

        try:

            # The saved model is expected to be a sklearn Pipeline.
            # Use the final estimator and apply preceding transforms.

            if not hasattr(model, "steps"):

                st.warning(
                    "Feature contribution analysis requires a "
                    "scikit-learn Pipeline."
                )

            else:

                pipeline_steps = model.steps

                classifier = pipeline_steps[-1][1]

                if not hasattr(classifier, "coef_"):

                    st.warning(
                        "The final model does not expose Logistic "
                        "Regression coefficients."
                    )

                else:

                    if "Bank" in results.columns:

                        explain_bank = st.selectbox(
                            "Select Bank for Explanation",
                            sorted(
                                results["Bank"].dropna().unique()
                            ),
                            key="explain_bank"
                        )

                        explain_data = results[
                            results["Bank"] == explain_bank
                        ]

                        explain_options = {}

                        for idx, row in explain_data.iterrows():

                            year = str(
                                row.get("Financial_Year", "Record")
                            )

                            label = f"{year} | Record {idx + 1}"

                            explain_options[label] = idx

                        explain_label = st.selectbox(
                            "Select Record for Explanation",
                            list(explain_options.keys()),
                            key="explain_record"
                        )

                        explain_index = explain_options[
                            explain_label
                        ]

                    else:

                        explain_index = results.index[0]

                    # Get original input row

                    input_row = X_valid.loc[
                        [explain_index]
                    ].copy()

                    transformed_input = input_row.to_numpy(
                        dtype=float
                    )

                    # Apply every preprocessing step

                    for step_name, step in pipeline_steps[:-1]:

                        transformed_input = step.transform(
                            transformed_input
                        )

                    # Logistic Regression contributions

                    contributions = (
                        transformed_input[0]
                        * classifier.coef_[0]
                    )

                    explanation = pd.DataFrame(
                        {
                            "Financial Feature": feature_columns,
                            "Contribution": contributions
                        }
                    )

                    explanation["Direction"] = np.where(
                        explanation["Contribution"] > 0,
                        "Increases deterioration score",
                        "Reduces deterioration score"
                    )

                    explanation["Contribution"] = (
                        explanation["Contribution"].round(4)
                    )

                    explanation = explanation.sort_values(
                        "Contribution",
                        ascending=False
                    )

                    st.dataframe(
                        explanation,
                        use_container_width=True
                    )

                    st.bar_chart(
                        explanation.set_index(
                            "Financial Feature"
                        )["Contribution"]
                    )

                    st.caption(
                        "These are Logistic Regression log-odds "
                        "contributions relative to zero in the "
                        "transformed feature space. They are not "
                        "SHAP values, causal effects, or calibrated "
                        "probabilities. The intercept is not shown."
                    )

        except Exception as e:

            st.warning(
                f"Feature explanation could not be generated: {e}"
            )


        # =================================================
        # 19. DOWNLOAD REPORT
        # =================================================

        st.divider()

        st.subheader("⬇️ Download Risk Assessment Report")

        csv_report = results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Complete Risk Assessment CSV",
            data=csv_report,
            file_name="Bank_Risk_Assessment_Report.csv",
            mime="text/csv"
        )

        st.success(
            "Bank Risk Assessment completed successfully!"
        )

        st.caption(
            "Research prototype only. Risk scores are model-estimated "
            "scores, not calibrated real-world probabilities. "
            "High Risk means the model predicts an increased "
            "next-year Gross NPA deterioration signal."
        )

    except Exception as e:

        st.error(
            f"An error occurred while processing the dataset: {e}"
        )
