import streamlit as st
import pandas as pd
import numpy as np
from xgboost import XGBRegressor


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)


# =====================================================
# LOAD MODEL
# =====================================================

MODEL_PATH = "models/xgboost_rul_tuned.json"

model = XGBRegressor()
model.load_model(MODEL_PATH)


# =====================================================
# MODEL INFORMATION
# =====================================================

MODEL_NAME = "Tuned XGBoost"

MAE = 10.68
RMSE = 15.58
R2 = 0.8606

RUL_CAP = 125


# =====================================================
# FEATURES USED BY MODEL
# =====================================================

features = [
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
    "cycle",
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_7",
    "sensor_8",
    "sensor_9",
    "sensor_11",
    "sensor_12",
    "sensor_13",
    "sensor_14",
    "sensor_15",
    "sensor_17",
    "sensor_20",
    "sensor_21"
]


# =====================================================
# NASA C-MAPSS COLUMN NAMES
# =====================================================

nasa_columns = [
    "unit_id",
    "cycle",
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
    "sensor_1",
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_5",
    "sensor_6",
    "sensor_7",
    "sensor_8",
    "sensor_9",
    "sensor_10",
    "sensor_11",
    "sensor_12",
    "sensor_13",
    "sensor_14",
    "sensor_15",
    "sensor_16",
    "sensor_17",
    "sensor_18",
    "sensor_19",
    "sensor_20",
    "sensor_21"
]


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def get_status(rul):

    if rul > 75:
        return "🟢 HEALTHY"

    elif rul >= 30:
        return "🟡 MONITOR"

    else:
        return "🔴 CRITICAL"


def get_risk_level(rul):

    if rul > 75:
        return "LOW"

    elif rul >= 30:
        return "MEDIUM"

    else:
        return "HIGH"


def get_health_score(rul):

    score = (rul / RUL_CAP) * 100

    score = np.clip(
        score,
        0,
        100
    )

    return score


def get_recommendation(rul):

    if rul > 75:

        return (
            "🟢 No immediate maintenance required. "
            "Continue routine monitoring."
        )

    elif rul >= 30:

        return (
            "🟡 Preventive maintenance should be planned. "
            "Increase monitoring frequency."
        )

    else:

        return (
            "🔴 Immediate inspection is recommended. "
            "The engine may be approaching failure."
        )


# =====================================================
# HEADER
# =====================================================

st.title(
    "⚙️ AI Predictive Maintenance System"
)

st.write(
    "Predicting Turbofan Engine Remaining Useful Life "
    "using Machine Learning and the NASA C-MAPSS Dataset."
)

st.caption(
    "🤖 Powered by Tuned XGBoost Regression"
)

st.divider()


# =====================================================
# TOP DASHBOARD
# =====================================================

st.subheader("📊 AI Model Performance")

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "🤖 Model",
        MODEL_NAME
    )

with col2:

    st.metric(
        "MAE",
        f"{MAE:.2f} cycles"
    )

with col3:

    st.metric(
        "RMSE",
        f"{RMSE:.2f} cycles"
    )

with col4:

    st.metric(
        "R² Score",
        f"{R2:.4f}"
    )


# =====================================================
# MODEL INFORMATION
# =====================================================

with st.expander(
    "🤖 View Model & Hyperparameter Information"
):

    st.markdown(
        """
        ### Model Information

        **Algorithm:** Tuned XGBoost Regressor

        **Dataset:** NASA C-MAPSS FD001

        **Task:** Remaining Useful Life (RUL) Prediction

        **Maximum RUL used by dashboard:** 125 cycles
        """
    )

    st.markdown("### 🎯 Best Hyperparameters")

    hyperparameter_data = pd.DataFrame(
        {
            "Hyperparameter": [
                "n_estimators",
                "max_depth",
                "learning_rate",
                "subsample",
                "colsample_bytree",
                "min_child_weight"
            ],

            "Value": [
                200,
                5,
                0.03,
                0.8,
                0.8,
                3
            ]
        }
    )

    st.dataframe(
        hyperparameter_data,
        use_container_width=True,
        hide_index=True
    )


st.divider()


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.header(
    "⚙️ Engine Configuration"
)

engine_id = st.sidebar.number_input(
    "Engine ID",
    min_value=1,
    value=1,
    step=1,
    key="engine_id"
)


# =====================================================
# FILE UPLOAD
# =====================================================

st.sidebar.divider()

st.sidebar.header(
    "📁 Upload Engine Data"
)

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV or TXT file",
    type=["csv", "txt"],
    key="csv_txt_uploader"
)

st.sidebar.caption(
    "Supported formats: CSV and NASA C-MAPSS TXT"
)


# =====================================================
# INPUT TABS
# =====================================================

tab1, tab2 = st.tabs(
    [
        "✍️ Manual Prediction",
        "📁 CSV / TXT Batch Prediction"
    ]
)


# =====================================================
# MANUAL INPUT TAB
# =====================================================

with tab1:

    st.subheader(
        "🔧 Engine Sensor Measurements"
    )

    st.info(
        "Enter the current engine operating conditions "
        "and sensor measurements."
    )

    cycle = st.number_input(
        "Current Engine Cycle",
        min_value=1,
        value=100,
        step=1,
        key="manual_cycle"
    )

    col1, col2, col3 = st.columns(3)


    # =================================================
    # COLUMN 1
    # =================================================

    with col1:

        st.markdown(
            "### ⚙️ Operating Conditions"
        )

        op_setting_1 = st.number_input(
            "Operating Setting 1",
            value=0.0,
            key="manual_op_setting_1"
        )

        op_setting_2 = st.number_input(
            "Operating Setting 2",
            value=0.0,
            key="manual_op_setting_2"
        )

        op_setting_3 = st.number_input(
            "Operating Setting 3",
            value=100.0,
            key="manual_op_setting_3"
        )

        st.markdown(
            "### 🔧 Sensors"
        )

        sensor_2 = st.number_input(
            "Sensor 2",
            value=642.0,
            key="manual_sensor_2"
        )

        sensor_3 = st.number_input(
            "Sensor 3",
            value=1580.0,
            key="manual_sensor_3"
        )

        sensor_4 = st.number_input(
            "Sensor 4",
            value=1400.0,
            key="manual_sensor_4"
        )


    # =================================================
    # COLUMN 2
    # =================================================

    with col2:

        st.markdown(
            "### 🔧 Sensors"
        )

        sensor_7 = st.number_input(
            "Sensor 7",
            value=554.0,
            key="manual_sensor_7"
        )

        sensor_8 = st.number_input(
            "Sensor 8",
            value=2388.0,
            key="manual_sensor_8"
        )

        sensor_9 = st.number_input(
            "Sensor 9",
            value=9050.0,
            key="manual_sensor_9"
        )

        sensor_11 = st.number_input(
            "Sensor 11",
            value=47.0,
            key="manual_sensor_11"
        )

        sensor_12 = st.number_input(
            "Sensor 12",
            value=522.0,
            key="manual_sensor_12"
        )

        sensor_13 = st.number_input(
            "Sensor 13",
            value=2388.0,
            key="manual_sensor_13"
        )


    # =================================================
    # COLUMN 3
    # =================================================

    with col3:

        st.markdown(
            "### 🔧 Sensors"
        )

        sensor_14 = st.number_input(
            "Sensor 14",
            value=8130.0,
            key="manual_sensor_14"
        )

        sensor_15 = st.number_input(
            "Sensor 15",
            value=8.4,
            key="manual_sensor_15"
        )

        sensor_17 = st.number_input(
            "Sensor 17",
            value=392.0,
            key="manual_sensor_17"
        )

        sensor_20 = st.number_input(
            "Sensor 20",
            value=39.0,
            key="manual_sensor_20"
        )

        sensor_21 = st.number_input(
            "Sensor 21",
            value=23.4,
            key="manual_sensor_21"
        )


    # =================================================
    # PREDICTION BUTTON
    # =================================================

    st.divider()

    predict_manual = st.button(
        "🔮 Predict Engine Health",
        use_container_width=True,
        key="predict_manual"
    )


    # =================================================
    # MANUAL PREDICTION
    # =================================================

    if predict_manual:

        input_data = pd.DataFrame(
            [
                {
                    "op_setting_1": op_setting_1,
                    "op_setting_2": op_setting_2,
                    "op_setting_3": op_setting_3,
                    "cycle": cycle,
                    "sensor_2": sensor_2,
                    "sensor_3": sensor_3,
                    "sensor_4": sensor_4,
                    "sensor_7": sensor_7,
                    "sensor_8": sensor_8,
                    "sensor_9": sensor_9,
                    "sensor_11": sensor_11,
                    "sensor_12": sensor_12,
                    "sensor_13": sensor_13,
                    "sensor_14": sensor_14,
                    "sensor_15": sensor_15,
                    "sensor_17": sensor_17,
                    "sensor_20": sensor_20,
                    "sensor_21": sensor_21
                }
            ]
        )

        input_data = input_data[features]


        # =================================================
        # MODEL PREDICTION
        # =================================================

        prediction = model.predict(
            input_data
        )[0]

        prediction = float(
            np.clip(
                prediction,
                0,
                RUL_CAP
            )
        )


        # =================================================
        # HEALTH CALCULATIONS
        # =================================================

        status = get_status(
            prediction
        )

        risk = get_risk_level(
            prediction
        )

        health_score = get_health_score(
            prediction
        )

        recommendation = get_recommendation(
            prediction
        )


        # =================================================
        # RESULTS
        # =================================================

        st.divider()

        st.subheader(
            f"📋 Engine {engine_id} Health Report"
        )


        # =================================================
        # MAIN METRICS
        # =================================================

        r1, r2, r3, r4 = st.columns(4)

        with r1:

            st.metric(
                "🔄 Current Cycle",
                cycle
            )

        with r2:

            st.metric(
                "📈 Predicted RUL",
                f"{prediction:.1f}"
            )

        with r3:

            st.metric(
                "🏥 Health Score",
                f"{health_score:.1f}%"
            )

        with r4:

            st.metric(
                "⚠️ Risk Level",
                risk
            )


        # =================================================
        # STATUS
        # =================================================

        st.subheader(
            "🏥 Engine Health Status"
        )

        if prediction > 75:

            st.success(
                f"{status} — {recommendation}"
            )

        elif prediction >= 30:

            st.warning(
                f"{status} — {recommendation}"
            )

        else:

            st.error(
                f"{status} — {recommendation}"
            )


        # =================================================
        # RUL PROGRESS
        # =================================================

        st.subheader(
            "📈 Remaining Useful Life"
        )

        progress_value = int(
            health_score
        )

        st.progress(
            progress_value
        )

        st.caption(
            f"Estimated remaining life: "
            f"{prediction:.1f} cycles out of "
            f"{RUL_CAP}"
        )


        # =================================================
        # HEALTH INTERPRETATION
        # =================================================

        st.subheader(
            "🔍 Prediction Interpretation"
        )

        interpretation_col1, interpretation_col2 = st.columns(2)

        with interpretation_col1:

            st.markdown(
                f"""
                **Engine:** {engine_id}

                **Current Cycle:** {cycle}

                **Predicted RUL:** {prediction:.1f} cycles

                **Health Score:** {health_score:.1f}%

                **Risk Level:** {risk}
                """
            )

        with interpretation_col2:

            if prediction > 75:

                st.info(
                    "The predicted remaining useful life "
                    "is high. The engine is currently "
                    "within the healthy operating range."
                )

            elif prediction >= 30:

                st.warning(
                    "The predicted remaining useful life "
                    "has decreased. Preventive maintenance "
                    "planning is recommended."
                )

            else:

                st.error(
                    "The predicted remaining useful life "
                    "is low. Immediate inspection is "
                    "recommended."
                )


        # =================================================
        # FEATURE IMPORTANCE
        # =================================================

        st.subheader(
            "🔍 Model Feature Importance"
        )

        importance = model.feature_importances_

        importance_df = pd.DataFrame(
            {
                "Feature": features,
                "Importance": importance
            }
        )

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        )

        st.bar_chart(
            importance_df.set_index(
                "Feature"
            )["Importance"]
        )

        st.caption(
            "Feature importance shows which input variables "
            "contribute most strongly to the trained "
            "XGBoost model."
        )


# =====================================================
# CSV / TXT TAB
# =====================================================

with tab2:

    st.subheader(
        "📁 Batch Engine Prediction"
    )

    st.write(
        "Upload a CSV file or NASA C-MAPSS TXT file "
        "containing engine sensor data."
    )


    # =================================================
    # NO FILE
    # =================================================

    if uploaded_file is None:

        st.info(
            "Upload a CSV or TXT file using the sidebar."
        )


    # =================================================
    # FILE UPLOADED
    # =================================================

    else:

        try:

            # =============================================
            # READ CSV
            # =============================================

            if uploaded_file.name.lower().endswith(
                ".csv"
            ):

                uploaded_data = pd.read_csv(
                    uploaded_file
                )


            # =============================================
            # READ TXT
            # =============================================

            else:

                uploaded_data = pd.read_csv(
                    uploaded_file,
                    sep=r"\s+",
                    header=None
                )

                uploaded_data.columns = nasa_columns


            # =============================================
            # SUCCESS
            # =============================================

            st.success(
                f"✅ File uploaded successfully: "
                f"{uploaded_file.name}"
            )


            # =============================================
            # DATASET INFORMATION
            # =============================================

            info1, info2, info3 = st.columns(3)

            with info1:

                st.metric(
                    "📄 Rows",
                    len(uploaded_data)
                )

            with info2:

                st.metric(
                    "📊 Columns",
                    len(uploaded_data.columns)
                )

            with info3:

                if "unit_id" in uploaded_data.columns:

                    engine_count = uploaded_data[
                        "unit_id"
                    ].nunique()

                else:

                    engine_count = "N/A"

                st.metric(
                    "⚙️ Engines",
                    engine_count
                )


            # =============================================
            # DATA PREVIEW
            # =============================================

            st.subheader(
                "📊 Uploaded Data Preview"
            )

            st.dataframe(
                uploaded_data.head(10),
                use_container_width=True
            )


            # =============================================
            # CHECK FEATURES
            # =============================================

            missing_features = [

                feature

                for feature in features

                if feature not in uploaded_data.columns

            ]


            if len(
                missing_features
            ) > 0:

                st.error(
                    "❌ Some required model features "
                    "are missing."
                )

                st.write(
                    missing_features
                )


            else:

                st.success(
                    "✅ All required model features "
                    "are available!"
                )


                # =========================================
                # PREDICTION BUTTON
                # =========================================

                predict_csv = st.button(
                    "🚀 Analyze All Engines",
                    use_container_width=True,
                    key="predict_csv"
                )


                if predict_csv:

                    # =====================================
                    # MODEL INPUT
                    # =====================================

                    prediction_data = uploaded_data[
                        features
                    ].copy()


                    # =====================================
                    # PREDICTIONS
                    # =====================================

                    predictions = model.predict(
                        prediction_data
                    )

                    predictions = np.clip(
                        predictions,
                        0,
                        RUL_CAP
                    )


                    uploaded_data[
                        "Predicted_RUL"
                    ] = predictions


                    # =====================================
                    # STATUS
                    # =====================================

                    uploaded_data[
                        "Maintenance_Status"
                    ] = uploaded_data[
                        "Predicted_RUL"
                    ].apply(
                        get_status
                    )


                    # =====================================
                    # HEALTH SCORE
                    # =====================================

                    uploaded_data[
                        "Health_Score"
                    ] = uploaded_data[
                        "Predicted_RUL"
                    ].apply(
                        get_health_score
                    )


                    # =====================================
                    # RISK LEVEL
                    # =====================================

                    uploaded_data[
                        "Risk_Level"
                    ] = uploaded_data[
                        "Predicted_RUL"
                    ].apply(
                        get_risk_level
                    )


                    # =====================================
                    # RESULTS
                    # =====================================

                    st.divider()

                    st.subheader(
                        "📋 Prediction Results"
                    )

                    st.dataframe(
                        uploaded_data,
                        use_container_width=True
                    )


                    # =====================================
                    # SUMMARY
                    # =====================================

                    st.subheader(
                        "📊 Fleet Health Overview"
                    )


                    healthy = sum(
                        uploaded_data[
                            "Maintenance_Status"
                        ] == "🟢 HEALTHY"
                    )

                    monitor = sum(
                        uploaded_data[
                            "Maintenance_Status"
                        ] == "🟡 MONITOR"
                    )

                    critical = sum(
                        uploaded_data[
                            "Maintenance_Status"
                        ] == "🔴 CRITICAL"
                    )

                    total_engines = (
                        healthy +
                        monitor +
                        critical
                    )


                    average_rul = uploaded_data[
                        "Predicted_RUL"
                    ].mean()


                    average_health = uploaded_data[
                        "Health_Score"
                    ].mean()


                    # =====================================
                    # FLEET METRICS
                    # =====================================

                    f1, f2, f3, f4, f5 = st.columns(5)

                    with f1:

                        st.metric(
                            "⚙️ Total",
                            total_engines
                        )

                    with f2:

                        st.metric(
                            "🟢 Healthy",
                            healthy
                        )

                    with f3:

                        st.metric(
                            "🟡 Monitor",
                            monitor
                        )

                    with f4:

                        st.metric(
                            "🔴 Critical",
                            critical
                        )

                    with f5:

                        st.metric(
                            "📈 Avg RUL",
                            f"{average_rul:.1f}"
                        )


                    # =====================================
                    # FLEET HEALTH SCORE
                    # =====================================

                    st.subheader(
                        "🏥 Overall Fleet Health"
                    )

                    st.progress(
                        int(
                            np.clip(
                                average_health,
                                0,
                                100
                            )
                        )
                    )

                    st.write(
                        f"Average Fleet Health Score: "
                        f"**{average_health:.1f}%**"
                    )


                    # =====================================
                    # STATUS CHART
                    # =====================================

                    st.divider()

                    st.subheader(
                        "📊 Maintenance Status Visualization"
                    )

                    chart_data = pd.DataFrame(
                        {
                            "Maintenance Status": [
                                "Healthy",
                                "Monitor",
                                "Critical"
                            ],

                            "Number of Engines": [
                                healthy,
                                monitor,
                                critical
                            ]
                        }
                    )


                    st.bar_chart(
                        chart_data.set_index(
                            "Maintenance Status"
                        )
                    )


                    # =====================================
                    # RUL DISTRIBUTION
                    # =====================================

                    st.subheader(
                        "📈 Predicted RUL Distribution"
                    )

                    rul_chart = uploaded_data[
                        ["Predicted_RUL"]
                    ].copy()

                    rul_chart = rul_chart.rename(
                        columns={
                            "Predicted_RUL":
                            "Remaining Useful Life"
                        }
                    )

                    st.line_chart(
                        rul_chart
                    )


                    # =====================================
                    # RUL STATISTICS
                    # =====================================

                    st.subheader(
                        "📊 RUL Statistics"
                    )

                    s1, s2, s3, s4 = st.columns(4)

                    with s1:

                        st.metric(
                            "Highest RUL",
                            f"{uploaded_data['Predicted_RUL'].max():.1f}"
                        )

                    with s2:

                        st.metric(
                            "Lowest RUL",
                            f"{uploaded_data['Predicted_RUL'].min():.1f}"
                        )

                    with s3:

                        st.metric(
                            "Average RUL",
                            f"{average_rul:.1f}"
                        )

                    with s4:

                        st.metric(
                            "Median RUL",
                            f"{uploaded_data['Predicted_RUL'].median():.1f}"
                        )


                    # =====================================
                    # CRITICAL ENGINES
                    # =====================================

                    st.subheader(
                        "🚨 Engines Requiring Attention"
                    )

                    critical_engines = uploaded_data[
                        uploaded_data[
                            "Maintenance_Status"
                        ] == "🔴 CRITICAL"
                    ]


                    if len(
                        critical_engines
                    ) > 0:

                        st.error(
                            f"⚠️ {len(critical_engines)} "
                            "engine(s) require immediate "
                            "maintenance."
                        )

                        st.dataframe(
                            critical_engines,
                            use_container_width=True
                        )

                    else:

                        st.success(
                            "✅ No engines currently require "
                            "immediate maintenance."
                        )


                    # =====================================
                    # LOWEST RUL
                    # =====================================

                    st.subheader(
                        "⚠️ Engines with Lowest Predicted RUL"
                    )

                    lowest_rul = uploaded_data.sort_values(
                        by="Predicted_RUL"
                    ).head(10)


                    st.dataframe(
                        lowest_rul,
                        use_container_width=True
                    )


                    # =====================================
                    # FEATURE IMPORTANCE
                    # =====================================

                    st.subheader(
                        "🔍 Model Feature Importance"
                    )

                    importance = model.feature_importances_

                    importance_df = pd.DataFrame(
                        {
                            "Feature": features,
                            "Importance": importance
                        }
                    )

                    importance_df = importance_df.sort_values(
                        by="Importance",
                        ascending=False
                    )

                    st.bar_chart(
                        importance_df.set_index(
                            "Feature"
                        )["Importance"]
                    )


                    # =====================================
                    # TOP 10 IMPORTANT FEATURES
                    # =====================================

                    st.subheader(
                        "🏆 Top 10 Important Features"
                    )

                    top_features = importance_df.head(
                        10
                    )

                    st.dataframe(
                        top_features,
                        use_container_width=True,
                        hide_index=True
                    )


                    # =====================================
                    # DOWNLOAD
                    # =====================================

                    st.divider()

                    st.subheader(
                        "📥 Download Results"
                    )

                    csv_result = uploaded_data.to_csv(
                        index=False
                    )

                    st.download_button(
                        "⬇️ Download Prediction Results",
                        data=csv_result,
                        file_name="maintenance_predictions.csv",
                        mime="text/csv",
                        key="download_predictions"
                    )


        # =================================================
        # ERROR HANDLING
        # =================================================

        except Exception as e:

            st.error(
                "❌ Error while reading or processing "
                "the uploaded file."
            )

            st.exception(
                e
            )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "AI Predictive Maintenance System | "
    "NASA C-MAPSS Dataset | Tuned XGBoost | "
    "R² = 0.8606"
)