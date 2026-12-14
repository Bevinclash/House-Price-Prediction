import streamlit as st
import pandas as pd
import numpy as np
import joblib


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 House Price Prediction")
st.caption(
    "Predict residential property prices using "
    "a trained Extra Trees Regression model."
)


# ==========================================
# 2. LOAD SAVED FILES
# ==========================================

@st.cache_resource
def load_artifacts():
    """Load the trained model and its input metadata."""
    model = joblib.load("models/extra_trees_model.pkl")
    defaults_data = joblib.load("models/input_defaults.pkl")
    feature_metadata = joblib.load("models/feature_metadata.pkl")

    return model, defaults_data, feature_metadata


try:
    model, defaults_data, feature_metadata = load_artifacts()
    st.success("Prediction model loaded successfully!")

except Exception as e:
    st.error(f"Error loading model files: {e}")
    st.info(
        "Check that the models folder contains "
        "extra_trees_model.pkl, input_defaults.pkl, "
        "and feature_metadata.pkl."
    )
    st.stop()


# ==========================================
# 3. FEATURE INFORMATION
# ==========================================

feature_columns = defaults_data["columns"]
default_values = defaults_data["defaults"]
categorical_features = feature_metadata

numerical_features = [
    col for col in feature_columns
    if col not in categorical_features
]

st.sidebar.header("Model Information")

st.sidebar.metric("Total Features", len(feature_columns))
st.sidebar.metric("Numerical Features", len(numerical_features))
st.sidebar.metric("Categorical Features", len(categorical_features))


# ==========================================
# 4. PROPERTY INPUT FORM
# ==========================================

st.header("Enter Property Details")

input_data = {}

with st.form("house_prediction_form"):

    st.subheader("Property Information")

    # --------------------------------------
    # NUMERICAL FEATURES
    # --------------------------------------

    with st.expander("Numerical Features", expanded=True):

        cols = st.columns(3)

        for i, feature in enumerate(numerical_features):

            default = default_values[feature]

            if pd.isna(default):
                default = 0.0

            default = float(default)

            step = 1.0 if default.is_integer() else 0.1

            with cols[i % 3]:
                input_data[feature] = st.number_input(
                    feature,
                    value=default,
                    step=step,
                    key=f"num_{feature}"
                )

    # --------------------------------------
    # CATEGORICAL FEATURES
    # --------------------------------------

    with st.expander("Categorical Features", expanded=False):

        cols = st.columns(3)

        for i, feature in enumerate(categorical_features):

            options = list(categorical_features[feature])
            default = default_values[feature]

            if default not in options:
                options.append(default)

            if not options:
                options = [default]

            with cols[i % 3]:
                input_data[feature] = st.selectbox(
                    feature,
                    options=options,
                    index=options.index(default),
                    key=f"cat_{feature}"
                )

    st.divider()

    submitted = st.form_submit_button(
        "🏠 Predict House Price",
        use_container_width=True
    )


# ==========================================
# 5. SAVE PROPERTY A AND SHOW PREDICTION
# ==========================================

if submitted:
    try:
        # Create a DataFrame in the exact order expected by the model.
        submitted_df = pd.DataFrame(
            [input_data],
            columns=feature_columns
        )

        prediction = float(model.predict(submitted_df)[0])

        # Store Property A so it remains available after Streamlit reruns.
        st.session_state["property_a_input"] = input_data.copy()
        st.session_state["property_a_prediction"] = prediction

        # A new Property A means any previous comparison is no longer valid.
        st.session_state.pop("comparison_result", None)

        # Reset Property B widget values to the new Property A values.
        for feature in [
            "OverallQual",
            "GrLivArea",
            "TotalSF",
            "TotalBathrooms",
            "GarageCars",
            "BedroomAbvGr"
        ]:
            st.session_state.pop(f"compare_{feature}", None)

    except Exception as e:
        st.error(f"Prediction failed: {e}")


# Display the most recently submitted prediction on every rerun.
if "property_a_input" in st.session_state:

    property_a_input = st.session_state["property_a_input"]
    prediction = st.session_state["property_a_prediction"]

    input_df = pd.DataFrame(
        [property_a_input],
        columns=feature_columns
    )

    st.divider()
    st.header("🏡 Property Valuation Dashboard")
    st.success("Prediction generated successfully!")

    # KPI CARDS
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Estimated Property Value",
            f"${prediction:,.2f}"
        )

    with col2:
        st.metric(
            "Model R² Score",
            "90.45%"
        )

    with col3:
        st.metric(
            "Model Test RMSE",
            "$27,064"
        )

    st.divider()

    # PROPERTY SUMMARY
    st.subheader("📊 Property Overview")

    summary_features = [
        "OverallQual",
        "GrLivArea",
        "TotalSF",
        "TotalBathrooms",
        "BedroomAbvGr",
        "GarageCars",
        "YearBuilt",
        "Neighborhood"
    ]

    summary_data = {
        feature: [property_a_input[feature]]
        for feature in summary_features
        if feature in property_a_input
    }

    summary_df = pd.DataFrame(summary_data)

    st.dataframe(
        summary_df.T.rename(columns={0: "Property Details"}),
        use_container_width=True
    )

    st.divider()

    # DOWNLOAD REPORT
    st.subheader("📥 Download Prediction Report")

    report = input_df.copy()
    report["PredictedSalePrice"] = prediction

    csv = report.to_csv(index=False)

    st.download_button(
        label="Download Prediction Report",
        data=csv,
        file_name="house_price_prediction.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.caption(
        "Predictions are estimates generated by a machine learning "
        "model and are not guaranteed property valuations."
    )


# ==========================================
# 6. MODEL INTERPRETABILITY
# ==========================================

st.divider()
st.header("🔍 Model Interpretability")

st.write(
    "Explore the features that contribute most "
    "to the Extra Trees model's predictions."
)

try:
    # Extract the trained Extra Trees model from the pipeline.
    trained_model = model.named_steps["model"]
    importances = trained_model.feature_importances_

    # Get names generated by the preprocessing pipeline.
    preprocessor = model.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()

    if len(feature_names) != len(importances):
        raise ValueError(
            "The number of transformed feature names does not match "
            "the model's feature importance values."
        )

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    ).head(15)

    st.subheader("Top 15 Important Features")

    chart_data = importance_df.set_index("Feature")

    st.bar_chart(
        chart_data,
        horizontal=True
    )

    with st.expander("View Feature Importance Data"):
        st.dataframe(
            importance_df,
            use_container_width=True
        )

except Exception as e:
    st.warning(
        f"Feature importance visualization unavailable: {e}"
    )


# ==========================================
# 7. PROPERTY PRICE COMPARISON
# ==========================================

st.divider()
st.header("🏘️ Property Price Comparison")

st.write(
    "Compare the submitted property with an alternative "
    "configuration to understand how changes in property "
    "features affect the predicted price."
)

# Do not depend on the current run's 'submitted' variable.
# Property A is saved in session_state and survives form reruns.
if "property_a_input" in st.session_state:

    st.subheader("Compare Property A and Property B")

    st.caption(
        "Property A uses your most recently submitted property details. "
        "Property B starts with the same inputs, which you can modify."
    )

    property_a_input = st.session_state["property_a_input"]

    comparison_features = [
        "OverallQual",
        "GrLivArea",
        "TotalSF",
        "TotalBathrooms",
        "GarageCars",
        "BedroomAbvGr"
    ]

    with st.form("comparison_form"):

        st.subheader("Modify Property B")

        comparison_input = {}
        cols = st.columns(3)

        for i, feature in enumerate(comparison_features):

            if feature in property_a_input:

                with cols[i % 3]:
                    comparison_input[feature] = st.number_input(
                        feature,
                        value=float(property_a_input[feature]),
                        step=1.0,
                        key=f"compare_{feature}"
                    )

        compare_button = st.form_submit_button(
            "Compare Property Prices",
            use_container_width=True
        )

    if compare_button:
        try:
            # Start Property B with all Property A values.
            property_b = property_a_input.copy()
            property_b.update(comparison_input)

            # Build both rows using the exact training feature order.
            property_a_df = pd.DataFrame(
                [property_a_input],
                columns=feature_columns
            )

            property_b_df = pd.DataFrame(
                [property_b],
                columns=feature_columns
            )

            # Generate both predictions using the same trained pipeline.
            price_a = float(model.predict(property_a_df)[0])
            price_b = float(model.predict(property_b_df)[0])

            difference = price_b - price_a

            percentage_difference = (
                (difference / price_a) * 100
                if price_a != 0 else 0.0
            )

            # Store results so they remain visible after future reruns.
            st.session_state["comparison_result"] = {
                "price_a": price_a,
                "price_b": price_b,
                "difference": difference,
                "percentage_difference": percentage_difference,
                "property_b": property_b.copy()
            }

        except Exception as e:
            st.error(f"Property comparison failed: {e}")

    # Display the most recently calculated comparison.
    if "comparison_result" in st.session_state:

        result = st.session_state["comparison_result"]

        st.divider()
        st.subheader("📊 Price Comparison Results")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Property A",
                f"${result['price_a']:,.2f}"
            )

        with col2:
            st.metric(
                "Property B",
                f"${result['price_b']:,.2f}",
                delta=f"${result['difference']:+,.2f}"
            )

        comparison_chart = pd.DataFrame({
            "Property": ["Property A", "Property B"],
            "Predicted Price": [
                result["price_a"],
                result["price_b"]
            ]
        }).set_index("Property")

        st.bar_chart(comparison_chart)

        st.write(
            f"**Price difference:** "
            f"${abs(result['difference']):,.2f}"
        )

        st.write(
            f"**Percentage difference:** "
            f"{result['percentage_difference']:+.2f}%"
        )

        if result["difference"] > 0:
            st.info("Property B has a higher predicted price than Property A.")
        elif result["difference"] < 0:
            st.info("Property B has a lower predicted price than Property A.")
        else:
            st.info("Both properties have the same predicted price.")

        st.caption(
            "These are model-generated estimates, "
            "not guaranteed market valuations."
        )

else:
    st.info(
        "Please enter property details and click "
        "'Predict House Price' to enable property comparison."
    )


# ==========================================
# 8. FOOTER
# ==========================================

st.divider()

st.caption(
    "House Price Prediction | Extra Trees Regression | "
    "Machine Learning Project"
)
