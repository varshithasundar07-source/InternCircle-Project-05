
import streamlit as st
import pandas as pd
import joblib

# ------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

FEATURES = ["pclass", "sex", "age", "fare"]

# ------------------------------------------
# LOAD MODEL ONCE USING CACHE
# ------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

# ------------------------------------------
# APPLICATION TITLE
# ------------------------------------------

st.title("🚢 Titanic Survival Predictor")

st.write(
    "Would this passenger have survived? "
    "Enter passenger details to get a prediction."
)

st.caption(
    "An educational machine learning model trained "
    "on the historical Titanic passenger dataset."
)

st.divider()

# ------------------------------------------
# INPUT SECTION
# ------------------------------------------

st.subheader("Passenger Details")

pclass = st.selectbox(
    "Ticket class",
    [1, 2, 3]
)

sex = st.radio(
    "Sex",
    ["female", "male"],
    horizontal=True
)

age = st.slider(
    "Age",
    min_value=1,
    max_value=80,
    value=30
)

fare = st.slider(
    "Fare paid",
    min_value=0,
    max_value=500,
    value=30
)

# ------------------------------------------
# PREDICTION
# ------------------------------------------

if st.button("Predict", type="primary"):

    try:
        model = load_model()

        # Encode sex exactly as in model training
        sex_value = 1 if sex == "female" else 0

        # Keep the exact training feature order
        input_data = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=FEATURES
        )

        # Validate input
        if input_data.isnull().any().any():
            st.error("Please enter valid passenger details.")
            st.stop()

        # Get survival probability
        probabilities = model.predict_proba(input_data)[0]

        classes = list(model.classes_)
        survival_index = classes.index(1)

        chance = probabilities[survival_index]

        # Get predicted class
        prediction = model.predict(input_data)[0]

        # Display results
        st.divider()
        st.subheader("Prediction Result")

        st.metric(
            "Estimated chance of survival",
            f"{chance:.0%}"
        )

        st.progress(float(chance))

        if prediction == 1:
            st.success("The model predicts that the passenger survived.")
        else:
            st.warning("The model predicts that the passenger did not survive.")

    except FileNotFoundError:
        st.error(
            "The model file is missing. "
            "Please place model.joblib in the project folder."
        )

    except (ValueError, KeyError, IndexError):
        st.error(
            "The input could not be processed. "
            "Please check the model and passenger details."
        )

    except Exception:
        st.error(
            "Something went wrong. Please check your model file."
        )

# ------------------------------------------
# ABOUT THE MODEL
# ------------------------------------------

st.divider()

st.subheader("About This Model")

st.write(
    "This application uses a Decision Tree Classifier "
    "trained on the Titanic passenger dataset."
)

st.caption(
    "This is an educational example. "
    "It describes a historical dataset and is not advice."
)
