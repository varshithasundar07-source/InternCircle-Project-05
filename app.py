
import streamlit as st
import pandas as pd
import joblib
import os

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

FEATURES = ["pclass", "sex", "age", "fare"]

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():
    if not os.path.exists("model.joblib"):
        raise FileNotFoundError(
            "model.joblib is not present in the project folder."
        )

    return joblib.load("model.joblib")

# ==========================================
# 3. APPLICATION TITLE
# ==========================================

st.title("🚢 Titanic Survival Predictor")

st.write(
    "Enter passenger details to predict the "
    "probability of survival using Machine Learning."
)

st.info(
    "This application uses a Decision Tree Classifier "
    "trained on the Titanic dataset."
)

st.divider()

# ==========================================
# 4. PASSENGER INPUTS
# ==========================================

st.header("Passenger Information")

pclass = st.selectbox(
    "Passenger Ticket Class",
    options=[1, 2, 3],
    index=0
)

sex = st.radio(
    "Gender",
    options=["female", "male"],
    horizontal=True
)

age = st.number_input(
    "Passenger Age",
    min_value=1,
    max_value=100,
    value=25,
    step=1
)

fare = st.number_input(
    "Ticket Fare",
    min_value=0.0,
    max_value=1000.0,
    value=100.0,
    step=1.0
)

st.divider()

# ==========================================
# 5. PREDICTION
# ==========================================

if st.button("Predict Survival", type="primary"):

    try:
        # Load trained model
        model = load_model()

        # Encode gender exactly as in training
        sex_value = 1 if sex == "female" else 0

        # Create input DataFrame
        input_data = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=FEATURES
        )

        # Check input values
        if input_data.isnull().values.any():
            st.error("Please enter valid passenger details.")

        else:
            # Predict survival
            prediction = model.predict(input_data)[0]

            # Calculate survival probability
            probabilities = model.predict_proba(input_data)[0]

            class_index = list(model.classes_).index(1)

            survival_probability = probabilities[class_index]

            # Display prediction
            st.subheader("Prediction Result")

            st.metric(
                label="Estimated Survival Probability",
                value=f"{survival_probability:.2%}"
            )

            st.progress(float(survival_probability))

            if prediction == 1:
                st.success(
                    "Prediction: Passenger is likely to survive."
                )
            else:
                st.error(
                    "Prediction: Passenger is unlikely to survive."
                )

            # Display entered information
            st.subheader("Passenger Details")

            st.write("Ticket Class:", pclass)
            st.write("Gender:", sex)
            st.write("Age:", age)
            st.write("Fare:", fare)

    except FileNotFoundError as error:
        st.error(str(error))

    except Exception as error:
        st.error(
            f"Prediction Error: {type(error).__name__}: {error}"
        )

# ==========================================
# 6. ABOUT SECTION
# ==========================================

st.divider()

st.header("About the Project")

st.write(
    "This project demonstrates an interactive Machine "
    "Learning application using Streamlit."
)

st.write(
    "A Decision Tree Classifier is used to estimate "
    "passenger survival based on ticket class, gender, "
    "age and fare."
)

st.caption(
    "Educational demonstration using historical Titanic data. "
    "Predictions are estimates, not historical facts about "
    "an individual passenger."
)
