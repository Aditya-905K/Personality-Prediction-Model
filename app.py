
import streamlit as st
import pandas as pd
import pickle

# =====================================
# 1. LOAD MODEL, SCALER AND FEATURES
# =====================================

with open('personality_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('features.pkl', 'rb') as f:
    features = pickle.load(f)


# =====================================
# 2. PERSONALITY LABEL MAPPING
# =====================================

personality_labels = {
    2: "Introvert",
    1: "Extrovert",
    0: "Ambivert"
}


# =====================================
# 3. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Personality Predictor",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Personality Prediction System")

st.markdown(
    "### Discover your personality type!"
)

st.write(
    "Answer the following questions honestly "
    "to predict your personality type."
)

st.divider()


# =====================================
# 4. USER INPUT SECTION
# =====================================

st.subheader("📋 Personality Assessment")

user_data = {}

cols = st.columns(3)

for i, feature in enumerate(features):

    with cols[i % 3]:

        user_data[feature] = st.slider(
            feature.replace("_", " ").title(),
            min_value=1,
            max_value=10,
            value=5,
            key=feature
        )


st.divider()


# =====================================
# 5. PREDICTION SECTION
# =====================================

if st.button("🔍 Predict My Personality", type="primary"):

    # Convert input into DataFrame
    input_df = pd.DataFrame(
        [user_data],
        columns=features
    )

    # Apply scaling
    scaled_data = scaler.transform(input_df)

    # Predict personality
    prediction = model.predict(scaled_data)[0]

    # Convert numerical label into text
    result = personality_labels.get(
        prediction,
        f"Unknown Class ({prediction})"
    )

    # Display result
    st.success("Prediction Completed!")

    st.divider()

    st.subheader("🎯 Your Personality Type")

    st.markdown(
        f"<h1 style='text-align:center;'>{result}</h1>",
        unsafe_allow_html=True
    )

    st.divider()

    # =================================
    # 6. PREDICTION PROBABILITIES
    # =================================

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(
            scaled_data
        )[0]

        probability_df = pd.DataFrame({
            "Personality Type": [
                personality_labels.get(cls, str(cls))
                for cls in model.classes_
            ],
            "Probability (%)": probabilities * 100
        })

        st.subheader("📊 Prediction Confidence")

        st.bar_chart(
            probability_df.set_index("Personality Type")
        )

        st.dataframe(
            probability_df.style.format({
                "Probability (%)": "{:.2f}%"
            }),
            use_container_width=True
        )

        st.caption(
            "Probabilities are model estimates, "
            "not psychological certainty."
        )
