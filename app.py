
# ----------------------------------
# PREMIUM AGROVISION AI DESIGN
# ----------------------------------

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #F5F7F1;
    color: #203A2E;
}

/* Main content typography */
[data-testid="stAppViewContainer"] .main,
[data-testid="stAppViewContainer"] .main * {
    color: #203A2E;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #173F32;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* Main title */
.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #173F32 !important;
    letter-spacing: -1px;
}

/* Subtitle */
.subtitle {
    color: #64766B !important;
    font-size: 16px;
}

/* Section headings */
h1, h2, h3, h4 {
    color: #173F32 !important;
}

/* Paragraphs */
p, label, li {
    color: #344C3E !important;
}

/* Upload widget */
[data-testid="stFileUploader"] {
    background: #E8EFE6;
    border: 1px dashed #91AD96;
    border-radius: 14px;
    padding: 15px;
}

/* Buttons */
.stButton > button {
    background-color: #287A54;
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 10px 20px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #173F32;
    color: white !important;
    border: none;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #FFFFFF;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #DCE7DC;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    background: white;
    border-radius: 12px;
}

/* Download buttons */
.stDownloadButton > button {
    background: #173F32;
    color: white !important;
    border-radius: 10px;
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Dividers */
hr {
    border-color: #D5E1D5;
}

</style>
""", unsafe_allow_html=True)

import streamlit as st
import torch
import pandas as pd
import plotly.graph_objects as go

from PIL import Image
from transformers import pipeline
from deep_translator import GoogleTranslator
from datetime import datetime
from io import BytesIO

# ----------------------------------
# PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="AgroVision AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------------
# CUSTOM DESIGN
# ----------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #F5F7F1;
}
[data-testid="stSidebar"] {
    background-color: #173F32;
}
[data-testid="stSidebar"] * {
    color: white !important;
}
.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #173F32;
}
.subtitle {
    color: #64766B;
    font-size: 16px;
}
.result-card {
    background: white;
    border-radius: 16px;
    padding: 22px;
    border: 1px solid #E0E8DF;
}
.small-label {
    color: #718078;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)

# ----------------------------------
# LOAD AI MODEL
# ----------------------------------

MODEL_ID = "neghani/plantvillage-mobilenetv2"

@st.cache_resource(show_spinner="Loading AgroVision AI model...")
def load_model():
    classifier = pipeline(
        "image-classification",
        model=MODEL_ID,
        revision="v1.0",
        device=-1
    )
    return classifier

# ----------------------------------
# DISEASE ADVISORY DATABASE
# ----------------------------------

ADVISORY = {
    "early blight": {
        "description": "A fungal disease that commonly produces brown lesions with concentric rings on leaves.",
        "actions": [
            "Remove heavily affected leaves where practical.",
            "Avoid overhead irrigation and prolonged leaf wetness.",
            "Maintain suitable spacing and airflow.",
            "Seek local agricultural guidance for registered fungicide options."
        ]
    },
    "late blight": {
        "description": "A potentially destructive disease that can cause rapidly expanding dark lesions.",
        "actions": [
            "Isolate affected plants where possible.",
            "Remove severely infected plant material safely.",
            "Avoid wetting foliage during irrigation.",
            "Contact a local agricultural extension officer promptly."
        ]
    },
    "bacterial spot": {
        "description": "A bacterial disease that may produce dark spots and lesions on leaves and fruits.",
        "actions": [
            "Avoid handling plants when foliage is wet.",
            "Remove severely affected plant material.",
            "Disinfect gardening tools between plants.",
            "Use disease-free planting material."
        ]
    },
    "powdery mildew": {
        "description": "A fungal disease often characterised by white powder-like growth on leaf surfaces.",
        "actions": [
            "Improve air circulation around plants.",
            "Remove severely affected leaves.",
            "Avoid excessive nitrogen fertilisation.",
            "Consult local agricultural guidance for management options."
        ]
    },
    "rust": {
        "description": "A fungal disease that can produce rust-coloured pustules on leaf surfaces.",
        "actions": [
            "Remove heavily infected leaves.",
            "Reduce excess moisture around foliage.",
            "Maintain good plant spacing.",
            "Monitor nearby plants for similar symptoms."
        ]
    },
    "scab": {
        "description": "A plant disease that can cause rough, dark or scabby lesions.",
        "actions": [
            "Remove affected fallen leaves and plant debris.",
            "Maintain good airflow.",
            "Avoid unnecessary overhead watering.",
            "Seek crop-specific management advice."
        ]
    },
    "black rot": {
        "description": "A disease associated with dark lesions and tissue damage.",
        "actions": [
            "Remove infected plant debris.",
            "Use clean planting material.",
            "Avoid prolonged leaf wetness.",
            "Monitor surrounding plants."
        ]
    }
}

DEFAULT_ADVISORY = {
    "description": "The model has identified a possible plant health issue. Further inspection is recommended.",
    "actions": [
        "Inspect both sides of the affected leaves.",
        "Remove severely damaged plant material where appropriate.",
        "Maintain suitable irrigation and plant spacing.",
        "Consult a local agricultural expert before treatment."
    ]
}

# ----------------------------------
# HELPER FUNCTIONS
# ----------------------------------

def parse_prediction(label):
    parts = label.split("___", 1)

    if len(parts) == 2:
        crop = parts[0].replace("_", " ")
        condition = parts[1].replace("_", " ")
    else:
        crop = "Unknown crop"
        condition = label.replace("_", " ")

    return crop.title(), condition.title()


def get_advisory(condition):
    if "healthy" in condition.lower():
        return {
            "description": "The uploaded leaf was classified as healthy by the model.",
            "actions": [
                "Continue regular plant monitoring.",
                "Maintain balanced irrigation.",
                "Provide appropriate nutrition.",
                "Inspect plants regularly for new symptoms."
            ]
        }

    for disease, advice in ADVISORY.items():
        if disease in condition.lower():
            return advice

    return DEFAULT_ADVISORY


def translate_text(text, language):
    language_codes = {
        "English": "en",
        "Hindi": "hi",
        "Kannada": "kn"
    }

    target = language_codes[language]

    if target == "en":
        return text

    return GoogleTranslator(
        source="auto",
        target=target
    ).translate(text)


# ----------------------------------
# SIDEBAR
# ----------------------------------

with st.sidebar:
    st.markdown("# 🌿 AgroVision AI")
    st.caption("Intelligent Crop Health Monitoring")

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Disease Detection",
            "About the Project"
        ]
    )

    st.markdown("---")

    st.caption("Powered by MobileNetV2")
    st.caption("38 PlantVillage categories")


# ----------------------------------
# APPLICATION HEADER
# ----------------------------------

st.markdown(
    '<div class="main-title">AgroVision AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-powered plant disease identification and farmer advisory system</div>',
    unsafe_allow_html=True
)

st.markdown("---")


# ----------------------------------
# DISEASE DETECTION PAGE
# ----------------------------------

if page == "Disease Detection":

    left, right = st.columns([1, 1.3], gap="large")

    with left:
        st.subheader("🌱 Upload Leaf Image")

        uploaded_file = st.file_uploader(
            "Choose a clear image of a plant leaf",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded leaf image",
                use_container_width=True
            )

            analyse = st.button(
                "🔍 Analyse Plant",
                type="primary",
                use_container_width=True
            )
        else:
            st.info("Upload a leaf image to begin diagnosis.")
            analyse = False
            image = None

    with right:
        st.subheader("🧠 AI Diagnosis")

        if uploaded_file and analyse:

            try:
                classifier = load_model()

                with st.spinner("Analysing leaf image..."):
                    predictions = classifier(
                        image,
                        top_k=3
                    )

                best = predictions[0]

                crop, condition = parse_prediction(
                    best["label"]
                )

                confidence = best["score"] * 100

                st.markdown("### Prediction Results")

                metric1, metric2 = st.columns(2)

                metric1.metric("Identified Crop", crop)
                metric2.metric(
                    "Model Confidence",
                    f"{confidence:.1f}%"
                )

                st.markdown("#### Detected Condition")
                st.markdown(f"## {condition}")

                if confidence < 50:
                    st.warning(
                        "Low confidence. Please upload a clearer image "
                        "or seek expert confirmation."
                    )
                else:
                    st.success("Prediction generated successfully.")

                # Confidence gauge
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=confidence,
                    number={"suffix": "%"},
                    title={"text": "Prediction Confidence"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#287A54"},
                        "steps": [
                            {"range": [0, 50], "color": "#FCE5DF"},
                            {"range": [50, 75], "color": "#F9EDC9"},
                            {"range": [75, 100], "color": "#DCEEDF"}
                        ]
                    }
                ))

                fig.update_layout(
                    height=250,
                    margin=dict(t=45, b=15, l=25, r=25)
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                # Top 3 predictions
                st.markdown("#### Alternative Predictions")

                prediction_df = pd.DataFrame([
                    {
                        "Condition": parse_prediction(p["label"])[1],
                        "Confidence (%)": round(p["score"] * 100, 2)
                    }
                    for p in predictions
                ])

                st.dataframe(
                    prediction_df,
                    use_container_width=True,
                    hide_index=True
                )

                # Advisory
                advice = get_advisory(condition)

                st.markdown("---")
                st.markdown("### 🌾 Farmer Advisory")

                st.write(advice["description"])

                for item in advice["actions"]:
                    st.markdown(f"- {item}")

                # Language selection
                st.markdown("#### Advisory Language")

                language = st.selectbox(
                    "Select language",
                    ["English", "Hindi", "Kannada"]
                )

                if language != "English":
                    try:
                        translated = translate_text(
                            advice["description"] + "\n\n" +
                            "\n".join(advice["actions"]),
                            language
                        )
                        st.info(translated)
                    except Exception:
                        st.error("Translation unavailable. Please try again.")

                # Download report
                report = f"""
AGROVISION AI - PLANT HEALTH REPORT

Date: {datetime.now().strftime("%d-%m-%Y %H:%M")}

Crop: {crop}
Predicted condition: {condition}
Model confidence: {confidence:.2f}%

Description:
{advice["description"]}

General advisory:
{chr(10).join("- " + x for x in advice["actions"])}

Note:
This is an AI-generated screening result, not a confirmed
plant pathology diagnosis. Consult an agricultural expert
before making treatment decisions.
"""

                st.download_button(
                    "⬇️ Download Diagnosis Report",
                    data=report,
                    file_name="AgroVision_Diagnosis_Report.txt",
                    mime="text/plain",
                    use_container_width=True
                )

                # Session history
                if "history" not in st.session_state:
                    st.session_state.history = []

                st.session_state.history.append({
                    "Date": datetime.now().strftime("%d-%m-%Y %H:%M"),
                    "Crop": crop,
                    "Condition": condition,
                    "Confidence": round(confidence, 2)
                })

            except Exception as error:
                st.error(f"Prediction error: {error}")

    # History
    if "history" in st.session_state and st.session_state.history:
        st.markdown("---")
        st.subheader("📊 Recent Scan History")

        history_df = pd.DataFrame(st.session_state.history)

        st.dataframe(
            history_df.iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Scan History",
            data=history_df.to_csv(index=False),
            file_name="AgroVision_Scan_History.csv",
            mime="text/csv"
        )


# ----------------------------------
# ABOUT PAGE
# ----------------------------------

elif page == "About the Project":

    st.subheader("About AgroVision AI")

    st.write("""
    AgroVision AI is an artificial intelligence-based plant
    disease identification and farmer advisory platform.

    It uses a MobileNetV2 image classification model to identify
    plant health categories from uploaded leaf photographs.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric("Classification Categories", "38")
    col2.metric("Crop Types", "14")
    col3.metric("Model", "MobileNetV2")

    st.markdown("### Core Features")

    st.markdown("""
    - Image-based plant disease identification
    - Confidence score and alternative predictions
    - General disease management recommendations
    - Kannada, Hindi and English advisory translation
    - Downloadable diagnosis reports
    - Scan history and data export
    """)

    st.markdown("### Model and Dataset")

    st.write("""
    The application uses a publicly hosted MobileNetV2 model
    fine-tuned on PlantVillage. Its predictions are limited to
    the categories represented in that dataset.
    """)

    st.caption(
        "Research prototype. Results should be independently "
        "validated using field images before practical agricultural use."
    )


# ----------------------------------
# FOOTER
# ----------------------------------

st.markdown("---")

st.caption(
    "AgroVision AI | AI-powered agricultural screening | "
    "Academic PBL prototype"
)
