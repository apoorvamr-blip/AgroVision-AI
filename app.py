
import streamlit as st
import torch
import pandas as pd
import plotly.graph_objects as go

from PIL import Image
from transformers import pipeline
from deep_translator import GoogleTranslator
from datetime import datetime


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AgroVision AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_ID = "neghani/plantvillage-mobilenetv2"
CONFIDENCE_THRESHOLD = 50


# =========================================================
# 2. PREMIUM DESIGN
# =========================================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #F5F7F1;
}

[data-testid="stAppViewContainer"] {
    background-color: #F5F7F1;
}

[data-testid="stMain"] {
    background-color: #F5F7F1;
}

/* Main headings */
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4 {
    color: #173F32 !important;
}

/* Main text */
[data-testid="stMain"] p,
[data-testid="stMain"] label,
[data-testid="stMain"] li {
    color: #344C3E;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #173F32;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* Header */
[data-testid="stHeader"] {
    background-color: #F5F7F1;
}

/* Main title */
.main-title {
    color: #173F32 !important;
    font-size: 43px;
    font-weight: 800;
    letter-spacing: -1.5px;
    margin-bottom: 5px;
}

.subtitle {
    color: #64766B !important;
    font-size: 16px;
    margin-bottom: 25px;
}

/* Section headings */
.section-heading {
    color: #173F32 !important;
    font-size: 22px;
    font-weight: 700;
    margin-bottom: 15px;
}

/* Cards */
.agro-card {
    background-color: #FFFFFF;
    border: 1px solid #DFE8DD;
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 15px;
}

/* Upload widget */
[data-testid="stFileUploader"] {
    background-color: #FFFFFF;
    border: 1px dashed #8AA994;
    border-radius: 14px;
    padding: 15px;
}

/* Buttons */
.stButton > button {
    background-color: #287A54;
    color: #FFFFFF !important;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    min-height: 44px;
}

.stButton > button:hover {
    background-color: #173F32;
    color: #FFFFFF !important;
}

/* Download buttons */
.stDownloadButton > button {
    background-color: #173F32;
    color: #FFFFFF !important;
    border-radius: 10px;
    font-weight: 600;
}

/* Metrics */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #DFE8DD;
    padding: 16px;
    border-radius: 13px;
}

/* Alerts */
[data-testid="stAlert"] {
    background-color: #E8EFE6 !important;
    border-radius: 12px;
}

[data-testid="stAlert"] * {
    color: #203A2E !important;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    background-color: #FFFFFF;
    border-radius: 12px;
}

/* Dividers */
hr {
    border-color: #DCE6DA;
}

/* Footer */
.footer {
    text-align: center;
    color: #718078;
    font-size: 12px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. LOAD AI MODEL
# =========================================================

@st.cache_resource(show_spinner=False)
def load_model():

    device = 0 if torch.cuda.is_available() else -1

    classifier = pipeline(
        task="image-classification",
        model=MODEL_ID,
        device=device
    )

    return classifier


# =========================================================
# 4. DISEASE ADVISORY DATABASE
# =========================================================

ADVISORY = {

    "early blight": {
        "description":
        "Early blight is a fungal disease that commonly produces "
        "brown lesions with concentric rings on leaves.",

        "actions": [
            "Remove heavily affected leaves where practical.",
            "Avoid overhead irrigation.",
            "Maintain sufficient spacing between plants.",
            "Improve airflow around the crop.",
            "Consult an agricultural expert for suitable management."
        ]
    },

    "late blight": {
        "description":
        "Late blight is a potentially destructive disease that "
        "can cause rapidly expanding dark lesions.",

        "actions": [
            "Inspect nearby plants for similar symptoms.",
            "Remove severely infected plant material safely.",
            "Avoid prolonged leaf wetness.",
            "Maintain good field sanitation.",
            "Seek prompt agricultural extension advice."
        ]
    },

    "bacterial spot": {
        "description":
        "Bacterial spot may cause dark lesions on leaves, stems "
        "and fruits.",

        "actions": [
            "Avoid handling plants when leaves are wet.",
            "Remove severely affected plant material.",
            "Disinfect tools between plants.",
            "Use healthy planting material.",
            "Monitor neighbouring plants."
        ]
    },

    "powdery mildew": {
        "description":
        "Powdery mildew is a fungal disease characterised by "
        "white powder-like growth on plant surfaces.",

        "actions": [
            "Improve air circulation.",
            "Remove severely affected leaves.",
            "Avoid excessive nitrogen fertilisation.",
            "Monitor disease spread.",
            "Seek crop-specific management guidance."
        ]
    },

    "rust": {
        "description":
        "Rust is a fungal disease that can produce orange, "
        "yellow or brown pustules on leaf surfaces.",

        "actions": [
            "Inspect both sides of leaves.",
            "Remove severely infected leaves.",
            "Improve plant spacing.",
            "Monitor nearby plants.",
            "Seek local crop protection advice."
        ]
    },

    "black rot": {
        "description":
        "Black rot is a plant disease associated with dark "
        "lesions and tissue damage.",

        "actions": [
            "Remove infected plant debris.",
            "Use healthy planting material.",
            "Avoid prolonged leaf wetness.",
            "Monitor surrounding plants.",
            "Consult a crop specialist."
        ]
    },

    "leaf mold": {
        "description":
        "Leaf mold is commonly associated with fungal growth "
        "and discolouration on leaf surfaces.",

        "actions": [
            "Improve greenhouse or field ventilation.",
            "Avoid excessive moisture.",
            "Remove severely affected leaves.",
            "Monitor humidity conditions."
        ]
    },

    "septoria leaf spot": {
        "description":
        "Septoria leaf spot produces small circular lesions "
        "that may develop darker margins.",

        "actions": [
            "Remove infected lower leaves.",
            "Avoid overhead watering.",
            "Clear infected plant debris.",
            "Maintain adequate plant spacing."
        ]
    }
}


HEALTHY_ADVISORY = {
    "description":
    "The uploaded leaf has been classified as healthy by the AI model.",

    "actions": [
        "Continue regular plant monitoring.",
        "Maintain balanced irrigation.",
        "Provide appropriate plant nutrition.",
        "Inspect crops regularly for new symptoms."
    ]
}


DEFAULT_ADVISORY = {
    "description":
    "The AI model has identified a possible plant health "
    "condition. Additional visual inspection is recommended.",

    "actions": [
        "Inspect both sides of the affected leaves.",
        "Observe whether symptoms are spreading.",
        "Maintain suitable irrigation and plant spacing.",
        "Remove severely damaged plant material where appropriate.",
        "Consult a local agricultural expert before treatment."
    ]
}


# =========================================================
# 5. HELPER FUNCTIONS
# =========================================================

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

    condition_lower = condition.lower()

    if "healthy" in condition_lower:
        return HEALTHY_ADVISORY

    for disease, advice in ADVISORY.items():

        if disease in condition_lower:
            return advice

    return DEFAULT_ADVISORY


# =========================================================
# 6. BATCH TRANSLATION WITH CACHING
# =========================================================

@st.cache_data(ttl=86400, show_spinner=False)
def translate_advisory(description, actions, language):

    language_codes = {
        "English": "en",
        "Hindi": "hi",
        "Kannada": "kn"
    }

    if language == "English":
        return description, list(actions)

    target = language_codes[language]

    # Combine description and actions into one batch
    texts = [description] + list(actions)

    translator = GoogleTranslator(
        source="auto",
        target=target
    )

    translated = translator.translate_batch(texts)

    if not translated or len(translated) != len(texts):
        raise ValueError("Incomplete translation received.")

    translated_description = translated[0]
    translated_actions = translated[1:]

    return translated_description, translated_actions


# =========================================================
# 7. GENERATE DIAGNOSIS REPORT
# =========================================================

def create_report(crop, condition, confidence, advice):

    report = f"""
AGROVISION AI
PLANT HEALTH DIAGNOSIS REPORT

Date:
{datetime.now().strftime("%d-%m-%Y %H:%M")}

-------------------------------------

IDENTIFICATION

Crop: {crop}

Predicted condition: {condition}

Model confidence: {confidence:.2f}%

-------------------------------------

DESCRIPTION

{advice["description"]}

-------------------------------------

GENERAL FARMER ADVISORY

"""

    for item in advice["actions"]:
        report += "\n- " + item

    report += """

-------------------------------------

IMPORTANT DISCLAIMER

This report is generated by an AI image classification
system. It is intended for preliminary screening only.

Model confidence is not a guarantee of diagnostic accuracy.
Plant diseases may have similar visual symptoms.

Consult a qualified agricultural expert before making
plant treatment decisions.
"""

    return report


# =========================================================
# 8. SESSION STATE
# =========================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "diagnosis" not in st.session_state:
    st.session_state.diagnosis = None


# =========================================================
# 9. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("# 🌿 AgroVision AI")

    st.caption("Intelligent Crop Health Monitoring")

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Disease Detection",
            "Scan History",
            "About the Project"
        ]
    )

    st.markdown("---")

    st.markdown("### SYSTEM INFORMATION")

    st.caption("Architecture: MobileNetV2")
    st.caption("Classification categories: 38")
    st.caption("Crop types: 14")

    st.markdown("---")

    st.caption("Academic PBL Prototype")


# =========================================================
# 10. MAIN HEADER
# =========================================================

st.markdown(
    '<div class="main-title">AgroVision AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered plant disease identification and farmer advisory system'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# =========================================================
# 11. DISEASE DETECTION
# =========================================================

if page == "Disease Detection":

    left, right = st.columns(
        [1, 1.3],
        gap="large"
    )

    with left:

        st.markdown(
            '<div class="section-heading">'
            '🌱 Upload Leaf Image'
            '</div>',
            unsafe_allow_html=True
        )

        uploaded_file = st.file_uploader(
            "Choose a clear plant leaf photograph",
            type=["jpg", "jpeg", "png"],
            help="Upload one clear leaf image at a time."
        )

        image = None

        if uploaded_file is not None:

            try:

                image = Image.open(uploaded_file).convert("RGB")

                st.image(
                    image,
                    caption="Uploaded plant leaf",
                    width="stretch"
                )

            except Exception:

                st.error("Unable to read this image.")

        analyse = st.button(
            "🔍 Analyse Plant",
            type="primary",
            width="stretch",
            disabled=image is None
        )

        st.caption(
            "For better results, upload a clear, well-lit "
            "image of a single leaf."
        )

    # -----------------------------------------
    # RUN PREDICTION
    # -----------------------------------------

    if analyse and image is not None:

        try:

            with st.spinner(
                "Loading AI model and analysing leaf..."
            ):

                classifier = load_model()

                predictions = classifier(
                    image,
                    top_k=3
                )

            best = predictions[0]

            crop, condition = parse_prediction(best["label"])

            confidence = best["score"] * 100

            advice = get_advisory(condition)

            st.session_state.diagnosis = {
                "crop": crop,
                "condition": condition,
                "confidence": confidence,
                "predictions": predictions,
                "advice": advice
            }

            st.session_state.history.append({
                "Date": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
                "Crop": crop,
                "Condition": condition,
                "Confidence (%)": round(confidence, 2)
            })

        except Exception as error:

            st.error("Unable to analyse this image.")
            st.exception(error)

    # -----------------------------------------
    # DISPLAY DIAGNOSIS
    # -----------------------------------------

    with right:

        st.markdown(
            '<div class="section-heading">'
            '🧠 AI Diagnosis'
            '</div>',
            unsafe_allow_html=True
        )

        result = st.session_state.diagnosis

        if result is None:

            st.info(
                "Upload a leaf image and click Analyse Plant "
                "to view the AI diagnosis."
            )

        else:

            crop = result["crop"]
            condition = result["condition"]
            confidence = result["confidence"]
            predictions = result["predictions"]
            advice = result["advice"]

            st.success("Image analysis completed.")

            metric1, metric2 = st.columns(2)

            metric1.metric(
                "Identified Crop",
                crop
            )

            metric2.metric(
                "Model Confidence",
                f"{confidence:.1f}%"
            )

            st.markdown("### Detected Condition")

            st.markdown(f"## {condition}")

            if confidence < CONFIDENCE_THRESHOLD:

                st.warning(
                    "Low confidence prediction. Upload a clearer "
                    "photograph or seek expert confirmation."
                )

            else:

                st.success(
                    "Prediction confidence is above the "
                    "configured screening threshold."
                )

            # Confidence gauge

            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=confidence,
                    number={"suffix": "%"},
                    title={"text": "Model Confidence"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#287A54"},
                        "steps": [
                            {
                                "range": [0, 50],
                                "color": "#F5D9D2"
                            },
                            {
                                "range": [50, 75],
                                "color": "#F4E8BD"
                            },
                            {
                                "range": [75, 100],
                                "color": "#DCEBDD"
                            }
                        ]
                    }
                )
            )

            fig.update_layout(
                height=260,
                paper_bgcolor="#F5F7F1",
                plot_bgcolor="#F5F7F1",
                font_color="#173F32",
                margin=dict(
                    t=45,
                    b=10,
                    l=25,
                    r=25
                )
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

            # Top three predictions

            st.markdown("### Alternative Predictions")

            prediction_data = []

            for prediction in predictions:

                predicted_crop, predicted_condition = (
                    parse_prediction(prediction["label"])
                )

                prediction_data.append({
                    "Crop": predicted_crop,
                    "Condition": predicted_condition,
                    "Confidence (%)": round(
                        prediction["score"] * 100,
                        2
                    )
                })

            prediction_df = pd.DataFrame(prediction_data)

            st.dataframe(
                prediction_df,
                width="stretch",
                hide_index=True
            )

            # -------------------------------------
            # MULTILINGUAL FARMER ADVISORY
            # -------------------------------------

            st.divider()

            st.markdown("### 🌾 Farmer Advisory")

            language = st.selectbox(
                "Select your preferred language",
                ["English", "Hindi", "Kannada"],
                key="advisory_language"
            )

            try:

                with st.spinner(
                    f"Preparing advisory in {language}..."
                ):

                    translated_description, translated_actions = (
                        translate_advisory(
                            advice["description"],
                            tuple(advice["actions"]),
                            language
                        )
                    )

                st.success(
                    f"Advisory available in {language}"
                )

                st.markdown("#### Description")

                st.write(translated_description)

                st.markdown("#### Recommended Actions")

                for item in translated_actions:
                    st.markdown(f"- {item}")

            except Exception as error:

                st.error(
                    "Translation service is temporarily unavailable."
                )

                st.caption(
                    "The original English advisory remains available. "
                    "Please try again later."
                )

                with st.expander("Technical details"):
                    st.code(str(error))

            # -------------------------------------
            # DOWNLOAD REPORT
            # -------------------------------------

            st.divider()

            report = create_report(
                crop,
                condition,
                confidence,
                advice
            )

            st.download_button(
                "⬇️ Download Diagnosis Report",
                data=report,
                file_name="AgroVision_Diagnosis_Report.txt",
                mime="text/plain",
                width="stretch"
            )


# =========================================================
# 12. SCAN HISTORY
# =========================================================

elif page == "Scan History":

    st.markdown("## 📊 Scan History")

    if not st.session_state.history:

        st.info(
            "No scans have been recorded in this session yet."
        )

    else:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df.iloc[::-1],
            width="stretch",
            hide_index=True
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Total Scans",
            len(history_df)
        )

        col2.metric(
            "Unique Crops",
            history_df["Crop"].nunique()
        )

        st.download_button(
            "⬇️ Export Scan History",
            data=history_df.to_csv(index=False),
            file_name="AgroVision_Scan_History.csv",
            mime="text/csv",
            width="stretch"
        )

        if st.button("Clear Scan History"):

            st.session_state.history = []
            st.session_state.diagnosis = None

            st.rerun()


# =========================================================
# 13. ABOUT THE PROJECT
# =========================================================

elif page == "About the Project":

    st.markdown("## 🌿 About AgroVision AI")

    st.write("""
    AgroVision AI is an artificial intelligence-based plant
    disease identification and farmer advisory platform.

    The application uses a MobileNetV2 image classification
    model to analyse uploaded leaf photographs and identify
    possible plant health conditions.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric("Classification Categories", "38")
    col2.metric("Crop Types", "14")
    col3.metric("AI Architecture", "MobileNetV2")

    st.divider()

    st.markdown("### Core Features")

    st.markdown("""
    - AI-based plant disease identification
    - Top-three prediction results
    - Model confidence visualisation
    - Crop identification
    - Farmer advisory recommendations
    - English, Hindi and Kannada translation
    - Downloadable diagnosis reports
    - Scan history and CSV export
    """)

    st.divider()

    st.markdown("### Technology Stack")

    st.write("""
    Python, PyTorch, MobileNetV2, Hugging Face Transformers,
    Streamlit, Plotly, Pandas and Deep Translator.
    """)

    st.markdown("### Model Information")

    st.write(
        "Model: neghani/plantvillage-mobilenetv2"
    )

    st.markdown(
        "[View model documentation](https://huggingface.co/"
        "neghani/plantvillage-mobilenetv2)"
    )

    st.warning("""
    This is an academic research prototype.
    The model uses PlantVillage categories and may not
    generalise reliably to real-world field photographs.
    AI predictions are not confirmed diagnoses.
    Consult agricultural experts before treatment decisions.
    """)


# =========================================================
# 14. FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        🌿 AgroVision AI |
        Intelligent Crop Health Monitoring |
        Academic PBL Prototype
    </div>
    """,
    unsafe_allow_html=True
)
