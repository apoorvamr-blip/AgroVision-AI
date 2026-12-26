
import streamlit as st
import torch
import pandas as pd
import plotly.graph_objects as go

from PIL import Image
from transformers import pipeline
from deep_translator import MyMemoryTranslator
from datetime import datetime


# ============================================================
# AGROVISION AI 2.0
# AI-powered Plant Disease Screening and Farmer Advisory
# ============================================================

import streamlit as st
import pandas as pd
import plotly.express as px

import hashlib
from io import BytesIO
from datetime import datetime

from PIL import Image, UnidentifiedImageError
from transformers import pipeline


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AgroVision AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_ID = "neghani/plantvillage-mobilenetv2"
CONFIDENCE_THRESHOLD = 0.50
MAX_IMAGE_SIZE_MB = 10


# ============================================================
# 2. CUSTOM DESIGN
# ============================================================

st.markdown("""
<style>

.stApp {
    background: #F4F7F1;
}

[data-testid="stHeader"] {
    background: #F4F7F1;
}

[data-testid="stSidebar"] {
    background: #173F32;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #173F32;
    letter-spacing: -1px;
    margin-bottom: 0;
}

.subtitle {
    color: #64766B;
    font-size: 16px;
    margin-top: 4px;
    margin-bottom: 22px;
}

.section-title {
    font-size: 23px;
    font-weight: 750;
    color: #173F32;
}

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #DCE7DC;
    padding: 17px;
    border-radius: 14px;
}

[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 1px dashed #8BA994;
    border-radius: 14px;
    padding: 14px;
}

.stButton > button {
    background: #287A54;
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 650;
    min-height: 43px;
}

.stButton > button:hover {
    background: #173F32;
    color: white;
}

.stDownloadButton > button {
    background: #173F32;
    color: white;
    border-radius: 10px;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

.footer {
    color: #718078;
    font-size: 12px;
    text-align: center;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. SESSION STATE
# ============================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "diagnosis" not in st.session_state:
    st.session_state.diagnosis = None

if "last_image_hash" not in st.session_state:
    st.session_state.last_image_hash = None


# ============================================================
# 4. LOAD MODEL
# ============================================================

@st.cache_resource(show_spinner=False)
def load_model():

    # CPU inference is more compatible with Streamlit Cloud.
    classifier = pipeline(
        task="image-classification",
        model=MODEL_ID,
        revision="main",
        device=-1
    )

    return classifier


# ============================================================
# 5. IMAGE VALIDATION
# ============================================================

def validate_image(image_bytes):

    if len(image_bytes) > MAX_IMAGE_SIZE_MB * 1024 * 1024:
        return False, "Image exceeds the 10 MB upload limit."

    try:
        image = Image.open(BytesIO(image_bytes))
        image.verify()

        image = Image.open(BytesIO(image_bytes)).convert("RGB")

        width, height = image.size

        if width < 128 or height < 128:
            return False, "Image resolution is too small. Upload a clearer image."

        if width > 8000 or height > 8000:
            return False, "Image dimensions are too large."

        return True, image

    except (UnidentifiedImageError, OSError, ValueError):
        return False, "The uploaded file is not a valid image."


# ============================================================
# 6. PREDICTION LABEL PROCESSING
# ============================================================

def parse_prediction(label):

    parts = label.split("___", 1)

    if len(parts) == 2:
        crop = parts[0].replace("_", " ")
        condition = parts[1].replace("_", " ")
    else:
        crop = "Unknown crop"
        condition = label.replace("_", " ")

    return crop.title(), condition.title()


# ============================================================
# 7. OFFLINE MULTILINGUAL ADVISORY
# ============================================================

# These translations are stored locally.
# They do not depend on Google or MyMemory.

ADVISORY_TEXT = {

    "English": {

        "disease_title": "Possible plant disease detected",

        "disease_description":
        "The AI model has identified a possible plant health condition. "
        "This is a preliminary image-based prediction, not a confirmed diagnosis.",

        "healthy_title": "Healthy classification",

        "healthy_description":
        "The AI model has classified this leaf as healthy. "
        "Continue regular crop monitoring because early symptoms may not be visible.",

        "actions": [
            "Inspect both sides of the leaves regularly.",
            "Avoid excessive irrigation and prolonged leaf wetness.",
            "Maintain appropriate spacing and air circulation.",
            "Remove severely affected plant material where appropriate.",
            "Consult a local agricultural expert before applying treatments."
        ],

        "healthy_actions": [
            "Continue regular crop monitoring.",
            "Maintain balanced irrigation.",
            "Provide suitable plant nutrition.",
            "Inspect new leaves for emerging symptoms."
        ],

        "disclaimer":
        "AI predictions are preliminary. Confirm the condition with a qualified agricultural expert."
    },

    "Hindi": {

        "disease_title": "पौधे में संभावित रोग की पहचान",

        "disease_description":
        "AI मॉडल ने पौधे के स्वास्थ्य से जुड़ी एक संभावित समस्या की पहचान की है। "
        "यह केवल तस्वीर पर आधारित प्रारंभिक अनुमान है, निश्चित निदान नहीं।",

        "healthy_title": "पत्ती स्वस्थ वर्गीकृत की गई",

        "healthy_description":
        "AI मॉडल ने इस पत्ती को स्वस्थ वर्गीकृत किया है। "
        "नियमित रूप से फसल की निगरानी करते रहें क्योंकि शुरुआती लक्षण दिखाई नहीं भी दे सकते हैं।",

        "actions": [
            "पत्तियों के दोनों तरफ नियमित रूप से जांच करें।",
            "अधिक सिंचाई और पत्तियों पर लंबे समय तक नमी रहने से बचें।",
            "पौधों के बीच उचित दूरी और हवा का संचार बनाए रखें।",
            "जहां उचित हो, गंभीर रूप से प्रभावित पौधों के हिस्सों को हटा दें।",
            "उपचार करने से पहले स्थानीय कृषि विशेषज्ञ से सलाह लें।"
        ],

        "healthy_actions": [
            "फसल की नियमित निगरानी करते रहें।",
            "संतुलित सिंचाई बनाए रखें।",
            "पौधों को उचित पोषण दें।",
            "नई पत्तियों में लक्षणों की जांच करें।"
        ],

        "disclaimer":
        "AI का परिणाम केवल प्रारंभिक अनुमान है। योग्य कृषि विशेषज्ञ से इसकी पुष्टि करें।"
    },

    "Kannada": {

        "disease_title": "ಸಸ್ಯದಲ್ಲಿ ಸಂಭವನೀಯ ರೋಗ ಪತ್ತೆ",

        "disease_description":
        "AI ಮಾದರಿಯು ಸಸ್ಯದ ಆರೋಗ್ಯಕ್ಕೆ ಸಂಬಂಧಿಸಿದ ಸಂಭವನೀಯ ಸಮಸ್ಯೆಯನ್ನು ಗುರುತಿಸಿದೆ. "
        "ಇದು ಚಿತ್ರದ ಆಧಾರದ ಮೇಲಿನ ಪ್ರಾಥಮಿಕ ಊಹೆ ಮಾತ್ರ, ಖಚಿತ ರೋಗನಿರ್ಣಯವಲ್ಲ.",

        "healthy_title": "ಸಸ್ಯದ ಎಲೆ ಆರೋಗ್ಯಕರವಾಗಿದೆ ಎಂದು ವರ್ಗೀಕರಿಸಲಾಗಿದೆ",

        "healthy_description":
        "AI ಮಾದರಿಯು ಈ ಎಲೆಯನ್ನು ಆರೋಗ್ಯಕರವೆಂದು ವರ್ಗೀಕರಿಸಿದೆ. "
        "ಆರಂಭಿಕ ಲಕ್ಷಣಗಳು ಕಾಣಿಸದಿರಬಹುದು, ಆದ್ದರಿಂದ ಬೆಳೆಗಳನ್ನು ನಿಯಮಿತವಾಗಿ ಪರಿಶೀಲಿಸಿ.",

        "actions": [
            "ಎಲೆಗಳ ಎರಡೂ ಬದಿಗಳನ್ನು ನಿಯಮಿತವಾಗಿ ಪರಿಶೀಲಿಸಿ.",
            "ಅತಿಯಾದ ನೀರಾವರಿ ಮತ್ತು ಎಲೆಗಳ ಮೇಲೆ ದೀರ್ಘಕಾಲ ತೇವಾಂಶ ಇರುವುದನ್ನು ತಪ್ಪಿಸಿ.",
            "ಸಸ್ಯಗಳ ನಡುವೆ ಸರಿಯಾದ ಅಂತರ ಮತ್ತು ಗಾಳಿಯ ಸಂಚಾರವನ್ನು ಕಾಪಾಡಿ.",
            "ಅಗತ್ಯವಿದ್ದಲ್ಲಿ ತೀವ್ರವಾಗಿ ಬಾಧಿತ ಸಸ್ಯ ಭಾಗಗಳನ್ನು ತೆಗೆದುಹಾಕಿ.",
            "ಚಿಕಿತ್ಸೆ ನೀಡುವ ಮೊದಲು ಸ್ಥಳೀಯ ಕೃಷಿ ತಜ್ಞರನ್ನು ಸಂಪರ್ಕಿಸಿ."
        ],

        "healthy_actions": [
            "ಬೆಳೆಗಳನ್ನು ನಿಯಮಿತವಾಗಿ ಪರಿಶೀಲಿಸಿ.",
            "ಸಮತೋಲಿತ ನೀರಾವರಿಯನ್ನು ಕಾಪಾಡಿ.",
            "ಸಸ್ಯಗಳಿಗೆ ಸೂಕ್ತ ಪೋಷಕಾಂಶಗಳನ್ನು ಒದಗಿಸಿ.",
            "ಹೊಸ ಎಲೆಗಳಲ್ಲಿ ರೋಗಲಕ್ಷಣಗಳನ್ನು ಗಮನಿಸಿ."
        ],

        "disclaimer":
        "AI ಫಲಿತಾಂಶವು ಪ್ರಾಥಮಿಕ ಊಹೆ ಮಾತ್ರ. ಅರ್ಹ ಕೃಷಿ ತಜ್ಞರಿಂದ ದೃಢೀಕರಿಸಿಕೊಳ್ಳಿ."
    }
}


def get_advisory(condition, language):

    content = ADVISORY_TEXT[language]

    is_healthy = "healthy" in condition.lower()

    if is_healthy:

        return {
            "title": content["healthy_title"],
            "description": content["healthy_description"],
            "actions": content["healthy_actions"],
            "disclaimer": content["disclaimer"]
        }

    return {
        "title": content["disease_title"],
        "description": content["disease_description"],
        "actions": content["actions"],
        "disclaimer": content["disclaimer"]
    }


# ============================================================
# 8. GENERATE REPORT
# ============================================================

def generate_report(result, language):

    advisory = get_advisory(
        result["condition"],
        language
    )

    report = f"""
AGROVISION AI
PLANT HEALTH SCREENING REPORT

Date:
{result["date"]}

------------------------------------

CROP
{result["crop"]}

PREDICTED CONDITION
{result["condition"]}

MODEL CONFIDENCE
{result["confidence"]:.2f}%

------------------------------------

ADVISORY LANGUAGE
{language}

{advisory["title"]}

{advisory["description"]}

RECOMMENDED ACTIONS

"""

    for action in advisory["actions"]:
        report += "- " + action + "\n"

    report += f"""

DISCLAIMER

{advisory["disclaimer"]}

The model is based on PlantVillage categories.
Its predictions may not generalise to all real-world
field conditions.

This report is intended for preliminary screening only.
"""

    return report


# ============================================================
# 9. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown("# 🌿 AgroVision AI")

    st.caption("Intelligent Crop Health Monitoring")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Disease Detection",
            "Scan History",
            "About"
        ]
    )

    st.divider()

    st.markdown("### SYSTEM")

    st.caption("Architecture: MobileNetV2")
    st.caption("Known classes: 38")
    st.caption("Crop categories: 14")
    st.caption("Inference: CPU")

    st.divider()

    st.caption("Academic PBL Prototype")


# ============================================================
# 10. APPLICATION HEADER
# ============================================================

st.markdown(
    '<div class="main-title">AgroVision AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered plant disease screening and multilingual farmer advisory'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# 11. DASHBOARD
# ============================================================

if page == "Dashboard":

    st.markdown("## Overview")

    history = st.session_state.history

    total_scans = len(history)

    if total_scans > 0:

        history_df = pd.DataFrame(history)

        unique_crops = history_df["Crop"].nunique()

        disease_scans = (
            history_df["Condition"]
            .str.lower()
            .str.contains("healthy")
            .eq(False)
            .sum()
        )

        average_confidence = history_df["Confidence (%)"].mean()

    else:

        unique_crops = 0
        disease_scans = 0
        average_confidence = 0

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total scans", total_scans)
    c2.metric("Crops identified", unique_crops)
    c3.metric("Possible disease scans", disease_scans)
    c4.metric("Average confidence", f"{average_confidence:.1f}%")

    st.divider()

    left, right = st.columns(2)

    with left:

        st.markdown("### Recent activity")

        if total_scans == 0:

            st.info("Your scan activity will appear here.")

        else:

            st.dataframe(
                history_df.tail(5).iloc[::-1],
                use_container_width=True,
                hide_index=True
            )

    with right:

        st.markdown("### Crop distribution")

        if total_scans == 0:

            st.info("No crop data available yet.")

        else:

            crop_counts = (
                history_df["Crop"]
                .value_counts()
                .reset_index()
            )

            crop_counts.columns = ["Crop", "Scans"]

            fig = px.pie(
                crop_counts,
                names="Crop",
                values="Scans",
                hole=0.55
            )

            fig.update_layout(
                paper_bgcolor="#F4F7F1",
                font_color="#173F32",
                margin=dict(t=20, b=20, l=10, r=10)
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    st.divider()

    st.markdown("### Get started")

    st.write(
        "Upload a clear leaf photograph to identify a possible "
        "plant health condition and generate a farmer advisory."
    )

    if st.button("Start disease detection", type="primary"):
        st.session_state.navigate_to_detection = True
        st.rerun()


# ============================================================
# 12. DISEASE DETECTION
# ============================================================

elif page == "Disease Detection":

    st.markdown("## 🌱 Plant Disease Detection")

    left, right = st.columns(
        [1, 1.25],
        gap="large"
    )

    with left:

        st.markdown("### Upload leaf image")

        uploaded_file = st.file_uploader(
            "Choose a JPG or PNG image",
            type=["jpg", "jpeg", "png"],
            help="Upload one clear leaf photograph, preferably in daylight."
        )

        image = None
        image_bytes = None
        image_hash = None

        if uploaded_file is not None:

            image_bytes = uploaded_file.getvalue()

            valid, validation_result = validate_image(image_bytes)

            if valid:

                image = validation_result

                image_hash = hashlib.sha256(
                    image_bytes
                ).hexdigest()

                st.image(
                    image,
                    caption="Uploaded leaf image",
                    use_container_width=True
                )

            else:

                st.error(validation_result)

        analyse = st.button(
            "🔍 Analyse plant",
            type="primary",
            use_container_width=True,
            disabled=image is None
        )

        st.caption(
            "For best results, use a single leaf, clear focus, "
            "natural light and a visible leaf surface."
        )

    # ----------------------------------------
    # PREDICTION
    # ----------------------------------------

    if analyse and image is not None:

        try:

            with st.spinner(
                "Loading AI model and analysing the leaf..."
            ):

                classifier = load_model()

                predictions = classifier(
                    image,
                    top_k=3
                )

            best = predictions[0]

            crop, condition = parse_prediction(
                best["label"]
            )

            confidence = best["score"] * 100

            now = datetime.now().strftime(
                "%d-%m-%Y %H:%M:%S"
            )

            result = {
                "crop": crop,
                "condition": condition,
                "confidence": confidence,
                "predictions": predictions,
                "date": now,
                "image_hash": image_hash
            }

            st.session_state.diagnosis = result

            # Avoid duplicate history entries on reruns.
            if image_hash != st.session_state.last_image_hash:

                st.session_state.history.append({
                    "Date": now,
                    "Crop": crop,
                    "Condition": condition,
                    "Confidence (%)": round(confidence, 2)
                })

                st.session_state.last_image_hash = image_hash

            st.success("Image analysis completed.")

        except Exception as error:

            st.error("The AI model could not analyse this image.")

            with st.expander("Technical details"):
                st.exception(error)

    # ----------------------------------------
    # DIAGNOSIS DISPLAY
    # ----------------------------------------

    with right:

        st.markdown("### AI diagnosis")

        result = st.session_state.diagnosis

        if result is None:

            st.info(
                "Your diagnosis will appear here after image analysis."
            )

        else:

            crop = result["crop"]
            condition = result["condition"]
            confidence = result["confidence"]

            m1, m2 = st.columns(2)

            m1.metric("Identified crop", crop)

            m2.metric(
                "Model confidence",
                f"{confidence:.1f}%"
            )

            st.markdown("### Predicted condition")

            st.subheader(condition)

            if confidence < CONFIDENCE_THRESHOLD:

                st.warning(
                    "The model is uncertain about this image. "
                    "Please upload a clearer photograph or seek expert confirmation."
                )

            else:

                st.info(
                    "The model has returned a prediction above the "
                    "configured screening threshold. This is not a confirmed diagnosis."
                )

            # CONFIDENCE CHART

            import plotly.graph_objects as go

            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=confidence,
                    number={"suffix": "%"},
                    title={"text": "Prediction confidence"},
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

            gauge.update_layout(
                height=250,
                paper_bgcolor="#F4F7F1",
                font_color="#173F32",
                margin=dict(t=40, b=10, l=20, r=20)
            )

            st.plotly_chart(
                gauge,
                use_container_width=True
            )

            # TOP THREE PREDICTIONS

            st.markdown("### Alternative predictions")

            rows = []

            for item in result["predictions"]:

                predicted_crop, predicted_condition = (
                    parse_prediction(item["label"])
                )

                rows.append({
                    "Crop": predicted_crop,
                    "Condition": predicted_condition,
                    "Confidence (%)": round(
                        item["score"] * 100,
                        2
                    )
                })

            st.dataframe(
                pd.DataFrame(rows),
                use_container_width=True,
                hide_index=True
            )

            # --------------------------------
            # MULTILINGUAL ADVISORY
            # --------------------------------

            st.divider()

            st.markdown("### 🌾 Farmer advisory")

            language = st.selectbox(
                "Choose advisory language",
                ["English", "Hindi", "Kannada"],
                key="farmer_language"
            )

            advisory = get_advisory(
                condition,
                language
            )

            st.success(advisory["title"])

            st.write(advisory["description"])

            st.markdown("#### Recommended actions")

            for action in advisory["actions"]:
                st.markdown(f"- {action}")

            st.caption(advisory["disclaimer"])

            # REPORT

            report = generate_report(
                result,
                language
            )

            st.download_button(
                "⬇️ Download diagnosis report",
                data=report,
                file_name="AgroVision_Diagnosis_Report.txt",
                mime="text/plain",
                use_container_width=True
            )


# ============================================================
# 13. SCAN HISTORY
# ============================================================

elif page == "Scan History":

    st.markdown("## 📊 Scan history")

    if not st.session_state.history:

        st.info(
            "No scans have been recorded in this session."
        )

    else:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df.iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

        c1, c2 = st.columns(2)

        c1.metric(
            "Total scans",
            len(history_df)
        )

        c2.metric(
            "Unique crops",
            history_df["Crop"].nunique()
        )

        st.download_button(
            "⬇️ Export scan history",
            data=history_df.to_csv(index=False),
            file_name="AgroVision_Scan_History.csv",
            mime="text/csv",
            use_container_width=True
        )

        if st.button("Clear scan history"):

            st.session_state.history = []
            st.session_state.diagnosis = None
            st.session_state.last_image_hash = None

            st.rerun()


# ============================================================
# 14. ABOUT
# ============================================================

elif page == "About":

    st.markdown("## About AgroVision AI")

    st.write("""
    AgroVision AI is an AI-powered plant disease screening
    and farmer advisory application.

    It uses a MobileNetV2 image classification model to
    analyse plant leaf photographs and identify possible
    crop health conditions.
    """)

    c1, c2, c3 = st.columns(3)

    c1.metric("Known classes", "38")
    c2.metric("Crop categories", "14")
    c3.metric("Architecture", "MobileNetV2")

    st.divider()

    st.markdown("### Main capabilities")

    st.markdown("""
    - Plant leaf image classification
    - Top-three prediction display
    - Prediction confidence visualisation
    - Crop identification
    - Offline multilingual farmer advisory
    - English, Hindi and Kannada support
    - Downloadable diagnosis reports
    - Scan history and analytics
    """)

    st.divider()

    st.markdown("### Technology stack")

    st.write("""
    Python, PyTorch, Hugging Face Transformers,
    MobileNetV2, Streamlit, Pandas, Plotly and Pillow.
    """)

    st.markdown("### Model source")

    st.markdown(
        "[neghani/plantvillage-mobilenetv2]"
        "(https://huggingface.co/neghani/plantvillage-mobilenetv2)"
    )

    st.warning("""
    IMPORTANT LIMITATION

    The model is trained primarily on PlantVillage-style
    images. Performance on real-world field photographs
    can be substantially lower.

    The application is a preliminary screening prototype,
    not a validated agricultural diagnostic system.

    Confirm suspected diseases with a qualified agricultural
    expert before applying treatments.
    """)


# ============================================================
# 15. FOOTER
# ============================================================

st.divider()

st.markdown("""
<div class="footer">
    🌿 AgroVision AI 2.0 |
    Intelligent Crop Health Monitoring |
    Academic PBL Prototype
</div>
""", unsafe_allow_html=True)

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

.stApp {
    background-color: #F5F7F1;
}

[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: #F5F7F1;
}

[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4 {
    color: #173F32 !important;
}

[data-testid="stMain"] p,
[data-testid="stMain"] label,
[data-testid="stMain"] li {
    color: #344C3E;
}

[data-testid="stSidebar"] {
    background-color: #173F32;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

[data-testid="stHeader"] {
    background-color: #F5F7F1;
}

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

.section-heading {
    color: #173F32 !important;
    font-size: 22px;
    font-weight: 700;
    margin-bottom: 15px;
}

.agro-card {
    background-color: #FFFFFF;
    border: 1px solid #DFE8DD;
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 15px;
}

[data-testid="stFileUploader"] {
    background-color: #FFFFFF;
    border: 1px dashed #8AA994;
    border-radius: 14px;
    padding: 15px;
}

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

.stDownloadButton > button {
    background-color: #173F32;
    color: #FFFFFF !important;
    border-radius: 10px;
    font-weight: 600;
}

[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #DFE8DD;
    padding: 16px;
    border-radius: 13px;
}

[data-testid="stAlert"] {
    background-color: #E8EFE6 !important;
    border-radius: 12px;
}

[data-testid="stAlert"] * {
    color: #203A2E !important;
}

[data-testid="stDataFrame"] {
    background-color: #FFFFFF;
    border-radius: 12px;
}

hr {
    border-color: #DCE6DA;
}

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
# 6. MYMEMORY TRANSLATION WITH CACHING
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

    translator = MyMemoryTranslator(
        source="en",
        target=target
    )

    texts = [description] + list(actions)

    translated = translator.translate_batch(texts)

    if not translated or len(translated) != len(texts):
        raise ValueError("Translation was incomplete.")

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

    # RUN PREDICTION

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

    # DISPLAY DIAGNOSIS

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

            # CONFIDENCE GAUGE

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

            # TOP THREE PREDICTIONS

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

            # =========================================
            # FARMER ADVISORY AND TRANSLATION
            # =========================================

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

            # DOWNLOAD REPORT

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
