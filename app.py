
import streamlit as st
import torch
import pandas as pd
import plotly.graph_objects as go

from PIL import Image
from transformers import pipeline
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
