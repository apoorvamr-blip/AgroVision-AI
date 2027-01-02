
import streamlit as st
import pandas as pd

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
# MULTILINGUAL UI (fully offline)
# ============================================================

UI_TEXT = {
"English": {},
"Kannada": {
"Intelligent Crop Health Monitoring":"ಬುದ್ಧಿವಂತ ಬೆಳೆ ಆರೋಗ್ಯ ಮೇಲ್ವಿಚಾರಣೆ", "NAVIGATION":"ನ್ಯಾವಿಗೇಶನ್", "Dashboard":"ಡ್ಯಾಶ್‌ಬೋರ್ಡ್", "Disease Detection":"ರೋಗ ಪತ್ತೆ", "Scan History":"ಸ್ಕ್ಯಾನ್ ಇತಿಹಾಸ", "About":"ನಮ್ಮ ಬಗ್ಗೆ", "SYSTEM":"ವ್ಯವಸ್ಥೆ", "Academic PBL Prototype":"ಶೈಕ್ಷಣಿಕ PBL ಮಾದರಿ", "AI-powered plant disease screening and multilingual farmer advisory":"AI ಆಧಾರಿತ ಸಸ್ಯ ರೋಗ ತಪಾಸಣೆ ಮತ್ತು ಬಹುಭಾಷಾ ರೈತ ಸಲಹೆ", "Overview":"ಅವಲೋಕನ", "Total scans":"ಒಟ್ಟು ಸ್ಕ್ಯಾನ್‌ಗಳು", "Crops identified":"ಗುರುತಿಸಿದ ಬೆಳೆಗಳು", "Possible disease scans":"ಸಂಭಾವ್ಯ ರೋಗ ಸ್ಕ್ಯಾನ್‌ಗಳು", "Average confidence":"ಸರಾಸರಿ ವಿಶ್ವಾಸಮಟ್ಟ", "Recent activity":"ಇತ್ತೀಚಿನ ಚಟುವಟಿಕೆ", "Your scan activity will appear here.":"ನಿಮ್ಮ ಸ್ಕ್ಯಾನ್ ಚಟುವಟಿಕೆ ಇಲ್ಲಿ ಕಾಣಿಸುತ್ತದೆ.", "Crop distribution":"ಬೆಳೆಗಳ ಹಂಚಿಕೆ", "No crop data available yet.":"ಇನ್ನೂ ಬೆಳೆ ಮಾಹಿತಿ ಲಭ್ಯವಿಲ್ಲ.", "Get started":"ಪ್ರಾರಂಭಿಸಿ", "Upload a clear leaf photograph to identify a possible plant health condition and generate a farmer advisory.":"ಸಸ್ಯದ ಆರೋಗ್ಯ ಸ್ಥಿತಿಯನ್ನು ಗುರುತಿಸಲು ಮತ್ತು ರೈತ ಸಲಹೆ ಪಡೆಯಲು ಎಲೆಯ ಸ್ಪಷ್ಟ ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ.", "Start disease detection":"ರೋಗ ಪತ್ತೆ ಪ್ರಾರಂಭಿಸಿ", "Plant Disease Detection":"ಸಸ್ಯ ರೋಗ ಪತ್ತೆ", "Upload leaf image":"ಎಲೆಯ ಚಿತ್ರ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ", "Choose a JPG or PNG image":"JPG ಅಥವಾ PNG ಚಿತ್ರವನ್ನು ಆಯ್ಕೆಮಾಡಿ", "Upload one clear leaf photograph, preferably in daylight.":"ಹಗಲು ಬೆಳಕಿನಲ್ಲಿ ತೆಗೆದ ಒಂದು ಸ್ಪಷ್ಟ ಎಲೆಯ ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ.", "Uploaded leaf image":"ಅಪ್‌ಲೋಡ್ ಮಾಡಿದ ಎಲೆಯ ಚಿತ್ರ", "Analyse plant":"ಸಸ್ಯವನ್ನು ವಿಶ್ಲೇಷಿಸಿ", "For best results, use a single leaf, clear focus, natural light and a visible leaf surface.":"ಉತ್ತಮ ಫಲಿತಾಂಶಕ್ಕಾಗಿ ಒಂದೇ ಎಲೆ, ಸ್ಪಷ್ಟ ಫೋಕಸ್ ಮತ್ತು ನೈಸರ್ಗಿಕ ಬೆಳಕನ್ನು ಬಳಸಿ.", "Loading AI model and analysing the leaf...":"AI ಮಾದರಿಯನ್ನು ಲೋಡ್ ಮಾಡಿ ಎಲೆಯನ್ನು ವಿಶ್ಲೇಷಿಸಲಾಗುತ್ತಿದೆ...", "The AI model could not analyse this image.":"AI ಮಾದರಿಗೆ ಈ ಚಿತ್ರವನ್ನು ವಿಶ್ಲೇಷಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ.", "AI diagnosis":"AI ರೋಗನಿರ್ಣಯ", "Your diagnosis will appear here after image analysis.":"ಚಿತ್ರ ವಿಶ್ಲೇಷಣೆಯ ನಂತರ ಫಲಿತಾಂಶ ಇಲ್ಲಿ ಕಾಣಿಸುತ್ತದೆ.", "Identified crop":"ಗುರುತಿಸಿದ ಬೆಳೆ", "Model confidence":"ಮಾದರಿಯ ವಿಶ್ವಾಸಮಟ್ಟ", "Predicted condition":"ಊಹಿಸಿದ ಸ್ಥಿತಿ", "The model is uncertain about this image. Please upload a clearer photograph or seek expert confirmation.":"ಈ ಚಿತ್ರದ ಬಗ್ಗೆ ಮಾದರಿಗೆ ಖಚಿತತೆ ಕಡಿಮೆ. ಸ್ಪಷ್ಟ ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ ಅಥವಾ ತಜ್ಞರ ದೃಢೀಕರಣ ಪಡೆಯಿರಿ.", "The model has returned a prediction above the configured screening threshold. This is not a confirmed diagnosis.":"ಮಾದರಿಯ ಊಹೆ ನಿಗದಿತ ಮಿತಿಗಿಂತ ಹೆಚ್ಚಿದೆ. ಇದು ದೃಢೀಕೃತ ರೋಗನಿರ್ಣಯವಲ್ಲ.", "Prediction confidence":"ಊಹೆಯ ವಿಶ್ವಾಸಮಟ್ಟ", "Alternative predictions":"ಪರ್ಯಾಯ ಊಹೆಗಳು", "Farmer advisory":"ರೈತ ಸಲಹೆ", "Choose advisory language":"ಸಲಹೆಯ ಭಾಷೆಯನ್ನು ಆಯ್ಕೆಮಾಡಿ", "Recommended actions":"ಶಿಫಾರಸು ಮಾಡಿದ ಕ್ರಮಗಳು", "Download diagnosis report":"ರೋಗನಿರ್ಣಯ ವರದಿ ಡೌನ್‌ಲೋಡ್ ಮಾಡಿ", "Scan history":"ಸ್ಕ್ಯಾನ್ ಇತಿಹಾಸ", "No scans have been recorded in this session.":"ಈ ಸೆಷನ್‌ನಲ್ಲಿ ಯಾವುದೇ ಸ್ಕ್ಯಾನ್ ದಾಖಲಾಗಿಲ್ಲ.", "Export scan history":"ಸ್ಕ್ಯಾನ್ ಇತಿಹಾಸ ರಫ್ತು ಮಾಡಿ", "Clear scan history":"ಸ್ಕ್ಯಾನ್ ಇತಿಹಾಸ ಅಳಿಸಿ", "About AgroVision AI":"AgroVision AI ಬಗ್ಗೆ", "Main capabilities":"ಮುಖ್ಯ ವೈಶಿಷ್ಟ್ಯಗಳು", "Technology stack":"ತಂತ್ರಜ್ಞಾನ ಘಟಕಗಳು", "Model source":"ಮಾದರಿಯ ಮೂಲ", "Known classes":"ತಿಳಿದಿರುವ ವರ್ಗಗಳು", "Crop categories":"ಬೆಳೆ ವರ್ಗಗಳು", "Architecture":"ವಿನ್ಯಾಸ", "IMPORTANT LIMITATION":"ಪ್ರಮುಖ ಮಿತಿ", "English, Hindi and Kannada support":"ಇಂಗ್ಲಿಷ್, ಹಿಂದಿ ಮತ್ತು ಕನ್ನಡ ಬೆಂಬಲ", "Image analysis completed.":"ಚಿತ್ರ ವಿಶ್ಲೇಷಣೆ ಪೂರ್ಣಗೊಂಡಿದೆ."},
"Hindi": {
"Intelligent Crop Health Monitoring":"बुद्धिमान फसल स्वास्थ्य निगरानी", "NAVIGATION":"नेविगेशन", "Dashboard":"डैशबोर्ड", "Disease Detection":"रोग पहचान", "Scan History":"स्कैन इतिहास", "About":"परिचय", "SYSTEM":"सिस्टम", "Academic PBL Prototype":"शैक्षणिक PBL प्रोटोटाइप", "AI-powered plant disease screening and multilingual farmer advisory":"AI आधारित पौध रोग जाँच और बहुभाषी किसान सलाह", "Overview":"अवलोकन", "Total scans":"कुल स्कैन", "Crops identified":"पहचानी गई फसलें", "Possible disease scans":"संभावित रोग स्कैन", "Average confidence":"औसत विश्वास स्तर", "Recent activity":"हाल की गतिविधि", "Your scan activity will appear here.":"आपकी स्कैन गतिविधि यहाँ दिखाई देगी।", "Crop distribution":"फसल वितरण", "No crop data available yet.":"अभी फसल का डेटा उपलब्ध नहीं है।", "Get started":"शुरू करें", "Upload a clear leaf photograph to identify a possible plant health condition and generate a farmer advisory.":"संभावित पौध स्वास्थ्य समस्या पहचानने और किसान सलाह पाने के लिए पत्ती की स्पष्ट तस्वीर अपलोड करें।", "Start disease detection":"रोग पहचान शुरू करें", "Plant Disease Detection":"पौध रोग पहचान", "Upload leaf image":"पत्ती की तस्वीर अपलोड करें", "Choose a JPG or PNG image":"JPG या PNG तस्वीर चुनें", "Upload one clear leaf photograph, preferably in daylight.":"दिन के उजाले में ली गई पत्ती की एक स्पष्ट तस्वीर अपलोड करें।", "Uploaded leaf image":"अपलोड की गई पत्ती की तस्वीर", "Analyse plant":"पौधे का विश्लेषण करें", "For best results, use a single leaf, clear focus, natural light and a visible leaf surface.":"बेहतर परिणाम के लिए एक पत्ती, स्पष्ट फोकस और प्राकृतिक रोशनी का उपयोग करें।", "Loading AI model and analysing the leaf...":"AI मॉडल लोड हो रहा है और पत्ती का विश्लेषण हो रहा है...", "The AI model could not analyse this image.":"AI मॉडल इस तस्वीर का विश्लेषण नहीं कर सका।", "AI diagnosis":"AI निदान", "Your diagnosis will appear here after image analysis.":"तस्वीर के विश्लेषण के बाद निदान यहाँ दिखाई देगा।", "Identified crop":"पहचानी गई फसल", "Model confidence":"मॉडल का विश्वास स्तर", "Predicted condition":"अनुमानित स्थिति", "The model is uncertain about this image. Please upload a clearer photograph or seek expert confirmation.":"मॉडल इस तस्वीर को लेकर अनिश्चित है। अधिक स्पष्ट तस्वीर अपलोड करें या विशेषज्ञ से पुष्टि लें।", "The model has returned a prediction above the configured screening threshold. This is not a confirmed diagnosis.":"मॉडल का अनुमान निर्धारित जाँच सीमा से ऊपर है। यह पुष्टि किया हुआ निदान नहीं है।", "Prediction confidence":"अनुमान का विश्वास स्तर", "Alternative predictions":"वैकल्पिक अनुमान", "Farmer advisory":"किसान सलाह", "Choose advisory language":"सलाह की भाषा चुनें", "Recommended actions":"अनुशंसित कदम", "Download diagnosis report":"निदान रिपोर्ट डाउनलोड करें", "Scan history":"स्कैन इतिहास", "No scans have been recorded in this session.":"इस सत्र में कोई स्कैन दर्ज नहीं किया गया है।", "Export scan history":"स्कैन इतिहास निर्यात करें", "Clear scan history":"स्कैन इतिहास साफ़ करें", "About AgroVision AI":"AgroVision AI के बारे में", "Main capabilities":"मुख्य सुविधाएँ", "Technology stack":"तकनीकी स्टैक", "Model source":"मॉडल स्रोत", "Known classes":"ज्ञात श्रेणियाँ", "Crop categories":"फसल श्रेणियाँ", "Architecture":"आर्किटेक्चर", "IMPORTANT LIMITATION":"महत्वपूर्ण सीमा", "English, Hindi and Kannada support":"अंग्रेज़ी, हिंदी और कन्नड़ समर्थन", "Image analysis completed.":"चित्र विश्लेषण पूरा हुआ।"},
"Telugu": {
"Intelligent Crop Health Monitoring":"తెలివైన పంట ఆరోగ్య పర్యవేక్షణ", "NAVIGATION":"నావిగేషన్", "Dashboard":"డాష్‌బోర్డ్", "Disease Detection":"వ్యాధి గుర్తింపు", "Scan History":"స్కాన్ చరిత్ర", "About":"గురించి", "SYSTEM":"వ్యవస్థ", "Academic PBL Prototype":"విద్యా PBL నమూనా", "AI-powered plant disease screening and multilingual farmer advisory":"AI ఆధారిత మొక్కల వ్యాధి పరీక్ష మరియు బహుభాషా రైతు సలహా", "Overview":"సారాంశం", "Total scans":"మొత్తం స్కాన్‌లు", "Crops identified":"గుర్తించిన పంటలు", "Possible disease scans":"సంభావ్య వ్యాధి స్కాన్‌లు", "Average confidence":"సగటు విశ్వాస స్థాయి", "Recent activity":"ఇటీవలి కార్యకలాపాలు", "Your scan activity will appear here.":"మీ స్కాన్ వివరాలు ఇక్కడ కనిపిస్తాయి.", "Crop distribution":"పంటల పంపిణీ", "No crop data available yet.":"ఇంకా పంట సమాచారం అందుబాటులో లేదు.", "Get started":"ప్రారంభించండి", "Upload a clear leaf photograph to identify a possible plant health condition and generate a farmer advisory.":"మొక్క ఆరోగ్య సమస్యను గుర్తించి రైతు సలహా పొందడానికి ఆకుకు సంబంధించిన స్పష్టమైన చిత్రాన్ని అప్‌లోడ్ చేయండి.", "Start disease detection":"వ్యాధి గుర్తింపును ప్రారంభించండి", "Plant Disease Detection":"మొక్కల వ్యాధి గుర్తింపు", "Upload leaf image":"ఆకు చిత్రాన్ని అప్‌లోడ్ చేయండి", "Choose a JPG or PNG image":"JPG లేదా PNG చిత్రాన్ని ఎంచుకోండి", "Upload one clear leaf photograph, preferably in daylight.":"పగటి వెలుతురులో తీసిన స్పష్టమైన ఆకు చిత్రాన్ని అప్‌లోడ్ చేయండి.", "Uploaded leaf image":"అప్‌లోడ్ చేసిన ఆకు చిత్రం", "Analyse plant":"మొక్కను విశ్లేషించండి", "For best results, use a single leaf, clear focus, natural light and a visible leaf surface.":"మంచి ఫలితాల కోసం ఒక ఆకు, స్పష్టమైన ఫోకస్, సహజ కాంతిని ఉపయోగించండి.", "Loading AI model and analysing the leaf...":"AI మోడల్ లోడ్ అవుతూ ఆకును విశ్లేషిస్తోంది...", "The AI model could not analyse this image.":"AI మోడల్ ఈ చిత్రాన్ని విశ్లేషించలేకపోయింది.", "AI diagnosis":"AI నిర్ధారణ", "Your diagnosis will appear here after image analysis.":"చిత్ర విశ్లేషణ తర్వాత ఫలితం ఇక్కడ కనిపిస్తుంది.", "Identified crop":"గుర్తించిన పంట", "Model confidence":"మోడల్ విశ్వాస స్థాయి", "Predicted condition":"అంచనా వేసిన పరిస్థితి", "The model is uncertain about this image. Please upload a clearer photograph or seek expert confirmation.":"ఈ చిత్రం గురించి మోడల్‌కు స్పష్టత లేదు. మరింత స్పష్టమైన చిత్రాన్ని అప్‌లోడ్ చేయండి లేదా నిపుణుడిని సంప్రదించండి.", "The model has returned a prediction above the configured screening threshold. This is not a confirmed diagnosis.":"మోడల్ అంచనా నిర్ణయించిన పరీక్ష పరిమితిని మించింది. ఇది నిర్ధారిత వ్యాధి నిర్ధారణ కాదు.", "Prediction confidence":"అంచనా విశ్వాస స్థాయి", "Alternative predictions":"ప్రత్యామ్నాయ అంచనాలు", "Farmer advisory":"రైతు సలహా", "Choose advisory language":"సలహా భాషను ఎంచుకోండి", "Recommended actions":"సిఫార్సు చేసిన చర్యలు", "Download diagnosis report":"నిర్ధారణ నివేదికను డౌన్‌లోడ్ చేయండి", "Scan history":"స్కాన్ చరిత్ర", "No scans have been recorded in this session.":"ఈ సెషన్‌లో స్కాన్‌లు నమోదు కాలేదు.", "Export scan history":"స్కాన్ చరిత్రను ఎగుమతి చేయండి", "Clear scan history":"స్కాన్ చరిత్రను తొలగించండి", "About AgroVision AI":"AgroVision AI గురించి", "Main capabilities":"ప్రధాన సామర్థ్యాలు", "Technology stack":"సాంకేతిక అంశాలు", "Model source":"మోడల్ మూలం", "Known classes":"తెలిసిన తరగతులు", "Crop categories":"పంట వర్గాలు", "Architecture":"ఆర్కిటెక్చర్", "IMPORTANT LIMITATION":"ముఖ్యమైన పరిమితి", "English, Hindi and Kannada support":"ఇంగ్లీష్, హిందీ, కన్నడ మద్దతు", "Image analysis completed.":"చిత్ర విశ్లేషణ పూర్తయింది."},
"Tamil": {
"Intelligent Crop Health Monitoring":"புத்திசாலித்தனமான பயிர் நலக் கண்காணிப்பு", "NAVIGATION":"வழிசெலுத்தல்", "Dashboard":"முகப்புப் பலகை", "Disease Detection":"நோய் கண்டறிதல்", "Scan History":"ஸ்கேன் வரலாறு", "About":"பற்றி", "SYSTEM":"அமைப்பு", "Academic PBL Prototype":"கல்விசார் PBL மாதிரி", "AI-powered plant disease screening and multilingual farmer advisory":"AI அடிப்படையிலான தாவர நோய் பரிசோதனை மற்றும் பல்மொழி விவசாயி ஆலோசனை", "Overview":"கண்ணோட்டம்", "Total scans":"மொத்த ஸ்கேன்கள்", "Crops identified":"கண்டறியப்பட்ட பயிர்கள்", "Possible disease scans":"சாத்தியமான நோய் ஸ்கேன்கள்", "Average confidence":"சராசரி நம்பகத்தன்மை", "Recent activity":"சமீபத்திய செயல்பாடு", "Your scan activity will appear here.":"உங்கள் ஸ்கேன் செயல்பாடு இங்கே தோன்றும்.", "Crop distribution":"பயிர் விநியோகம்", "No crop data available yet.":"இன்னும் பயிர் தரவு இல்லை.", "Get started":"தொடங்குங்கள்", "Upload a clear leaf photograph to identify a possible plant health condition and generate a farmer advisory.":"தாவர நலப் பிரச்சினையை அடையாளம் கண்டு விவசாயி ஆலோசனை பெற தெளிவான இலைப் படத்தைப் பதிவேற்றவும்.", "Start disease detection":"நோய் கண்டறிதலைத் தொடங்கவும்", "Plant Disease Detection":"தாவர நோய் கண்டறிதல்", "Upload leaf image":"இலைப் படத்தைப் பதிவேற்றவும்", "Choose a JPG or PNG image":"JPG அல்லது PNG படத்தைத் தேர்ந்தெடுக்கவும்", "Upload one clear leaf photograph, preferably in daylight.":"பகல் வெளிச்சத்தில் எடுத்த தெளிவான ஒற்றை இலைப் படத்தைப் பதிவேற்றவும்.", "Uploaded leaf image":"பதிவேற்றிய இலைப் படம்", "Analyse plant":"தாவரத்தைப் பகுப்பாய்வு செய்யவும்", "For best results, use a single leaf, clear focus, natural light and a visible leaf surface.":"சிறந்த முடிவுக்கு ஒற்றை இலை, தெளிவான கவனம் மற்றும் இயற்கை ஒளியைப் பயன்படுத்தவும்.", "Loading AI model and analysing the leaf...":"AI மாதிரி ஏற்றப்பட்டு இலை பகுப்பாய்வு செய்யப்படுகிறது...", "The AI model could not analyse this image.":"AI மாதிரியால் இந்தப் படத்தைப் பகுப்பாய்வு செய்ய முடியவில்லை.", "AI diagnosis":"AI நோயறிதல்", "Your diagnosis will appear here after image analysis.":"படப் பகுப்பாய்வுக்குப் பிறகு முடிவு இங்கே தோன்றும்.", "Identified crop":"கண்டறியப்பட்ட பயிர்", "Model confidence":"மாதிரி நம்பகத்தன்மை", "Predicted condition":"கணிக்கப்பட்ட நிலை", "The model is uncertain about this image. Please upload a clearer photograph or seek expert confirmation.":"இந்தப் படத்தைப் பற்றி மாதிரிக்கு உறுதி இல்லை. தெளிவான படத்தைப் பதிவேற்றவும் அல்லது நிபுணரிடம் உறுதிப்படுத்தவும்.", "The model has returned a prediction above the configured screening threshold. This is not a confirmed diagnosis.":"மாதிரியின் கணிப்பு நிர்ணயிக்கப்பட்ட சோதனை வரம்பை விட அதிகம். இது உறுதிப்படுத்தப்பட்ட நோயறிதல் அல்ல.", "Prediction confidence":"கணிப்பு நம்பகத்தன்மை", "Alternative predictions":"மாற்றுக் கணிப்புகள்", "Farmer advisory":"விவசாயி ஆலோசனை", "Choose advisory language":"ஆலோசனை மொழியைத் தேர்ந்தெடுக்கவும்", "Recommended actions":"பரிந்துரைக்கப்பட்ட நடவடிக்கைகள்", "Download diagnosis report":"நோயறிதல் அறிக்கையைப் பதிவிறக்கவும்", "Scan history":"ஸ்கேன் வரலாறு", "No scans have been recorded in this session.":"இந்த அமர்வில் ஸ்கேன்கள் எதுவும் பதிவு செய்யப்படவில்லை.", "Export scan history":"ஸ்கேன் வரலாற்றை ஏற்றுமதி செய்யவும்", "Clear scan history":"ஸ்கேன் வரலாற்றை அழிக்கவும்", "About AgroVision AI":"AgroVision AI பற்றி", "Main capabilities":"முக்கிய அம்சங்கள்", "Technology stack":"தொழில்நுட்பத் தொகுப்பு", "Model source":"மாதிரி மூலம்", "Known classes":"அறியப்பட்ட வகைகள்", "Crop categories":"பயிர் வகைகள்", "Architecture":"கட்டமைப்பு", "IMPORTANT LIMITATION":"முக்கிய வரம்பு", "English, Hindi and Kannada support":"ஆங்கிலம், இந்தி, கன்னடம் ஆதரவு", "Image analysis completed.":"படப் பகுப்பாய்வு முடிந்தது."}
}

def T(text):
    return UI_TEXT.get(st.session_state.get("ui_language", "English"), {}).get(text, text)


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

    st.selectbox("🌐 Language / ಭಾಷೆ / भाषा", ["English", "Kannada", "Hindi", "Telugu", "Tamil"], key="ui_language")

    st.caption(T("Intelligent Crop Health Monitoring"))

    st.divider()

    page = st.radio(
        T("NAVIGATION"),
        [
            T("Dashboard"),
            T("Disease Detection"),
            T("Scan History"),
            T("About")
        ]
    )

    st.divider()

    st.markdown("### " + T("SYSTEM"))

    st.caption("Architecture: MobileNetV2")
    st.caption("Known classes: 38")
    st.caption("Crop categories: 14")
    st.caption("Inference: CPU")

    st.divider()

    st.caption(T("Academic PBL Prototype"))


# ============================================================
# 10. APPLICATION HEADER
# ============================================================

st.markdown(
    '<div class="main-title">AgroVision AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    + T('AI-powered plant disease screening and multilingual farmer advisory')
    + '</div>',
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# 11. DASHBOARD
# ============================================================

if page == T("Dashboard"):

    st.markdown("## " + T("Overview"))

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

    c1.metric(T("Total scans"), total_scans)
    c2.metric(T("Crops identified"), unique_crops)
    c3.metric(T("Possible disease scans"), disease_scans)
    c4.metric(T("Average confidence"), f"{average_confidence:.1f}%")

    st.divider()

    left, right = st.columns(2)

    with left:

        st.markdown("### " + T("Recent activity"))

        if total_scans == 0:

            st.info(T("Your scan activity will appear here."))

        else:

            st.dataframe(
                history_df.tail(5).iloc[::-1],
                use_container_width=True,
                hide_index=True
            )

    with right:

        st.markdown("### " + T("Crop distribution"))

        if total_scans == 0:

            st.info(T("No crop data available yet."))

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

    st.markdown("### " + T("Get started"))

    st.write(
        "Upload a clear leaf photograph to identify a possible "
        "plant health condition and generate a farmer advisory."
    )

    if st.button(T("Start disease detection"), type="primary"):
        st.session_state.navigate_to_detection = True
        st.rerun()


# ============================================================
# 12. DISEASE DETECTION
# ============================================================

elif page == T("Disease Detection"):

    st.markdown("## 🌱 " + T("Plant Disease Detection"))

    left, right = st.columns(
        [1, 1.25],
        gap="large"
    )

    with left:

        st.markdown("### " + T("Upload leaf image"))

        uploaded_file = st.file_uploader(
            T("Choose a JPG or PNG image"),
            type=["jpg", "jpeg", "png"],
            help=T("Upload one clear leaf photograph, preferably in daylight.")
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
                    caption=T("Uploaded leaf image"),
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
                T("Loading AI model and analysing the leaf...")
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

            st.success(T("Image analysis completed."))

        except Exception as error:

            st.error(T("The AI model could not analyse this image."))

            with st.expander("Technical details"):
                st.exception(error)

    # ----------------------------------------
    # DIAGNOSIS DISPLAY
    # ----------------------------------------

    with right:

        st.markdown("### " + T("AI diagnosis"))

        result = st.session_state.diagnosis

        if result is None:

            st.info(
                T("Your diagnosis will appear here after image analysis.")
            )

        else:

            crop = result["crop"]
            condition = result["condition"]
            confidence = result["confidence"]

            m1, m2 = st.columns(2)

            m1.metric(T("Identified crop"), crop)

            m2.metric(
                T("Model confidence"),
                f"{confidence:.1f}%"
            )

            st.markdown("### " + T("Predicted condition"))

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
                    title={"text": T("Prediction confidence")},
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

            st.markdown("### " + T("Alternative predictions"))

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

            st.markdown("### 🌾 " + T("Farmer advisory"))

            language = st.selectbox(
                T("Choose advisory language"),
                ["English", "Kannada", "Hindi", "Telugu", "Tamil"],
                key="farmer_language"
            )

            advisory = get_advisory(
                condition,
                language
            )

            st.success(advisory["title"])

            st.write(advisory["description"])

            st.markdown("#### " + T("Recommended actions"))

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

elif page == T("Scan History"):

    st.markdown("## 📊 " + T("Scan history"))

    if not st.session_state.history:

        st.info(
            T("No scans have been recorded in this session.")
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
            T("Total scans"),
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

        if st.button(T("Clear scan history")):

            st.session_state.history = []
            st.session_state.diagnosis = None
            st.session_state.last_image_hash = None

            st.rerun()


# ============================================================
# 14. ABOUT
# ============================================================

elif page == T("About"):

    st.markdown("## " + T("About AgroVision AI"))

    st.write("""
    AgroVision AI is an AI-powered plant disease screening
    and farmer advisory application.

    It uses a MobileNetV2 image classification model to
    analyse plant leaf photographs and identify possible
    crop health conditions.
    """)

    c1, c2, c3 = st.columns(3)

    c1.metric(T("Known classes"), "38")
    c2.metric(T("Crop categories"), "14")
    c3.metric(T("Architecture"), "MobileNetV2")

    st.divider()

    st.markdown("### " + T("Main capabilities"))

    st.markdown("""
    - Plant leaf image classification
    - Top-three prediction display
    - Prediction confidence visualisation
    - Crop identification
    - Offline multilingual farmer advisory
    - English, Kannada, Hindi, Telugu and Tamil support
    - Downloadable diagnosis reports
    - Scan history and analytics
    """)

    st.divider()

    st.markdown("### " + T("Technology stack"))

    st.write("""
    Python, PyTorch, Hugging Face Transformers,
    MobileNetV2, Streamlit, Pandas, Plotly and Pillow.
    """)

    st.markdown("### " + T("Model source"))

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

