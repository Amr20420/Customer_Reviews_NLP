
import streamlit as st
import torch
import joblib
import re

from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForSequenceClassification
)

from torch.ao.quantization import (
    quantize_dynamic,
    default_dynamic_qconfig,
    float_qparams_weight_only_qconfig
)


# ==================================
# 1. Paths
# ==================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

TFIDF_PATH = OUTPUT_DIR / "tfidf_model.joblib"
INT8_PATH = OUTPUT_DIR / "distilbert_int8_v2"
MODEL_PATH = INT8_PATH / "model_int8.pth"


# ==================================
# 2. Page Configuration
# ==================================

st.set_page_config(
    page_title="Customer Reviews Analyzer",
    page_icon="🛍️",
    layout="centered"
)


# ==================================
# 3. Sentiment Labels
# ==================================

labels = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}


# ==================================
# 4. Text Cleaning
# ==================================

def clean_text(text):

    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ==================================
# 5. Load TF-IDF Model
# ==================================

@st.cache_resource
def load_tfidf():

    if not TFIDF_PATH.exists():
        raise FileNotFoundError(
            f"TF-IDF model not found: {TFIDF_PATH}"
        )

    return joblib.load(TFIDF_PATH)


# ==================================
# 6. Load DistilBERT INT8
# ==================================

@st.cache_resource
def load_distilbert():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"DistilBERT model not found: {MODEL_PATH}"
        )

    # Build DistilBERT configuration
    config = AutoConfig.from_pretrained(
        "distilbert-base-uncased",
        num_labels=3
    )

    # Build model architecture
    model = AutoModelForSequenceClassification.from_config(config)

    # Apply the same quantization configuration
    qconfig = {
        torch.nn.Linear: default_dynamic_qconfig,
        torch.nn.Embedding: float_qparams_weight_only_qconfig
    }

    model = quantize_dynamic(
        model,
        qconfig_spec=qconfig
    )

    # Load quantized weights
    state_dict = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        str(INT8_PATH),
        local_files_only=True
    )

    return model, tokenizer


# ==================================
# 7. TF-IDF Prediction
# ==================================

def predict_tfidf(model, text):

    prediction = int(model.predict([text])[0])

    probabilities = model.predict_proba([text])[0]

    confidence = float(probabilities[prediction])

    return labels[prediction], confidence


# ==================================
# 8. DistilBERT Prediction
# ==================================

def predict_distilbert(model, tokenizer, text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    # DistilBERT does not accept token_type_ids
    inputs.pop("token_type_ids", None)

    with torch.no_grad():

        outputs = model(**inputs)

    probabilities = torch.softmax(
        outputs.logits,
        dim=1
    )[0]

    prediction = probabilities.argmax().item()

    confidence = probabilities[prediction].item()

    return labels[prediction], confidence


# ==================================
# 9. Application Interface
# ==================================

st.title("🛍️ Customer Reviews Analyzer")

st.write(
    "Analyze customer reviews using "
)

st.divider()


# Model Selection
selected_model = st.selectbox(
    "Choose AI Model",
    [
        "TF-IDF + Logistic Regression",
        "DistilBERT INT8"
    ]
)


# Review Input
review = st.text_area(
    "Enter Customer Review",
    placeholder="Write your product review here...",
    height=150
)


# ==================================
# 10. Analyze Button
# ==================================

if st.button("Analyze Review", use_container_width=True):

    if not review.strip():

        st.warning("Please enter a review first.")

    else:

        cleaned_review = clean_text(review)

        if not cleaned_review:

            st.warning(
                "Please enter a valid English review."
            )

        else:

            try:

                with st.spinner("Analyzing review..."):

                    if selected_model == "TF-IDF + Logistic Regression":

                        model = load_tfidf()

                        sentiment, confidence = predict_tfidf(
                            model,
                            cleaned_review
                        )

                    else:

                        model, tokenizer = load_distilbert()

                        sentiment, confidence = predict_distilbert(
                            model,
                            tokenizer,
                            cleaned_review
                        )

                # Display Results
                st.divider()
                st.subheader("Analysis Result")

                if sentiment == "Positive":

                    st.success("😊 Positive Review")

                elif sentiment == "Negative":

                    st.error("😞 Negative Review")

                else:

                    st.warning("😐 Neutral Review")

                st.metric(
                    "Prediction Confidence",
                    f"{confidence * 100:.2f}%"
                )

                st.progress(float(confidence))

            except Exception as e:

                st.error(f"Prediction Error: {e}")


# ==================================
# 11. Footer
# ==================================
st.markdown("""

<style>

@keyframes floatCard{

0%{transform:translateY(0px);}
50%{transform:translateY(-10px);}
100%{transform:translateY(0px);}

}

@keyframes glow{

0%{box-shadow:0 0 20px rgba(56,189,248,.25);}
50%{box-shadow:0 0 45px rgba(56,189,248,.75);}
100%{box-shadow:0 0 20px rgba(56,189,248,.25);}

}

@keyframes textGlow{

0%{
text-shadow:
0 0 10px #38BDF8,
0 0 20px #2563EB;
}

50%{
text-shadow:
0 0 20px white,
0 0 45px #38BDF8,
0 0 70px #2563EB;
}

100%{
text-shadow:
0 0 10px #38BDF8,
0 0 20px #2563EB;
}

}

.credit-card{

margin-top:80px;

padding:60px;

border-radius:35px;

background:rgba(255,255,255,.08);

backdrop-filter:blur(25px);

-webkit-backdrop-filter:blur(25px);

border:1px solid rgba(255,255,255,.18);

animation:
floatCard 6s ease-in-out infinite,
glow 4s infinite;

text-align:center;

overflow:hidden;

position:relative;

}

.credit-card::before{

content:"";

position:absolute;

width:350px;

height:350px;

background:#38BDF8;

opacity:.18;

filter:blur(90px);

top:-180px;

right:-120px;

border-radius:50%;

}

.credit-card::after{

content:"";

position:absolute;

width:280px;

height:280px;

background:#2563EB;

opacity:.15;

filter:blur(80px);

bottom:-140px;

left:-120px;

border-radius:50%;

}

.name{

font-size:62px;

font-weight:900;

letter-spacing:5px;

color:white;

animation:textGlow 3s infinite;

margin-bottom:10px;

}

.role{

font-size:28px;

font-weight:600;

color:#E2E8F0;

}

.tag{

margin-top:25px;

font-size:22px;

color:white;

letter-spacing:2px;

}

.line{

width:220px;

height:4px;

margin:auto;

margin-top:20px;

margin-bottom:25px;

background:linear-gradient(90deg,#38BDF8,#2563EB,#06B6D4);

border-radius:20px;

}

.footerText{

font-size:18px;

color:#CBD5E1;

margin-top:25px;

}

</style>

<div class="credit-card">

<div style="font-size:70px;">
👨‍💻
</div>

<div style="font-size:22px;color:#94A3B8;letter-spacing:3px;">
DEVELOPED BY
</div>

<div class="line"></div>

<div class="name">
AMR MAHMOUD
</div>

<div class="role">
⚙️ Mechatronics Engineer
</div>

<div class="tag">

🤖 Artificial Intelligence • Machine Learning • Deep Learning

</div>

<div class="tag">

👁️ Computer Vision • NLP • Streamlit • Python

</div>

<div class="footerText">

❤️ Crafted with Passion & Innovation ❤️

<br><br>


</div>

</div>

""", unsafe_allow_html=True)
st.divider()

st.caption(
    "Developed by Eng. Amr Mahmoud | NLP Project"
)
