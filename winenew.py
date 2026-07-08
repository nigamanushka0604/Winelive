import streamlit as st
import pandas as pd
import joblib
 
st.set_page_config(page_title="Wine Quality Predictor", page_icon="🍷", layout="wide")
 
# ----------------------------------------------------------------------------
# STYLING
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #1a0d12 0%, #2b1118 100%);
    }
    /* Hero header */
    .hero {
        text-align: center;
        padding: 1.5rem 0 1rem 0;
    }
    .hero h1 {
        font-size: 2.6rem;
        margin-bottom: 0.2rem;
        background: linear-gradient(90deg, #e0a458, #a8324a);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }
    .hero p {
        color: #d8c3c7;
        font-size: 1.05rem;
    }
    /* Section card */
    .section-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1.2rem;
    }
    .section-title {
        color: #e8b4b8;
        font-size: 1.1rem;
        font-weight: 700;
        margin-bottom: 0.8rem;
        letter-spacing: 0.03em;
        text-transform: uppercase;
    }
    /* Result card */
    .result-card {
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        margin-top: 1rem;
        border: 1px solid rgba(255,255,255,0.1);
    }
    .score-number {
        font-size: 4rem;
        font-weight: 800;
        line-height: 1;
    }
    .score-label {
        font-size: 1.3rem;
        font-weight: 600;
        margin-top: 0.4rem;
        letter-spacing: 0.04em;
    }
    .score-sub {
        color: #cbb;
        margin-top: 0.5rem;
        font-size: 0.95rem;
    }
    /* Input widget tweaks */
    div[data-baseweb="input"] {
        border-radius: 10px !important;
    }
    .stButton>button {
        border-radius: 12px;
        height: 3.2rem;
        font-size: 1.05rem;
        font-weight: 700;
        background: linear-gradient(90deg, #a8324a, #7a1f33);
        border: none;
        color: white;
        transition: transform 0.15s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        border: none;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
 
# ----------------------------------------------------------------------------
# HERO
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🍷 Wine Quality Predictor</h1>
        <p>Enter the chemical properties of a wine sample to get an ML-predicted quality score out of 10.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
 
# ----------------------------------------------------------------------------
# LOAD MODEL
# ----------------------------------------------------------------------------
@st.cache_resource
def load_pipeline():
    return joblib.load("wine_quality_pipeline.pkl")
 
pipeline = load_pipeline()
 
# Typical dataset ranges, used later for the comparison chart and slider bounds
FEATURE_INFO = {
    "fixed acidity": dict(label="Fixed Acidity", min=0.0, max=20.0, default=7.4, step=0.1, fmt="%.1f",
                           help="Tartaric acid content (g/dm³) — contributes to a wine's tartness."),
    "volatile acidity": dict(label="Volatile Acidity", min=0.0, max=2.0, default=0.70, step=0.01, fmt="%.2f",
                              help="Acetic acid content (g/dm³) — too much gives an unpleasant vinegar taste."),
    "citric acid": dict(label="Citric Acid", min=0.0, max=1.5, default=0.00, step=0.01, fmt="%.2f",
                         help="Adds freshness and flavor (g/dm³)."),
    "residual sugar": dict(label="Residual Sugar", min=0.0, max=20.0, default=1.9, step=0.1, fmt="%.1f",
                            help="Sugar remaining after fermentation (g/dm³)."),
    "chlorides": dict(label="Chlorides", min=0.0, max=1.0, default=0.076, step=0.001, fmt="%.3f",
                       help="Salt content (g/dm³)."),
    "free sulfur dioxide": dict(label="Free Sulfur Dioxide", min=0.0, max=100.0, default=11.0, step=1.0, fmt="%.0f",
                                 help="Free SO₂ (mg/dm³) — prevents microbial growth and oxidation."),
    "total sulfur dioxide": dict(label="Total Sulfur Dioxide", min=0.0, max=300.0, default=34.0, step=1.0, fmt="%.0f",
                                  help="Total SO₂ (mg/dm³), free + bound forms."),
    "density": dict(label="Density", min=0.9000, max=1.1000, default=0.9978, step=0.0001, fmt="%.4f",
                     help="Density of the wine (g/cm³), related to sugar and alcohol content."),
    "pH": dict(label="pH", min=2.5, max=4.5, default=3.51, step=0.01, fmt="%.2f",
               help="Acidity level — most wines fall between 3 and 4."),
    "sulphates": dict(label="Sulphates", min=0.0, max=2.5, default=0.56, step=0.01, fmt="%.2f",
                       help="Potassium sulphate additive (g/dm³) — antimicrobial and antioxidant."),
    "alcohol": dict(label="Alcohol (%)", min=5.0, max=20.0, default=9.4, step=0.1, fmt="%.1f",
                     help="Alcohol content by volume."),
}
 
# ----------------------------------------------------------------------------
# INPUTS
# ----------------------------------------------------------------------------
left_col, right_col = st.columns(2)
keys_left = ["fixed acidity", "volatile acidity", "citric acid", "residual sugar", "chlorides", "free sulfur dioxide"]
keys_right = ["total sulfur dioxide", "density", "pH", "sulphates", "alcohol"]
 
values = {}
 
with left_col:
    st.markdown('<div class="section-card"><div class="section-title">Acidity & Sugar</div>', unsafe_allow_html=True)
    for key in keys_left:
        info = FEATURE_INFO[key]
        values[key] = st.number_input(
            info["label"], min_value=info["min"], max_value=info["max"],
            value=info["default"], step=info["step"], format=info["fmt"], help=info["help"],
        )
    st.markdown("</div>", unsafe_allow_html=True)
 
with right_col:
    st.markdown('<div class="section-card"><div class="section-title">Composition & Structure</div>', unsafe_allow_html=True)
    for key in keys_right:
        info = FEATURE_INFO[key]
        values[key] = st.number_input(
            info["label"], min_value=info["min"], max_value=info["max"],
            value=info["default"], step=info["step"], format=info["fmt"], help=info["help"],
        )
    st.markdown("</div>", unsafe_allow_html=True)
 
st.write("")
predict_clicked = st.button("🔮 Predict Quality", type="primary", use_container_width=True)
 
# ----------------------------------------------------------------------------
# PREDICTION + RESULTS
# ----------------------------------------------------------------------------
if predict_clicked:
    new_wine = pd.DataFrame({k: [v] for k, v in values.items()})
    prediction = pipeline.predict(new_wine)[0]
 
    # Map score to a label + color
    if prediction >= 7:
        label, color, bg = "Excellent 🌟", "#4ade80", "rgba(74, 222, 128, 0.12)"
    elif prediction >= 6:
        label, color, bg = "Good 👍", "#a3e635", "rgba(163, 230, 53, 0.12)"
    elif prediction >= 5:
        label, color, bg = "Average 🤷", "#facc15", "rgba(250, 204, 21, 0.12)"
    else:
        label, color, bg = "Below Average 👎", "#f87171", "rgba(248, 113, 113, 0.12)"
 
    st.markdown(
        f"""
        <div class="result-card" style="background:{bg}; border-color:{color}55;">
            <div class="score-number" style="color:{color};">{prediction:.2f}<span style="font-size:1.6rem; color:#cbb;"> / 10</span></div>
            <div class="score-label" style="color:{color};">{label}</div>
            <div class="score-sub">Predicted quality score from the trained model</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
 
    st.write("")
    st.progress(min(max(prediction / 10, 0.0), 1.0))
 
    with st.expander("📊 See input details & typical ranges"):
        typical = pd.DataFrame({
            "Feature": [FEATURE_INFO[k]["label"] for k in FEATURE_INFO],
            "Your Value": [values[k] for k in FEATURE_INFO],
            "Typical Default": [FEATURE_INFO[k]["default"] for k in FEATURE_INFO],
        }).set_index("Feature")
        st.dataframe(typical, use_container_width=True)
        st.bar_chart(typical)
 
st.markdown(
    """
    <hr style="border-color: rgba(255,255,255,0.08); margin-top: 2rem;">
    <p style="text-align:center; color:#8a7378; font-size:0.85rem;">
        Built with a scikit-learn pipeline · For educational purposes only
    </p>
    """,
    unsafe_allow_html=True,   
)