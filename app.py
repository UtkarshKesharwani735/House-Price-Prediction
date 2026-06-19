import streamlit as st

# Page Configuration
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"   # ← Ye line sidebar hamesha khula rakhegi
)

# Baaki aapka code...

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")

BASE = os.path.dirname(os.path.abspath(__file__))

# ════════════════════ ERROR HANDLING: Safe Loading ════════════════════
REQUIRED_FILES = [
    "best_house_model.pkl", "scaler.pkl", "label_encoders.pkl",
    "feature_names.pkl", "location_list.pkl", "area_type_list.pkl",
    "model_comparison.pkl", "feature_importance.pkl", "best_model_name.pkl",
    "price_stats.pkl", "cv_scores.pkl", "location_price_trend.pkl",
    "bhk_price_trend.pkl", "sqft_bounds.pkl"
]

@st.cache_resource(ttl=0)
def load_artifacts():
    missing = [f for f in REQUIRED_FILES if not os.path.exists(os.path.join(BASE, f))]
    if missing:
        return None, missing

    try:
        data = {}
        data['model']       = joblib.load(os.path.join(BASE, "best_house_model.pkl"))
        data['scaler']      = joblib.load(os.path.join(BASE, "scaler.pkl"))
        data['encoders']    = joblib.load(os.path.join(BASE, "label_encoders.pkl"))
        data['features']    = joblib.load(os.path.join(BASE, "feature_names.pkl"))
        data['locations']   = joblib.load(os.path.join(BASE, "location_list.pkl"))
        data['area_types']  = joblib.load(os.path.join(BASE, "area_type_list.pkl"))
        data['comparison']  = joblib.load(os.path.join(BASE, "model_comparison.pkl"))
        data['importance']  = joblib.load(os.path.join(BASE, "feature_importance.pkl"))
        data['best_name']   = joblib.load(os.path.join(BASE, "best_model_name.pkl"))
        data['price_stats'] = joblib.load(os.path.join(BASE, "price_stats.pkl"))
        data['cv_scores']   = joblib.load(os.path.join(BASE, "cv_scores.pkl"))
        data['loc_trend']   = joblib.load(os.path.join(BASE, "location_price_trend.pkl"))
        data['bhk_trend']   = joblib.load(os.path.join(BASE, "bhk_price_trend.pkl"))
        data['sqft_bounds'] = joblib.load(os.path.join(BASE, "sqft_bounds.pkl"))
        return data, None
    except Exception as e:
        return None, [f"Error loading files: {str(e)}"]

artifacts, load_error = load_artifacts()

# ── If files missing, show clear error instead of crashing ──
if artifacts is None:
    st.error("⚠️ **App could not start — required model files are missing or corrupted.**")
    st.markdown("**Missing/Problem files:**")
    for f in (load_error or []):
        st.markdown(f"- `{f}`")
    st.info(
        "👉 Run the training notebook in `notebooks/` to regenerate these files, "
        "then place them in the same folder as `app.py`."
    )
    st.stop()

model           = artifacts['model']
scaler          = artifacts['scaler']
label_encoders  = artifacts['encoders']
feature_names   = artifacts['features']
location_list   = artifacts['locations']
area_type_list  = artifacts['area_types']
model_comparison = artifacts['comparison']
feature_importance = artifacts['importance']
best_model_name = artifacts['best_name']
price_stats     = artifacts['price_stats']
cv_scores       = artifacts['cv_scores']
location_trend  = artifacts['loc_trend']
bhk_trend       = artifacts['bhk_trend']
sqft_bounds     = artifacts['sqft_bounds']

# ════════════════════ SESSION STATE ════════════════════
if 'theme' not in st.session_state:
    st.session_state.theme = 'dark'
if 'page' not in st.session_state:
    st.session_state.page = 'Home'
if 'history' not in st.session_state:
    st.session_state.history = []

# ════════════════════ THEME CSS ════════════════════
def get_theme_css(theme):
    if theme == 'dark':
        return """
        .stApp { background: #0f1117; }
        .txt-main { color: #f1f5f9; }
        .txt-sub { color: #64748b; }
        .card-bg { background: #1a1f2e; border: 1px solid #2a2f3e; }
        .sidebar-bg { background: #14182b; }
        """
    else:
        return """
        .stApp { background: #f8fafc; }
        .txt-main { color: #0f172a; }
        .txt-sub { color: #475569; }
        .card-bg { background: #ffffff; border: 1px solid #e2e8f0; }
        .sidebar-bg { background: #f1f5f9; }
        """

theme_css = get_theme_css(st.session_state.theme)

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
{theme_css}
#MainMenu, footer, header {{ visibility: hidden; }}
.block-container {{ padding-top: 1.5rem; padding-bottom: 1.5rem; }}

.hero {{
    background: linear-gradient(135deg, #1a1f2e 0%, #232a45 50%, #1a1f2e 100%);
    border: 1px solid #2a2f3e; border-radius: 20px;
    padding: 2.5rem 2rem; text-align: center; margin-bottom: 2rem;
}}
.hero-tag {{
    display: inline-block; background: rgba(99,102,241,0.15); color: #818cf8;
    border: 1px solid rgba(99,102,241,0.3); border-radius: 20px;
    padding: 0.3rem 1rem; font-size: 0.78rem; font-weight: 600;
    letter-spacing: 0.1em; text-transform: uppercase; margin-bottom: 1rem;
}}
.hero h1 {{ color: #f1f5f9; font-size: 2.4rem; font-weight: 800; margin: 0 0 0.4rem 0; }}
.hero h1 span {{ color: #818cf8; }}
.hero p {{ color: #94a3b8; font-size: 0.95rem; margin: 0; }}

.card {{
    border-radius: 16px; padding: 1.6rem; margin-bottom: 1.2rem;
}}
.card-title {{
    color: #94a3b8; font-size: 0.7rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.12em; margin-bottom: 1.2rem;
}}
.result-wrap {{
    background: linear-gradient(135deg, #1a1f2e, #1e1b4b);
    border: 1px solid rgba(99,102,241,0.3); border-radius: 20px;
    padding: 2.2rem; text-align: center; margin: 0.8rem 0; position: relative;
}}
.result-wrap::before {{
    content: ""; position: absolute; top: 0; left: 0; right: 0;
    height: 3px; background: linear-gradient(90deg, #6366f1, #818cf8, #6366f1);
    border-radius: 20px 20px 0 0;
}}
.result-label {{ color: #94a3b8; font-size: 0.82rem; text-transform: uppercase;
                letter-spacing: 0.08em; margin-bottom: 0.4rem; }}
.result-price {{ color: #a5b4fc; font-size: 2.8rem; font-weight: 800;
                letter-spacing: -0.02em; line-height: 1.1; }}
.result-range {{ color: #94a3b8; font-size: 0.95rem; margin-top: 0.6rem; }}
.result-note {{ color: #64748b; font-size: 0.78rem; margin-top: 0.7rem; }}
.accuracy-badge {{
    display: inline-block; background: rgba(16,185,129,0.1); color: #34d399;
    border: 1px solid rgba(16,185,129,0.25); border-radius: 20px;
    padding: 0.25rem 0.9rem; font-size: 0.75rem; font-weight: 600; margin-top: 0.5rem;
}}
.summary-row {{ display: flex; justify-content: space-between;
               padding: 0.55rem 0; border-bottom: 1px solid rgba(128,128,128,0.15); }}
.summary-row:last-child {{ border-bottom: none; }}
.summary-key {{ color: #94a3b8; font-size: 0.83rem; }}
.summary-val {{ color: #e2e8f0; font-size: 0.85rem; font-weight: 600; }}

div[data-testid="stButton"] > button {{
    width: 100%; background: linear-gradient(135deg, #6366f1, #4f46e5);
    color: white; border: none; padding: 0.85rem; border-radius: 12px;
    font-size: 1rem; font-weight: 700; margin-top: 0.5rem;
}}
div[data-testid="stButton"] > button:hover {{ opacity: 0.88; }}

[data-testid="stSidebar"] h2 {{ color: #818cf8 !important; font-size: 1.1rem !important; }}
.sidebar-info-box {{
    background: rgba(99,102,241,0.06); border: 1px solid rgba(99,102,241,0.15);
    border-radius: 12px; padding: 1rem; margin-bottom: 1rem;
}}
.sidebar-label {{ color: #64748b; font-size: 0.7rem; text-transform: uppercase;
                 letter-spacing: 0.08em; margin-bottom: 0.2rem; }}
.sidebar-value {{ color: #e2e8f0; font-size: 0.95rem; font-weight: 700; margin-bottom: 0.6rem; }}

.compare-card-A {{
    background: linear-gradient(135deg, #1a1f2e, #1e2a4a);
    border: 1px solid rgba(99,102,241,0.35);
    border-radius: 18px; padding: 1.8rem; text-align: center;
}}
.compare-card-B {{
    background: linear-gradient(135deg, #1a1f2e, #2a1e3a);
    border: 1px solid rgba(167,139,250,0.35);
    border-radius: 18px; padding: 1.8rem; text-align: center;
}}
.compare-label-A {{ color: #818cf8; font-size: 0.72rem; font-weight: 700;
                    text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.6rem; }}
.compare-label-B {{ color: #c4b5fd; font-size: 0.72rem; font-weight: 700;
                    text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.6rem; }}
.compare-price {{ color: #e2e8f0; font-size: 2rem; font-weight: 800; margin-bottom: 0.3rem; }}
.compare-sub {{ color: #94a3b8; font-size: 0.78rem; }}
.winner-badge {{
    display: inline-block; background: rgba(16,185,129,0.12); color: #34d399;
    border: 1px solid rgba(16,185,129,0.3); border-radius: 50px;
    padding: 0.5rem 1.4rem; font-size: 0.85rem; font-weight: 700; margin-top: 1rem;
}}
.metric-info-box {{
    background: rgba(59,130,246,0.08); border: 1px solid rgba(59,130,246,0.2);
    border-radius: 12px; padding: 1rem 1.2rem; margin-bottom: 1rem; font-size: 0.85rem;
    color: #93c5fd;
}}
</style>
""", unsafe_allow_html=True)

# ════════════════════ HELPER: SAFE PREDICTION ════════════════════
def predict_price(area_type, location, total_sqft, bath, balcony, bhk):
    """Predict price with full input validation and error handling."""
    errors = []

    # ── Input Validation ──
    if total_sqft <= 0:
        errors.append("Total Sqft must be greater than 0.")
    if total_sqft < sqft_bounds['min_sqft'] * 0.3:
        errors.append(f"Total Sqft seems too small (minimum realistic: ~{int(sqft_bounds['min_sqft'])} sqft).")
    if total_sqft > sqft_bounds['max_sqft'] * 1.5:
        errors.append(f"Total Sqft seems unrealistically large (maximum in training data: ~{int(sqft_bounds['max_sqft'])} sqft).")
    if bhk <= 0:
        errors.append("BHK must be at least 1.")
    if bath <= 0:
        errors.append("Bathrooms must be at least 1.")
    if balcony < 0:
        errors.append("Balconies cannot be negative.")
    if bath > bhk + 3:
        errors.append("Number of bathrooms looks unusually high compared to BHK. Please double check.")

    if errors:
        return None, None, errors

    try:
        raw = {
            'area_type'  : area_type,
            'location'   : location,
            'total_sqft' : total_sqft,
            'bath'       : bath,
            'balcony'    : balcony,
            'bhk'        : bhk,
        }
        input_df = pd.DataFrame([raw])
        if input_df['location'][0] not in label_encoders['location'].classes_:
            input_df['location'] = 'Other'
        for col in ['area_type', 'location']:
            input_df[col] = label_encoders[col].transform(input_df[col])

        input_df['sqft_per_bhk'] = input_df['total_sqft'] / (input_df['bhk'] + 1)
        input_df['bath_per_bhk'] = input_df['bath'] / (input_df['bhk'] + 1)
        input_df['total_rooms']  = input_df['bhk'] + input_df['bath']

        input_df = input_df[feature_names]
        price = model.predict(scaler.transform(input_df))[0]
        price = max(price, 0)
        return price, raw, None
    except Exception as e:
        return None, None, [f"Prediction failed due to an internal error: {str(e)}"]

# ════════════════════ SIDEBAR: NAVIGATION + SETTINGS ════════════════════
with st.sidebar:
    st.markdown("## 🧭 Navigation")
    page = st.radio(
        "Go to",
        ["🏠 Home", "🔍 Predict Price", "⚖️ Compare Properties",
         "📊 Model Comparison", "📈 Price Trends", "🕘 History"],
        label_visibility="collapsed"
    )
    st.session_state.page = page

    st.markdown("---")
    st.markdown("## 🎨 Appearance")
    theme_choice = st.toggle("🌙 Dark Mode", value=(st.session_state.theme == 'dark'))
    st.session_state.theme = 'dark' if theme_choice else 'light'

    st.markdown("---")
    st.markdown("## ℹ️ Model Information")
    st.markdown(f"""
    <div class="sidebar-info-box">
        <div class="sidebar-label">Model Used</div>
        <div class="sidebar-value">{best_model_name}</div>
        <div class="sidebar-label">Dataset Size</div>
        <div class="sidebar-value">13,320 Houses</div>
        <div class="sidebar-label">Cross-Val R² (5-Fold)</div>
        <div class="sidebar-value">{model_comparison['CV_Mean'][best_model_name]:.4f}</div>
        <div class="sidebar-label">Mean Absolute Error</div>
        <div class="sidebar-value">₹{model_comparison['MAE'][best_model_name]:.2f} Lakhs</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🧩 Top Features Used")
    for feat in feature_importance[:5]:
        st.markdown(f"""
        <div style="display:flex; justify-content:space-between; padding:0.3rem 0;
                    border-bottom:1px solid rgba(128,128,128,0.15); font-size:0.78rem;">
            <span>{feat['Feature']}</span><span><b>{feat['Importance_%']}%</b></span>
        </div>
        """, unsafe_allow_html=True)

# ════════════════════ PAGE: HOME ════════════════════
if st.session_state.page == "🏠 Home":
    st.markdown("""
    <div class="hero">
        <div class="hero-tag">🏠 AI-Powered Estimation</div>
        <h1>House <span>Price Predictor</span></h1>
        <p>An end-to-end Machine Learning system to estimate residential property prices in Bengaluru</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    stat_items = [
        ("13,320", "Properties Trained"),
        (f"{model_comparison['CV_Mean'][best_model_name]:.2%}", "Cross-Val R² Score"),
        (f"{len(location_list)}+", "Locations Covered"),
        ("3", "ML Models Compared"),
    ]
    for col, (num, label) in zip([c1, c2, c3, c4], stat_items):
        col.markdown(f"""
        <div class="card card-bg" style="text-align:center;">
            <div style="font-size:1.6rem; font-weight:800;" class="txt-main">{num}</div>
            <div style="font-size:0.72rem; text-transform:uppercase; letter-spacing:0.08em;" class="txt-sub">{label}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### 🗺️ What you can do here")
    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown("""
        <div class="card card-bg">
            <h4>🔍 Predict Price</h4>
            <p class="txt-sub">Enter property details and get an instant price estimate with a confidence range.</p>
        </div>
        """, unsafe_allow_html=True)
    with f2:
        st.markdown("""
        <div class="card card-bg">
            <h4>⚖️ Compare Properties</h4>
            <p class="txt-sub">Compare two properties side-by-side to see which offers better value.</p>
        </div>
        """, unsafe_allow_html=True)
    with f3:
        st.markdown("""
        <div class="card card-bg">
            <h4>📊 Model Comparison</h4>
            <p class="txt-sub">See how Linear Regression, Random Forest, and Gradient Boosting perform.</p>
        </div>
        """, unsafe_allow_html=True)

    st.info("👈 Use the sidebar to navigate between Predict, Compare, Model Comparison, Price Trends, and History.")

# ════════════════════ PAGE: PREDICT PRICE ════════════════════
elif st.session_state.page == "🔍 Predict Price":
    st.markdown("""
    <div class="hero">
        <div class="hero-tag">🔍 Single Prediction</div>
        <h1>Predict <span>House Price</span></h1>
        <p>Enter property details to get an instant, data-driven price estimate</p>
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns([1.1, 0.9], gap="large")

    with left:
        st.markdown('<div class="card card-bg"><div class="card-title">📐 Property Details</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            area_type  = st.selectbox("Area Type", area_type_list, key="s_area_type")
            location   = st.selectbox("Location", location_list, key="s_location")
            total_sqft = st.number_input("Total Sqft", min_value=1, max_value=100000, value=1200, step=50, key="s_sqft")
        with c2:
            bhk     = st.number_input("BHK", min_value=1, max_value=20, value=3, step=1, key="s_bhk")
            bath    = st.number_input("Bathrooms", min_value=1, max_value=20, value=2, step=1, key="s_bath")
            balcony = st.number_input("Balconies", min_value=0, max_value=10, value=1, step=1, key="s_balcony")
        st.markdown('</div>', unsafe_allow_html=True)
        predict_btn = st.button("Get Price Estimate →", key="s_predict")

    with right:
        if predict_btn:
            price, raw, errors = predict_price(area_type, location, total_sqft, bath, balcony, bhk)

            if errors:
                st.error("⚠️ **Please fix the following before predicting:**")
                for e in errors:
                    st.markdown(f"- {e}")
            else:
                rmse_margin = model_comparison['RMSE'][best_model_name]
                lower = max(price - rmse_margin, 0)
                upper = price + rmse_margin

                st.markdown(f"""
                <div class="result-wrap">
                    <div class="result-label">Predicted House Price</div>
                    <div class="result-price">&#8377; {price:.2f} Lakhs</div>
                    <div class="result-range">Possible Range: &#8377;{lower:.2f}L &ndash; &#8377;{upper:.2f}L</div>
                    <div class="accuracy-badge">✓ {best_model_name} · 5-Fold CV R² = {model_comparison["CV_Mean"][best_model_name]:.3f}</div>
                    <div class="result-note">{total_sqft} sqft &nbsp;·&nbsp; {bhk} BHK &nbsp;·&nbsp; {location}</div>
                </div>
                """, unsafe_allow_html=True)

                # Save to history
                st.session_state.history.append({
                    'Time': datetime.now().strftime('%H:%M:%S'),
                    'Location': location,
                    'Sqft': total_sqft,
                    'BHK': bhk,
                    'Predicted Price (L)': round(price, 2)
                })

                chart_data = pd.DataFrame({
                    'Category': ['Predicted Price', 'Average Price', 'Maximum Price'],
                    'Price (Lakhs)': [price, price_stats['mean'], price_stats['max']]
                }).set_index('Category')

                st.markdown('<div class="card card-bg"><div class="card-title">📊 Price Comparison</div>', unsafe_allow_html=True)
                st.bar_chart(chart_data, color="#6366f1")
                st.markdown('</div>', unsafe_allow_html=True)

                st.markdown('<div class="card card-bg"><div class="card-title">📋 Input Summary</div>', unsafe_allow_html=True)
                icons = {"area_type":"🏗","location":"📍","total_sqft":"📐","bath":"🚿","balcony":"🌿","bhk":"🛏"}
                rows = ""
                for k, v in raw.items():
                    unit = " sqft" if k == "total_sqft" else ""
                    dv = f"{v:,}{unit}" if isinstance(v, (int, float)) else str(v)
                    rows += f'<div class="summary-row"><span class="summary-key">{icons.get(k,"")} {k.replace("_"," ").title()}</span><span class="summary-val">{dv}</span></div>'
                st.markdown(rows, unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="card card-bg" style="text-align:center; padding:3rem 1.5rem;">
                <div style="font-size:3.5rem; margin-bottom:1rem;">🏠</div>
                <div class="txt-main" style="font-size:1.05rem; font-weight:600; margin-bottom:0.5rem;">Ready to Estimate</div>
                <div class="txt-sub" style="font-size:0.85rem; line-height:1.7;">
                    Fill in the property details on the left<br>and click <strong>Get Price Estimate</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)

# ════════════════════ PAGE: COMPARE PROPERTIES ════════════════════
elif st.session_state.page == "⚖️ Compare Properties":
    st.markdown("""
    <div class="hero">
        <div class="hero-tag">⚖️ Side-by-Side Analysis</div>
        <h1>Compare <span>Two Properties</span></h1>
        <p>See which property offers better value for money</p>
    </div>
    """, unsafe_allow_html=True)

    colA, colB = st.columns(2, gap="large")
    with colA:
        st.markdown("#### 🏠 Property A")
        a_area_type  = st.selectbox("Area Type", area_type_list, key="a_area_type")
        a_location   = st.selectbox("Location", location_list, key="a_location")
        a_total_sqft = st.number_input("Total Sqft", min_value=1, max_value=100000, value=1200, step=50, key="a_sqft")
        a_bhk        = st.number_input("BHK", min_value=1, max_value=20, value=3, step=1, key="a_bhk")
        a_bath       = st.number_input("Bathrooms", min_value=1, max_value=20, value=2, step=1, key="a_bath")
        a_balcony    = st.number_input("Balconies", min_value=0, max_value=10, value=1, step=1, key="a_balcony")
    with colB:
        st.markdown("#### 🏡 Property B")
        b_area_type  = st.selectbox("Area Type", area_type_list, key="b_area_type")
        b_location   = st.selectbox("Location", location_list, index=min(1, len(location_list)-1), key="b_location")
        b_total_sqft = st.number_input("Total Sqft", min_value=1, max_value=100000, value=1500, step=50, key="b_sqft")
        b_bhk        = st.number_input("BHK", min_value=1, max_value=20, value=4, step=1, key="b_bhk")
        b_bath       = st.number_input("Bathrooms", min_value=1, max_value=20, value=3, step=1, key="b_bath")
        b_balcony    = st.number_input("Balconies", min_value=0, max_value=10, value=2, step=1, key="b_balcony")

    compare_btn = st.button("⚖️ Compare Properties", key="compare_btn")

    if compare_btn:
        price_a, raw_a, errors_a = predict_price(a_area_type, a_location, a_total_sqft, a_bath, a_balcony, a_bhk)
        price_b, raw_b, errors_b = predict_price(b_area_type, b_location, b_total_sqft, b_bath, b_balcony, b_bhk)

        if errors_a or errors_b:
            if errors_a:
                st.error("⚠️ **Property A errors:**")
                for e in errors_a: st.markdown(f"- {e}")
            if errors_b:
                st.error("⚠️ **Property B errors:**")
                for e in errors_b: st.markdown(f"- {e}")
        else:
            rmse_margin = model_comparison['RMSE'][best_model_name]
            resA, resB = st.columns(2, gap="large")
            with resA:
                st.markdown(f"""
                <div class="compare-card-A">
                    <div class="compare-label-A">Property A &middot; {a_location}</div>
                    <div class="compare-price">&#8377; {price_a:.2f} L</div>
                    <div class="compare-sub">{a_total_sqft} sqft &middot; {a_bhk} BHK &middot; {a_bath} Bath</div>
                    <div class="compare-sub">Range: &#8377;{max(price_a-rmse_margin,0):.2f}L &ndash; &#8377;{price_a+rmse_margin:.2f}L</div>
                </div>
                """, unsafe_allow_html=True)
            with resB:
                st.markdown(f"""
                <div class="compare-card-B">
                    <div class="compare-label-B">Property B &middot; {b_location}</div>
                    <div class="compare-price">&#8377; {price_b:.2f} L</div>
                    <div class="compare-sub">{b_total_sqft} sqft &middot; {b_bhk} BHK &middot; {b_bath} Bath</div>
                    <div class="compare-sub">Range: &#8377;{max(price_b-rmse_margin,0):.2f}L &ndash; &#8377;{price_b+rmse_margin:.2f}L</div>
                </div>
                """, unsafe_allow_html=True)

            diff = abs(price_a - price_b)
            pct_diff = (diff / max(price_a, price_b)) * 100 if max(price_a, price_b) > 0 else 0
            cheaper = "Property A" if price_a < price_b else "Property B"
            cheaper_loc = a_location if price_a < price_b else b_location

            st.markdown(f"""
            <div style="text-align:center; margin-top:1.2rem;">
                <div class="winner-badge">💰 {cheaper} ({cheaper_loc}) is &#8377;{diff:.2f} Lakhs cheaper ({pct_diff:.1f}% less)</div>
            </div>
            """, unsafe_allow_html=True)

            chart_df = pd.DataFrame({
                'Property': ['Property A', 'Property B'],
                'Predicted Price (Lakhs)': [price_a, price_b]
            }).set_index('Property')
            st.markdown('<div class="card card-bg" style="margin-top:1.2rem;"><div class="card-title">📊 Price Comparison Chart</div>', unsafe_allow_html=True)
            st.bar_chart(chart_df, color="#a78bfa")
            st.markdown('</div>', unsafe_allow_html=True)

            compare_table = pd.DataFrame({
                'Feature': ['Area Type', 'Location', 'Total Sqft', 'BHK', 'Bathrooms', 'Balconies', 'Predicted Price (L)'],
                'Property A': [a_area_type, a_location, a_total_sqft, a_bhk, a_bath, a_balcony, f"₹{price_a:.2f}"],
                'Property B': [b_area_type, b_location, b_total_sqft, b_bhk, b_bath, b_balcony, f"₹{price_b:.2f}"],
            })
            st.markdown('<div class="card card-bg"><div class="card-title">📋 Detailed Feature Comparison</div>', unsafe_allow_html=True)
            st.dataframe(compare_table, use_container_width=True, hide_index=True)
            st.markdown('</div>', unsafe_allow_html=True)

# ════════════════════ PAGE: MODEL COMPARISON ════════════════════
elif st.session_state.page == "📊 Model Comparison":
    st.markdown("""
    <div class="hero">
        <div class="hero-tag">📊 Model Benchmarking</div>
        <h1>Model <span>Comparison</span></h1>
        <p>Random Forest vs Gradient Boosting vs Linear Regression</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="metric-info-box">
        ℹ️ <b>Note on Metrics:</b> This is a <b>regression</b> problem (predicting a continuous price value),
        not a classification problem. Therefore Accuracy, Precision, Recall, and F1 Score do not apply here —
        those metrics are used when predicting discrete categories/classes. Instead, the correct metrics for
        regression are <b>R² Score</b> (variance explained), <b>MAE</b> (average error), <b>RMSE</b>
        (penalizes large errors), and <b>5-Fold Cross-Validation R²</b> (real-world generalization accuracy).
    </div>
    """, unsafe_allow_html=True)

    comp_df = pd.DataFrame(model_comparison)[['CV_Mean', 'CV_Std', 'R2', 'MAE', 'RMSE']].round(4)
    comp_df.columns = ['CV R² (mean)', 'CV R² (std)', 'Test R²', 'MAE (₹L)', 'RMSE (₹L)']
    comp_df = comp_df.sort_values('CV R² (mean)', ascending=False)

    st.markdown('<div class="card card-bg"><div class="card-title">📋 Full Comparison Table</div>', unsafe_allow_html=True)
    st.dataframe(comp_df, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.markdown('<div class="card card-bg"><div class="card-title">🎯 Cross-Validation R² Score</div>', unsafe_allow_html=True)
        st.bar_chart(comp_df[['CV R² (mean)']], color="#10b981")
        st.markdown('</div>', unsafe_allow_html=True)
    with chart_col2:
        st.markdown('<div class="card card-bg"><div class="card-title">📉 Error Metrics (MAE & RMSE)</div>', unsafe_allow_html=True)
        st.bar_chart(comp_df[['MAE (₹L)', 'RMSE (₹L)']], color=["#f59e0b", "#ef4444"])
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card card-bg"><div class="card-title">🏆 Winner</div>', unsafe_allow_html=True)
    winner = comp_df.index[0]
    st.success(f"**{winner}** achieved the best generalization performance with a 5-Fold Cross-Validation R² of **{comp_df.loc[winner, 'CV R² (mean)']:.4f}**.")
    st.markdown('</div>', unsafe_allow_html=True)

# ════════════════════ PAGE: PRICE TRENDS ════════════════════
elif st.session_state.page == "📈 Price Trends":
    st.markdown("""
    <div class="hero">
        <div class="hero-tag">📈 Market Insights</div>
        <h1>Price <span>Trends</span></h1>
        <p>How price varies by location and BHK configuration</p>
    </div>
    """, unsafe_allow_html=True)

    t1, t2 = st.columns(2)
    with t1:
        st.markdown('<div class="card card-bg"><div class="card-title">📍 Avg Price by Location (Top 10)</div>', unsafe_allow_html=True)
        loc_df = pd.DataFrame(list(location_trend.items()), columns=['Location', 'Price']).set_index('Location')
        st.bar_chart(loc_df, color="#6366f1")
        st.markdown('</div>', unsafe_allow_html=True)
    with t2:
        st.markdown('<div class="card card-bg"><div class="card-title">🛏 Avg Price by BHK</div>', unsafe_allow_html=True)
        bhk_df = pd.DataFrame(list(bhk_trend.items()), columns=['BHK', 'Price']).set_index('BHK')
        st.line_chart(bhk_df, color="#10b981")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card card-bg"><div class="card-title">📊 Dataset Price Statistics</div>', unsafe_allow_html=True)
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Min Price", f"₹{price_stats['min']:.1f}L")
    s2.metric("Mean Price", f"₹{price_stats['mean']:.1f}L")
    s3.metric("Median Price", f"₹{price_stats['50%']:.1f}L")
    s4.metric("Max Price", f"₹{price_stats['max']:.1f}L")
    st.markdown('</div>', unsafe_allow_html=True)

# ════════════════════ PAGE: HISTORY ════════════════════
elif st.session_state.page == "🕘 History":
    st.markdown("""
    <div class="hero">
        <div class="hero-tag">🕘 Session History</div>
        <h1>Prediction <span>History</span></h1>
        <p>All predictions made during this session</p>
    </div>
    """, unsafe_allow_html=True)

    if len(st.session_state.history) == 0:
        st.markdown("""
        <div class="card card-bg" style="text-align:center; padding:3rem 1.5rem;">
            <div style="font-size:3rem; margin-bottom:1rem;">🕘</div>
            <div class="txt-main" style="font-weight:600;">No predictions yet</div>
            <div class="txt-sub" style="font-size:0.85rem;">Go to "Predict Price" to make your first prediction.</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown('<div class="card card-bg"><div class="card-title">📜 Your Predictions This Session</div>', unsafe_allow_html=True)
        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df, use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)

        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.rerun()

st.markdown("""
<div style="text-align:center; padding:1.5rem 0 0.5rem; color:#475569; font-size:0.76rem;">
    House Price Prediction System &nbsp;·&nbsp; Multiple ML Models Compared via Cross-Validation &nbsp;·&nbsp; Built with Streamlit
</div>
""", unsafe_allow_html=True)
