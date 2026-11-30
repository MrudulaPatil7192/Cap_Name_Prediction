import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------
# 1. PAGE CONFIG & POWER BI THEME STYLING
# ---------------------------------------------------------
st.set_page_config(
    page_title="MHT-CET Admission Predictor | BI Analytics",
    page_icon="🎓",
    layout="wide",
)

# Custom CSS to mimic Power BI cards, header, and KPI tiles
st.markdown(
    """
<style>
    .main { background-color: #F3F2F1; }
    .pbi-header {
        background-color: #111111;
        padding: 14px 24px;
        border-radius: 6px;
        color: #FFFFFF;
        border-left: 6px solid #F2C811;
        margin-bottom: 20px;
    }
    .pbi-card {
        background-color: #FFFFFF;
        padding: 18px;
        border-radius: 6px;
        box-shadow: 0 1.6px 3.6px 0 rgba(0,0,0,0.13);
        border-top: 3px solid #F2C811;
    }
    .kpi-title { font-size: 13px; color: #605E5C; font-weight: 600; text-transform: uppercase; }
    .kpi-value { font-size: 24px; color: #201F1E; font-weight: 700; margin-top: 4px; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 2. LOAD MODELS
# ---------------------------------------------------------
@st.cache_resource
def load_models():
    course_model = joblib.load("CourseName_model (2).pkl")
    clg_model = joblib.load("Clgname_model (2).pkl")
    return course_model, clg_model


try:
    course_model, clg_model = load_models()
except Exception as e:
    st.error(
        f"Error loading pickle files: {e}. Ensure scikit-learn==1.6.1 is installed."
    )
    st.stop()

# ---------------------------------------------------------
# 3. HEADER BANNER
# ---------------------------------------------------------
st.markdown(
    """
<div class="pbi-header">
    <h2 style="margin:0; font-size:22px;">📊 MHT-CET College & Course Prediction Dashboard</h2>
    <p style="margin:2px 0 0 0; font-size:13px; color:#D2D0CE;">Interactive Random Forest Inference & Admission Probability Explorer</p>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# 4. POWER BI STYLE FILTER PANE (SIDEBAR)
# ---------------------------------------------------------
st.sidebar.markdown("### 🎛️ Slicers & Student Inputs")

prediction_mode = st.sidebar.radio(
    "Prediction Mode",
    [
        "Predict Both (Two-Stage)",
        "Predict College (Given Course)",
        "Predict Course (Given College)",
    ],
)

st.sidebar.markdown("---")
merit_no = st.sidebar.number_input(
    "Merit Number", min_value=1, max_value=200000, value=12500, step=100
)
percentile = st.sidebar.slider(
    "MHT-CET Percentile",
    min_value=0.0,
    max_value=100.0,
    value=92.50,
    step=0.01,
)

# NOTE: If your models were trained with LabelEncoders, replace the integer inputs
# below with dropdowns mapped to your encoder's classes.
gender = st.sidebar.number_input("Gender (Encoded ID)", min_value=0, value=0)
category = st.sidebar.number_input("Category (Encoded ID)", min_value=0, value=0)
seat_allotted = st.sidebar.number_input(
    "Seat Allotted (Encoded ID)", min_value=0, value=0
)

# Conditional inputs based on prediction mode
known_course = st.sidebar.number_input(
    "Course Name (Encoded ID)",
    min_value=0,
    value=0,
    disabled=(prediction_mode == "Predict Course (Given College)"),
)
known_clg = st.sidebar.number_input(
    "Institute Name (Encoded ID)",
    min_value=0,
    value=0,
    disabled=(prediction_mode == "Predict College (Given Course)"),
)

# ---------------------------------------------------------
# 5. MODEL INFERENCE
# ---------------------------------------------------------
# Feature order verified from your pickle files:
# CourseName_model: ['Merit Number', 'MHTCET Percentile', 'Gender', 'Category', 'Seat Alloted', 'Institute Name']
# Clgname_model:    ['Merit Number', 'MHTCET Percentile', 'Gender', 'Category', 'Seat Alloted', 'Course Name']

pred_course, pred_clg = None, None
course_probs, clg_probs = None, None

if prediction_mode == "Predict Course (Given College)":
    X_course = pd.DataFrame(
        [[merit_no, percentile, gender, category, seat_allotted, known_clg]],
        columns=course_model.feature_names_in_,
    )
    pred_course = course_model.predict(X_course)[0]
    course_probs = course_model.predict_proba(X_course)[0]
    pred_clg = known_clg

elif prediction_mode == "Predict College (Given Course)":
    X_clg = pd.DataFrame(
        [[merit_no, percentile, gender, category, seat_allotted, known_course]],
        columns=clg_model.feature_names_in_,
    )
    pred_clg = clg_model.predict(X_clg)[0]
    clg_probs = clg_model.predict_proba(X_clg)[0]
    pred_course = known_course

else:  # Two-Stage Prediction
    X_course = pd.DataFrame(
        [[merit_no, percentile, gender, category, seat_allotted, known_clg]],
        columns=course_model.feature_names_in_,
    )
    pred_course = course_model.predict(X_course)[0]
    course_probs = course_model.predict_proba(X_course)[0]

    X_clg = pd.DataFrame(
        [[merit_no, percentile, gender, category, seat_allotted, pred_course]],
        columns=clg_model.feature_names_in_,
    )
    pred_clg = clg_model.predict(X_clg)[0]
    clg_probs = clg_model.predict_proba(X_clg)[0]

# ---------------------------------------------------------
# 6. KPI CARDS ROW
# ---------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(
        f"""<div class="pbi-card"><div class="kpi-title">Predicted Institute ID</div>
        <div class="kpi-value">{pred_clg}</div></div>""",
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        f"""<div class="pbi-card"><div class="kpi-title">Predicted Course ID</div>
        <div class="kpi-value">{pred_course}</div></div>""",
        unsafe_allow_html=True,
    )

with col3:
    clg_conf = f"{np.max(clg_probs)*100:.1f}%" if clg_probs is not None else "N/A"
    st.markdown(
        f"""<div class="pbi-card"><div class="kpi-title">College Confidence</div>
        <div class="kpi-value">{clg_conf}</div></div>""",
        unsafe_allow_html=True,
    )

with col4:
    crs_conf = (
        f"{np.max(course_probs)*100:.1f}%" if course_probs is not None else "N/A"
    )
    st.markdown(
        f"""<div class="pbi-card"><div class="kpi-title">Course Confidence</div>
        <div class="kpi-value">{crs_conf}</div></div>""",
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------
# 7. POWER BI INTERACTIVE CHARTS
# ---------------------------------------------------------
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.markdown("#### 🏛️ Top College Recommendations (Probability)")
    if clg_probs is not None:
        df_clg_prob = (
            pd.DataFrame({
                "College ID": clg_model.classes_.astype(str),
                "Probability (%)": clg_probs * 100,
            })
            .sort_values(by="Probability (%)", ascending=False)
            .head(10)
        )

        fig_clg = px.bar(
            df_clg_prob,
            x="Probability (%)",
            y="College ID",
            orientation="h",
            color="Probability (%)",
            color_continuous_scale=["#01B8AA", "#374649", "#F2C811"],
        )
        fig_clg.update_layout(
            yaxis={"categoryorder": "total ascending"},
            height=350,
            margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(fig_clg, use_container_width=True)
    else:
        st.info("Switch mode to predict College probabilities.")

with chart_col2:
    st.markdown("#### 📚 Top Course Recommendations (Probability)")
    if course_probs is not None:
        df_crs_prob = (
            pd.DataFrame({
                "Course ID": course_model.classes_.astype(str),
                "Probability (%)": course_probs * 100,
            })
            .sort_values(by="Probability (%)", ascending=False)
            .head(10)
        )

        fig_crs = px.bar(
            df_crs_prob,
            x="Probability (%)",
            y="Course ID",
            orientation="h",
            color="Probability (%)",
            color_continuous_scale=["#01B8AA", "#374649", "#FD625E"],
        )
        fig_crs.update_layout(
            yaxis={"categoryorder": "total ascending"},
            height=350,
            margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(fig_crs, use_container_width=True)
    else:
        st.info("Switch mode to predict Course probabilities.")

# ---------------------------------------------------------
# 8. FEATURE IMPORTANCE VISUAL
# ---------------------------------------------------------
st.markdown("#### 🔍 Model Feature Importance Comparison")
fi_df = pd.DataFrame({
    "Feature": [
        "Merit Number",
        "MHTCET Percentile",
        "Gender",
        "Category",
        "Seat Alloted",
        "Target Counterpart",
    ],
    "College Model Importance": clg_model.feature_importances_,
    "Course Model Importance": course_model.feature_importances_,
})
fig_fi = px.bar(
    fi_df,
    x="Feature",
    y=["College Model Importance", "Course Model Importance"],
    barmode="group",
    color_discrete_sequence=["#01B8AA", "#F2C811"],
)
fig_fi.update_layout(height=300, margin=dict(l=10, r=10, t=20, b=10))
st.plotly_chart(fig_fi, use_container_width=True)
