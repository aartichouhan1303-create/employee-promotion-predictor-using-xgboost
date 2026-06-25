
import streamlit as st
import pandas as pd
import pickle

# Load Model
with open("XGBClassifier_model.pkl", "rb") as file:
    model = pickle.load(file)

# Page Config
st.set_page_config(
    page_title="Employee Promotion Prediction Dashboard",
    page_icon="📈",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.stApp{
    background: linear-gradient(135deg,#0f172a,#1e293b);
}

.main-title{
    text-align:center;
    color:white;
    font-size:42px;
    font-weight:bold;
}

.sub-title{
    text-align:center;
    color:#d1d5db;
    font-size:18px;
    margin-bottom:30px;
}

div[data-testid="stMetric"]{
    background-color:#1f2937;
    padding:15px;
    border-radius:12px;
    border:1px solid #374151;
}

.stButton>button{
    width:100%;
    background-color:#2563eb;
    color:white;
    font-size:18px;
    border-radius:10px;
}
</style>
""", unsafe_allow_html=True)

# Title
st.markdown(
    '<p class="main-title">📈 Employee Promotion Prediction Dashboard</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="sub-title">Predict whether an employee is likely to get promoted</p>',
    unsafe_allow_html=True
)

# Input Layout
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 18, 65, 30)

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    years_company = st.number_input(
        "Years at Company",
        0, 40, 5
    )

    job_role = st.selectbox(
        "Job Role",
        ["Manager", "Analyst", "Developer"]
    )

with col2:
    monthly_income = st.number_input(
        "Monthly Income",
        10000, 200000, 50000
    )

    work_life_balance = st.slider(
        "Work-Life Balance",
        1, 5, 3
    )

    job_satisfaction = st.slider(
        "Job Satisfaction",
        1, 5, 3
    )

    performance_rating = st.slider(
        "Performance Rating",
        1, 5, 3
    )

    num_promotions = st.number_input(
        "Number of Promotions",
        0, 10, 0
    )

# Encoding
gender_encoded = 1 if gender == "Male" else 0

job_mapping = {
    "Manager": 0,
    "Analyst": 1,
    "Developer": 2
}

job_role_encoded = job_mapping[job_role]

# Prediction Button
if st.button("🔍 Predict Promotion"):

    input_data = pd.DataFrame({
        'Age':[age],
        'Gender':[gender_encoded],
        'Years at Company':[years_company],
        'Job Role':[job_role_encoded],
        'Monthly Income':[monthly_income],
        'Work-Life Balance':[work_life_balance],
        'Job Satisfaction':[job_satisfaction],
        'Performance Rating':[performance_rating],
        'Number of Promotions':[num_promotions]
    })

    prediction = model.predict(input_data)

    st.markdown("---")

    if prediction[0] == 1:
        st.success("🎉 Employee is likely to get PROMOTED")
    else:
        st.error("❌ Employee is NOT likely to get promoted")

    # Dashboard Metrics
    st.subheader("📊 Employee Dashboard")

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("Age", age)
    m2.metric("Experience", f"{years_company} Years")
    m3.metric("Income", f"₹{monthly_income:,}")
    m4.metric("Promotions", num_promotions)

    st.markdown("---")

    # Performance Chart
    st.subheader("📈 Performance Analysis")

    chart_data = pd.DataFrame({
        "Feature": [
            "Work-Life Balance",
            "Job Satisfaction",
            "Performance Rating"
        ],
        "Score": [
            work_life_balance,
            job_satisfaction,
            performance_rating
        ]
    })

    st.bar_chart(
        chart_data.set_index("Feature")
    )

    # Employee Summary
    st.subheader("📋 Employee Summary")

    summary = pd.DataFrame({
        "Feature": [
            "Gender",
            "Job Role",
            "Years at Company",
            "Monthly Income",
            "Performance Rating",
            "Promotions"
        ],
        "Value": [
            gender,
            job_role,
            years_company,
            f"₹{monthly_income:,}",
            performance_rating,
            num_promotions
        ]
    })

    st.dataframe(summary, use_container_width=True)

