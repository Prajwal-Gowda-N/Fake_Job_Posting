import streamlit as st
import pandas as pd
import numpy as np
import re
import time
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib
import os
import json

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fake Job Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: #0f1117;
    }

    .main-title {
        font-family: 'Space Mono', monospace;
        font-size: 2.4rem;
        font-weight: 700;
        color: #00ff88;
        text-align: center;
        margin-bottom: 0.2rem;
        letter-spacing: -1px;
    }

    .sub-title {
        text-align: center;
        color: #888;
        font-size: 0.95rem;
        margin-bottom: 2rem;
        letter-spacing: 2px;
        text-transform: uppercase;
    }

    .metric-card {
        background: #1a1d27;
        border: 1px solid #2a2d3a;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
    }

    .result-fake {
        background: linear-gradient(135deg, #2d0a0a, #1a0505);
        border: 2px solid #ff4444;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
    }

    .result-real {
        background: linear-gradient(135deg, #0a2d1a, #051a0d);
        border: 2px solid #00ff88;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
    }

    .result-title {
        font-family: 'Space Mono', monospace;
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }

    .feature-pill {
        display: inline-block;
        background: #1a1d27;
        border: 1px solid #2a2d3a;
        border-radius: 20px;
        padding: 0.3rem 0.8rem;
        margin: 0.2rem;
        font-size: 0.8rem;
        color: #aaa;
    }

    .warning-flag {
        background: #2d1a0a;
        border-left: 3px solid #ff8800;
        border-radius: 4px;
        padding: 0.6rem 1rem;
        margin: 0.4rem 0;
        font-size: 0.9rem;
        color: #ffaa44;
    }

    .safe-flag {
        background: #0a2d1a;
        border-left: 3px solid #00ff88;
        border-radius: 4px;
        padding: 0.6rem 1rem;
        margin: 0.4rem 0;
        font-size: 0.9rem;
        color: #44ffaa;
    }

    .section-header {
        font-family: 'Space Mono', monospace;
        color: #00ff88;
        font-size: 1rem;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 1rem;
        border-bottom: 1px solid #2a2d3a;
        padding-bottom: 0.5rem;
    }

    div[data-testid="stSidebar"] {
        background: #0d1019;
        border-right: 1px solid #2a2d3a;
    }

    .stButton > button {
        background: linear-gradient(135deg, #00ff88, #00cc6a);
        color: #000;
        font-family: 'Space Mono', monospace;
        font-weight: 700;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.5rem;
        letter-spacing: 1px;
        width: 100%;
        transition: all 0.2s;
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 20px rgba(0,255,136,0.3);
    }

    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea,
    .stSelectbox > div > div {
        background: #1a1d27 !important;
        border: 1px solid #2a2d3a !important;
        color: #fff !important;
        border-radius: 8px !important;
    }

    .confidence-bar-container {
        background: #1a1d27;
        border-radius: 8px;
        height: 12px;
        margin: 0.5rem 0;
        overflow: hidden;
    }

    .stProgress > div > div {
        background: linear-gradient(90deg, #00ff88, #00cc6a);
    }

    label, .stSelectbox label {
        color: #aaa !important;
        font-size: 0.85rem !important;
        letter-spacing: 1px;
        text-transform: uppercase;
    }

    .uploadedFile {
        background: #1a1d27 !important;
        border: 1px solid #2a2d3a !important;
    }
</style>
""", unsafe_allow_html=True)


# ─── Synthetic Training Data ───────────────────────────────────────────────────
@st.cache_data
def generate_training_data():
    """Generate synthetic training data for demo purposes."""
    real_jobs = [
        {
            "title": "Senior Software Engineer", "company_profile": "We are a Fortune 500 tech company with 10000 employees worldwide.",
            "description": "We are looking for an experienced software engineer to join our team. You will work on building scalable backend systems using Python and Go. Requirements: 5+ years experience, strong CS fundamentals, experience with distributed systems.",
            "requirements": "Bachelor's degree in Computer Science or related field. 5+ years of software development experience. Proficiency in Python, Go, or Java.",
            "benefits": "Health insurance, 401k matching, flexible PTO, remote work options, annual bonus.",
            "employment_type": "Full-time", "required_experience": "Mid-Senior level",
            "required_education": "Bachelor's Degree", "industry": "Information Technology",
            "fraudulent": 0
        },
        {
            "title": "Data Analyst", "company_profile": "Analytics firm serving Fortune 100 companies since 1998.",
            "description": "Join our data team to help clients make data-driven decisions. You'll work with SQL, Python, and Tableau to build dashboards and reports. We value curiosity and clear communication.",
            "requirements": "2+ years experience in data analysis. Proficiency in SQL and Excel. Experience with Tableau or Power BI preferred.",
            "benefits": "Competitive salary, medical/dental/vision, 401k, professional development budget.",
            "employment_type": "Full-time", "required_experience": "Associate",
            "required_education": "Bachelor's Degree", "industry": "Financial Services",
            "fraudulent": 0
        },
        {
            "title": "Marketing Manager", "company_profile": "Consumer goods company with products in 50+ countries.",
            "description": "Lead our digital marketing team to drive brand awareness and lead generation. You will manage a team of 5 and own the marketing budget of $2M. Experience with SEO, paid media, and content marketing required.",
            "requirements": "5+ years marketing experience, 2+ years people management. Proficiency in Google Analytics, HubSpot. MBA preferred.",
            "benefits": "Base salary $90k-110k, bonus, equity, health benefits, 20 days PTO.",
            "employment_type": "Full-time", "required_experience": "Mid-Senior level",
            "required_education": "Bachelor's Degree", "industry": "Consumer Goods",
            "fraudulent": 0
        },
        {
            "title": "Registered Nurse - ICU", "company_profile": "Major hospital network with 3000+ beds across 12 hospitals.",
            "description": "We are hiring experienced ICU nurses to join our critical care team. You will provide direct patient care, administer medications, and coordinate with physicians. Sign-on bonus available.",
            "requirements": "Active RN license. 2+ years ICU experience. BLS and ACLS certification required.",
            "benefits": "Competitive pay, sign-on bonus, tuition reimbursement, comprehensive health benefits.",
            "employment_type": "Full-time", "required_experience": "Associate",
            "required_education": "Associate Degree", "industry": "Healthcare",
            "fraudulent": 0
        },
        {
            "title": "DevOps Engineer", "company_profile": "Cloud-native startup backed by top-tier VCs.",
            "description": "Build and maintain our CI/CD pipelines, Kubernetes infrastructure, and monitoring systems. You'll work closely with engineering teams to improve deployment velocity and system reliability. On-call rotation required.",
            "requirements": "3+ years DevOps experience. Strong knowledge of AWS or GCP. Experience with Terraform, Kubernetes, and Docker.",
            "benefits": "Equity package, $120k-150k base, unlimited PTO, home office stipend.",
            "employment_type": "Full-time", "required_experience": "Mid-Senior level",
            "required_education": "Bachelor's Degree", "industry": "Technology",
            "fraudulent": 0
        },
    ] * 30  # Repeat to get more samples

    fake_jobs = [
        {
            "title": "Work From Home - Make $5000/week GUARANTEED!", "company_profile": "",
            "description": "AMAZING opportunity!!! Make money from home in your spare time!!! No experience needed! Just follow our simple 3-step system and start earning TODAY! This is NOT a scam! Thousands already making money! Act NOW limited spots available!!!",
            "requirements": "Must be 18+. Must have internet access. NO EXPERIENCE NEEDED!!!",
            "benefits": "UNLIMITED INCOME POTENTIAL! Be your own boss! Work whenever you want!",
            "employment_type": "Part-time", "required_experience": "Not Applicable",
            "required_education": "Unspecified", "industry": "",
            "fraudulent": 1
        },
        {
            "title": "Online Data Entry Clerk - $35/hr No Experience", "company_profile": "",
            "description": "We need online data entry workers urgently. Earn $35 per hour working from home. No experience necessary. We provide all training. You must purchase our starter kit for $49.99 to get started. Money back guarantee!",
            "requirements": "None. Anyone can do this job! Just send us your information to get started.",
            "benefits": "Unlimited earning potential. Set your own hours.",
            "employment_type": "Part-time", "required_experience": "Not Applicable",
            "required_education": "Unspecified", "industry": "",
            "fraudulent": 1
        },
        {
            "title": "Mystery Shopper - Earn Up To $500 Daily Cash", "company_profile": "International Shopping Network",
            "description": "We need mystery shoppers immediately! Get paid to shop at stores and restaurants. Earn $300-$500 per day cash! We will mail you a check to cover your purchases. Simply deposit the check and wire us back the difference. Completely legitimate!",
            "requirements": "Must be able to receive and cash checks. Must have a bank account.",
            "benefits": "Cash payments. Flexible schedule. Keep some of the products you evaluate!",
            "employment_type": "Contract", "required_experience": "Not Applicable",
            "required_education": "Unspecified", "industry": "Retail",
            "fraudulent": 1
        },
        {
            "title": "Urgent Hiring: Financial Representative - Work Anywhere", "company_profile": "",
            "description": "URGENTLY hiring financial representatives worldwide! Process payments and transfers for our international clients. Receive payments to your personal bank account and forward to our corporate account keeping 10% commission. No taxes. No paperwork. 100% legal.",
            "requirements": "Must have bank account. Must be able to receive wire transfers. Good communication.",
            "benefits": "10% commission on all transfers. No experience needed. Immediate start.",
            "employment_type": "Part-time", "required_experience": "Not Applicable",
            "required_education": "Unspecified", "industry": "Financial Services",
            "fraudulent": 1
        },
        {
            "title": "Social Media Influencer Assistant - $75/hr", "company_profile": "Global Influencer Agency",
            "description": "Help top social media influencers manage their accounts! Like and share posts, gain followers for our clients. Pay is $75/hr deposited directly to PayPal or Bitcoin. We just need your social security number and banking details to set up payment. Start immediately!",
            "requirements": "Social media accounts required. Must provide personal banking information for direct deposit.",
            "benefits": "Work from anywhere. Flexible hours. Weekly PayPal payments.",
            "employment_type": "Part-time", "required_experience": "Not Applicable",
            "required_education": "Unspecified", "industry": "",
            "fraudulent": 1
        },
    ] * 20

    data = real_jobs + fake_jobs
    np.random.shuffle(data)
    return pd.DataFrame(data)


# ─── Feature Engineering ───────────────────────────────────────────────────────
def extract_features(df):
    """Extract handcrafted features from job postings."""
    features = pd.DataFrame()

    combined_text = (
        df.get('title', '').fillna('') + ' ' +
        df.get('description', '').fillna('') + ' ' +
        df.get('requirements', '').fillna('') + ' ' +
        df.get('company_profile', '').fillna('') + ' ' +
        df.get('benefits', '').fillna('')
    )

    # Text length features
    features['desc_length'] = df.get('description', '').fillna('').apply(len)
    features['req_length'] = df.get('requirements', '').fillna('').apply(len)
    features['company_profile_length'] = df.get('company_profile', '').fillna('').apply(len)

    # Missing field flags
    features['has_company_profile'] = (df.get('company_profile', '').fillna('') != '').astype(int)
    features['has_requirements'] = (df.get('requirements', '').fillna('') != '').astype(int)
    features['has_benefits'] = (df.get('benefits', '').fillna('') != '').astype(int)
    features['has_salary'] = combined_text.str.contains(r'\$[\d,]+|\d+k\b|salary|compensation', case=False, regex=True).astype(int)

    # Red flag patterns
    spam_words = ['guaranteed', 'unlimited', 'urgent', 'immediately', 'no experience needed',
                  'make money', 'earn cash', 'work from home', 'be your own boss',
                  'act now', 'limited time', '!!!', 'wire transfer', 'starter kit']
    features['spam_word_count'] = combined_text.apply(
        lambda x: sum(1 for w in spam_words if w.lower() in x.lower())
    )

    # Excessive punctuation
    features['exclamation_count'] = combined_text.str.count('!')
    features['caps_ratio'] = combined_text.apply(
        lambda x: sum(1 for c in x if c.isupper()) / max(len(x), 1)
    )

    # Vague salary promises
    features['vague_salary'] = combined_text.str.contains(
        r'up to \$|earn \$|make \$|per hour|per week|per day', case=False, regex=True
    ).astype(int)

    # Requires personal info upfront
    features['asks_personal_info'] = combined_text.str.contains(
        r'ssn|social security|bank account|credit card|wire|bitcoin|paypal', case=False, regex=True
    ).astype(int)

    # Employment type encoding
    emp_map = {'Full-time': 0, 'Part-time': 1, 'Contract': 2, 'Temporary': 3, 'Other': 4}
    features['employment_type_enc'] = df.get('employment_type', '').fillna('Other').map(emp_map).fillna(4)

    # Education encoding
    edu_map = {'Bachelor\'s Degree': 0, 'Master\'s Degree': 0, 'Associate Degree': 1,
               'High School or equivalent': 2, 'Unspecified': 3, 'Some College Coursework Completed': 1}
    features['education_enc'] = df.get('required_education', '').fillna('Unspecified').map(edu_map).fillna(3)

    return features, combined_text


# ─── Model Training ────────────────────────────────────────────────────────────
@st.cache_resource
def train_model():
    df = generate_training_data()
    handcrafted_features, text_data = extract_features(df)
    labels = df['fraudulent'].values

    # TF-IDF on combined text
    tfidf = TfidfVectorizer(max_features=500, ngram_range=(1, 2), stop_words='english')
    tfidf_features = tfidf.fit_transform(text_data).toarray()

    # Combine
    X = np.hstack([handcrafted_features.values, tfidf_features])
    y = labels

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'report': classification_report(y_test, y_pred, output_dict=True),
        'confusion': confusion_matrix(y_test, y_pred).tolist()
    }

    return model, tfidf, handcrafted_features.columns.tolist(), metrics


def predict_job(model, tfidf, feature_cols, job_data):
    df = pd.DataFrame([job_data])
    handcrafted_features, text_data = extract_features(df)
    tfidf_features = tfidf.transform(text_data).toarray()
    X = np.hstack([handcrafted_features.values, tfidf_features])
    prob = model.predict_proba(X)[0]
    pred = model.predict(X)[0]
    return pred, prob


def get_red_flags(job_data):
    flags = []
    combined = ' '.join([
        job_data.get('title', ''), job_data.get('description', ''),
        job_data.get('requirements', ''), job_data.get('company_profile', ''),
        job_data.get('benefits', '')
    ]).lower()

    if not job_data.get('company_profile', '').strip():
        flags.append(("⚠️ No company profile provided", "warning"))
    if combined.count('!') > 5:
        flags.append(("⚠️ Excessive exclamation marks detected", "warning"))
    if 'no experience needed' in combined or 'no experience necessary' in combined:
        flags.append(("⚠️ 'No experience needed' — common in scam postings", "warning"))
    if any(w in combined for w in ['guaranteed', 'unlimited income', 'make money fast']):
        flags.append(("⚠️ Unrealistic income guarantees", "warning"))
    if any(w in combined for w in ['wire transfer', 'bitcoin', 'paypal', 'bank account']):
        flags.append(("🚨 Requests financial info or wire transfers", "critical"))
    if any(w in combined for w in ['ssn', 'social security', 'credit card']):
        flags.append(("🚨 Asks for sensitive personal information upfront", "critical"))
    if 'starter kit' in combined or 'registration fee' in combined or 'purchase' in combined:
        flags.append(("🚨 Requires upfront payment to start job", "critical"))
    if not job_data.get('requirements', '').strip():
        flags.append(("⚠️ No requirements listed — suspicious for any professional role", "warning"))
    if len(job_data.get('description', '')) < 100:
        flags.append(("⚠️ Very short job description", "warning"))
    if re.search(r'earn \$\d+.*per (hour|day|week)', combined):
        flags.append(("⚠️ Vague or unrealistic pay promises", "warning"))

    safe_signs = []
    if job_data.get('company_profile', '').strip():
        safe_signs.append("✅ Company profile provided")
    if job_data.get('benefits', '').strip():
        safe_signs.append("✅ Benefits clearly listed")
    if len(job_data.get('description', '')) > 300:
        safe_signs.append("✅ Detailed job description")
    if job_data.get('requirements', '').strip():
        safe_signs.append("✅ Clear requirements specified")
    if re.search(r'degree|bachelor|master|certification', combined):
        safe_signs.append("✅ Specific educational requirements")

    return flags, safe_signs


# ─── App Layout ───────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">🔍 Fake Job Detector</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">AI-Powered Job Posting Authenticity Analysis</p>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### 🤖 Model Info")
    st.markdown("---")

    with st.spinner("Training model..."):
        model, tfidf, feature_cols, metrics = train_model()

    st.success("Model Ready!")
    st.markdown(f"**Accuracy:** `{metrics['accuracy']*100:.1f}%`")
    st.markdown(f"**Precision (Fake):** `{metrics['report']['1']['precision']*100:.1f}%`")
    st.markdown(f"**Recall (Fake):** `{metrics['report']['1']['recall']*100:.1f}%`")
    st.markdown(f"**F1 Score (Fake):** `{metrics['report']['1']['f1-score']*100:.1f}%`")

    st.markdown("---")
    st.markdown("### 🧠 Algorithm")
    st.markdown("""
    - **Gradient Boosting Classifier**
    - TF-IDF text features (500 features)
    - 10+ handcrafted red-flag signals
    - Trained on synthetic labeled data
    """)

    st.markdown("---")
    st.markdown("### ⚠️ Common Red Flags")
    red_flags_list = [
        "No company profile",
        "Upfront payment required",
        "Unrealistic salary promises",
        "Requests personal/bank info",
        "Excessive punctuation!!!",
        "No experience required",
        "Vague job description"
    ]
    for flag in red_flags_list:
        st.markdown(f"• {flag}")

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔍 Analyze Job", "📊 Batch Analysis", "📈 Model Performance"])

# ─────────────────────────── TAB 1: Single Job ────────────────────────────────
with tab1:
    st.markdown('<p class="section-header">Enter Job Details</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        title = st.text_input("Job Title", placeholder="e.g. Senior Software Engineer")
        employment_type = st.selectbox("Employment Type", ["Full-time", "Part-time", "Contract", "Temporary", "Other"])
        required_education = st.selectbox("Required Education",
            ["Bachelor's Degree", "Master's Degree", "Associate Degree",
             "High School or equivalent", "Some College Coursework Completed", "Unspecified"])
    with col2:
        required_experience = st.selectbox("Experience Level",
            ["Entry level", "Associate", "Mid-Senior level", "Director", "Executive", "Not Applicable"])
        industry = st.text_input("Industry", placeholder="e.g. Information Technology")
        company_profile = st.text_area("Company Profile", placeholder="Brief description of the company...", height=100)

    description = st.text_area("Job Description *", placeholder="Full job description...", height=150)
    requirements = st.text_area("Requirements", placeholder="Skills, qualifications, experience required...", height=100)
    benefits = st.text_area("Benefits", placeholder="Salary, perks, health insurance...", height=80)

    if st.button("🔍 Analyze This Job Posting"):
        if not title or not description:
            st.error("Please provide at least a Job Title and Description.")
        else:
            job_data = {
                'title': title, 'company_profile': company_profile,
                'description': description, 'requirements': requirements,
                'benefits': benefits, 'employment_type': employment_type,
                'required_experience': required_experience,
                'required_education': required_education, 'industry': industry
            }

            with st.spinner("Analyzing job posting..."):
                time.sleep(0.8)
                pred, prob = predict_job(model, tfidf, feature_cols, job_data)
                flags, safe_signs = get_red_flags(job_data)

            st.markdown("---")
            st.markdown('<p class="section-header">Analysis Result</p>', unsafe_allow_html=True)

            fake_prob = prob[1] * 100
            real_prob = prob[0] * 100

            if pred == 1:
                st.markdown(f"""
                <div class="result-fake">
                    <p class="result-title" style="color:#ff4444">⚠️ LIKELY FAKE</p>
                    <p style="color:#ff8888; font-size:1.1rem;">This job posting shows signs of fraud</p>
                    <p style="color:#ff4444; font-size:2rem; font-weight:700; font-family:'Space Mono',monospace;">{fake_prob:.1f}% Fake Probability</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-real">
                    <p class="result-title" style="color:#00ff88">✅ LIKELY LEGITIMATE</p>
                    <p style="color:#88ffcc; font-size:1.1rem;">This job posting appears to be genuine</p>
                    <p style="color:#00ff88; font-size:2rem; font-weight:700; font-family:'Space Mono',monospace;">{real_prob:.1f}% Legitimate Probability</p>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("")
            col_r, col_f = st.columns(2)
            with col_r:
                st.metric("✅ Legitimate Probability", f"{real_prob:.1f}%")
                st.progress(real_prob / 100)
            with col_f:
                st.metric("⚠️ Fake Probability", f"{fake_prob:.1f}%")
                st.progress(fake_prob / 100)

            st.markdown("---")
            flag_col, safe_col = st.columns(2)

            with flag_col:
                st.markdown("**🚩 Red Flags Detected**")
                if flags:
                    for flag, severity in flags:
                        color = "#ff4444" if severity == "critical" else "#ff8800"
                        bg = "#2d0a0a" if severity == "critical" else "#2d1a0a"
                        st.markdown(f'<div style="background:{bg};border-left:3px solid {color};border-radius:4px;padding:0.5rem 1rem;margin:0.3rem 0;color:{color};font-size:0.9rem;">{flag}</div>', unsafe_allow_html=True)
                else:
                    st.info("No major red flags detected.")

            with safe_col:
                st.markdown("**✅ Positive Signals**")
                if safe_signs:
                    for sign in safe_signs:
                        st.markdown(f'<div style="background:#0a2d1a;border-left:3px solid #00ff88;border-radius:4px;padding:0.5rem 1rem;margin:0.3rem 0;color:#44ffaa;font-size:0.9rem;">{sign}</div>', unsafe_allow_html=True)
                else:
                    st.warning("Few positive signals found.")


# ─────────────────────────── TAB 2: Batch Analysis ───────────────────────────
with tab2:
    st.markdown('<p class="section-header">Batch CSV Analysis</p>', unsafe_allow_html=True)
    st.markdown("Upload a CSV file with job postings. Expected columns: `title`, `description`, `company_profile`, `requirements`, `benefits`, `employment_type`, `required_education`, `required_experience`, `industry`")

    uploaded_file = st.file_uploader("Upload CSV", type=['csv'])

    if uploaded_file:
        df_upload = pd.read_csv(uploaded_file)
        st.success(f"Loaded {len(df_upload)} job postings.")
        st.dataframe(df_upload.head(5), use_container_width=True)

        if st.button("🔍 Analyze All Postings"):
            results = []
            progress = st.progress(0)
            status = st.empty()

            for i, row in df_upload.iterrows():
                job_data = {
                    'title': str(row.get('title', '')),
                    'company_profile': str(row.get('company_profile', '')),
                    'description': str(row.get('description', '')),
                    'requirements': str(row.get('requirements', '')),
                    'benefits': str(row.get('benefits', '')),
                    'employment_type': str(row.get('employment_type', 'Full-time')),
                    'required_experience': str(row.get('required_experience', 'Mid-Senior level')),
                    'required_education': str(row.get('required_education', "Bachelor's Degree")),
                    'industry': str(row.get('industry', ''))
                }
                pred, prob = predict_job(model, tfidf, feature_cols, job_data)
                results.append({
                    'title': job_data['title'],
                    'prediction': '⚠️ FAKE' if pred == 1 else '✅ LEGITIMATE',
                    'fake_probability': f"{prob[1]*100:.1f}%",
                    'real_probability': f"{prob[0]*100:.1f}%",
                    'risk_level': 'HIGH' if prob[1] > 0.7 else ('MEDIUM' if prob[1] > 0.4 else 'LOW')
                })
                progress.progress((i + 1) / len(df_upload))
                status.text(f"Analyzing {i+1}/{len(df_upload)}...")

            status.empty()
            results_df = pd.DataFrame(results)

            fake_count = sum(1 for r in results if '⚠️' in r['prediction'])
            real_count = len(results) - fake_count

            m1, m2, m3 = st.columns(3)
            m1.metric("Total Analyzed", len(results))
            m2.metric("⚠️ Suspected Fake", fake_count)
            m3.metric("✅ Likely Legitimate", real_count)

            st.dataframe(results_df, use_container_width=True)

            csv_out = results_df.to_csv(index=False)
            st.download_button("⬇️ Download Results CSV", csv_out, "fake_job_results.csv", "text/csv")
    else:
        st.markdown("**Or try with sample data:**")
        if st.button("📋 Load Sample Data"):
            sample = generate_training_data().sample(10)[
                ['title', 'description', 'company_profile', 'requirements',
                 'benefits', 'employment_type', 'required_education', 'fraudulent']
            ]
            st.dataframe(sample, use_container_width=True)


# ─────────────────────────── TAB 3: Model Performance ─────────────────────────
with tab3:
    st.markdown('<p class="section-header">Model Performance Metrics</p>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Overall Accuracy", f"{metrics['accuracy']*100:.1f}%")
    with col2:
        st.metric("Fake Precision", f"{metrics['report']['1']['precision']*100:.1f}%")
    with col3:
        st.metric("Fake Recall", f"{metrics['report']['1']['recall']*100:.1f}%")
    with col4:
        st.metric("F1 Score (Fake)", f"{metrics['report']['1']['f1-score']*100:.1f}%")

    st.markdown("---")
    st.markdown("**Confusion Matrix**")
    cm = metrics['confusion']
    cm_df = pd.DataFrame(cm,
        index=['Actual: Legitimate', 'Actual: Fake'],
        columns=['Predicted: Legitimate', 'Predicted: Fake']
    )
    st.dataframe(cm_df, use_container_width=True)

    st.markdown("---")
    st.markdown("**Full Classification Report**")
    report_df = pd.DataFrame(metrics['report']).transpose().round(3)
    st.dataframe(report_df, use_container_width=True)

    st.markdown("---")
    st.markdown("**How the Model Works**")
    st.markdown("""
    The model combines two types of features:

    **1. Handcrafted Rule-Based Features:**
    - Text length (description, requirements, company profile)
    - Presence of company profile, requirements, benefits
    - Count of spam/scam keywords
    - Exclamation mark frequency
    - ALL CAPS ratio
    - Salary vagueness patterns
    - Requests for personal/financial info
    - Employment type and education level encoding

    **2. TF-IDF Text Features:**
    - 500 most important word/phrase combinations
    - Unigrams and bigrams
    - English stopwords removed

    These features are fed into a **Gradient Boosting Classifier** — an ensemble method that builds decision trees sequentially, each correcting errors of the previous.
    """)

# ─── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<p style="text-align:center;color:#555;font-size:0.8rem;">AI-Based Fake Job Posting Detection System &nbsp;|&nbsp; For educational purposes &nbsp;|&nbsp; Not for production use</p>',
    unsafe_allow_html=True
)