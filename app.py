# =============================================================================
# AI-Based Employee Insider Threat Detection - Streamlit Application
# Author: Final Year B.Tech IT Project
# Description: Complete ML-powered insider threat detection web application
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import os
import warnings
import time
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                               ExtraTreesClassifier)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report, roc_curve,
                              precision_recall_curve)
from imblearn.over_sampling import SMOTE
from sklearn.feature_selection import mutual_info_classif

warnings.filterwarnings('ignore')

# ─── PAGE CONFIGURATION ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Insider Threat Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── GLOBAL STYLES ───────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Import Fonts ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Outfit:wght@400;600;700&display=swap');

    /* ── Root Variables ── */
    :root {
        --primary: #6C63FF;
        --secondary: #FF6584;
        --success: #00C9A7;
        --warning: #FFD93D;
        --danger: #FF6B6B;
        --dark: #0D0D1A;
        --card-bg: rgba(255,255,255,0.05);
        --border: rgba(108,99,255,0.3);
    }

    /* ── Main Background ── */
    .stApp {
        background: linear-gradient(135deg, #0D0D1A 0%, #1A1A2E 50%, #16213E 100%);
        font-family: 'Inter', sans-serif;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1A1A2E 0%, #16213E 100%);
        border-right: 1px solid rgba(108,99,255,0.3);
    }
    [data-testid="stSidebar"] .stRadio label {
        color: #A0AEC0 !important;
        font-size: 0.95rem;
    }

    /* ── Metric Cards ── */
    [data-testid="stMetric"] {
        background: rgba(108,99,255,0.1);
        border: 1px solid rgba(108,99,255,0.3);
        border-radius: 12px;
        padding: 1rem;
    }
    [data-testid="stMetricLabel"] { color: #A0AEC0 !important; }
    [data-testid="stMetricValue"] { color: #FFFFFF !important; font-weight: 700 !important; }

    /* ── Custom Cards ── */
    .hero-card {
        background: linear-gradient(135deg, rgba(108,99,255,0.2), rgba(255,101,132,0.1));
        border: 1px solid rgba(108,99,255,0.4);
        border-radius: 20px;
        padding: 2.5rem;
        margin: 1rem 0;
        text-align: center;
    }
    .hero-title {
        font-family: 'Outfit', sans-serif;
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #6C63FF, #FF6584);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .hero-subtitle {
        color: #A0AEC0;
        font-size: 1.1rem;
        margin-bottom: 1.5rem;
    }

    /* ── Section Headers ── */
    .section-header {
        font-family: 'Outfit', sans-serif;
        font-size: 1.6rem;
        font-weight: 700;
        color: #FFFFFF;
        padding: 0.5rem 0;
        border-bottom: 2px solid #6C63FF;
        margin-bottom: 1.5rem;
    }

    /* ── Status Cards ── */
    .status-normal {
        background: linear-gradient(135deg, rgba(0,201,167,0.2), rgba(0,201,167,0.05));
        border: 2px solid #00C9A7;
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
    }
    .status-warning {
        background: linear-gradient(135deg, rgba(255,217,61,0.2), rgba(255,217,61,0.05));
        border: 2px solid #FFD93D;
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
    }
    .status-threat {
        background: linear-gradient(135deg, rgba(255,107,107,0.2), rgba(255,107,107,0.05));
        border: 2px solid #FF6B6B;
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
    }

    /* ── Feature Cards ── */
    .feature-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(108,99,255,0.25);
        border-radius: 14px;
        padding: 1.2rem 1.5rem;
        margin: 0.5rem 0;
        transition: all 0.3s ease;
    }

    /* ── Info Box ── */
    .info-box {
        background: rgba(108,99,255,0.1);
        border-left: 4px solid #6C63FF;
        border-radius: 0 8px 8px 0;
        padding: 1rem 1.5rem;
        margin: 0.8rem 0;
        color: #E2E8F0;
    }

    /* ── Table Styles ── */
    .dataframe { color: #E2E8F0 !important; }
    .stDataFrame { border-radius: 10px; overflow: hidden; }

    /* ── Buttons ── */
    .stButton > button {
        background: linear-gradient(135deg, #6C63FF, #FF6584);
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        font-size: 1rem;
        padding: 0.6rem 2rem;
        transition: all 0.3s ease;
        width: 100%;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(108,99,255,0.4);
    }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #1A1A2E; }
    ::-webkit-scrollbar-thumb { background: #6C63FF; border-radius: 3px; }

    /* ── Plotly ── */
    .js-plotly-plot .plotly { border-radius: 12px; }

    /* ── Risk Meter ── */
    .risk-label {
        font-size: 1.1rem;
        font-weight: 600;
        text-align: center;
        padding: 0.5rem;
        border-radius: 8px;
        margin-top: 0.5rem;
    }

    /* ── Badge ── */
    .badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-purple { background: rgba(108,99,255,0.2); color: #6C63FF; border: 1px solid #6C63FF; }
    .badge-green  { background: rgba(0,201,167,0.2);  color: #00C9A7; border: 1px solid #00C9A7; }
    .badge-red    { background: rgba(255,107,107,0.2); color: #FF6B6B; border: 1px solid #FF6B6B; }

    h1, h2, h3, h4 { color: #FFFFFF !important; }
    p, li { color: #CBD5E0; }
    .stMarkdown p { color: #CBD5E0; }
</style>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
#  DATA LOADING & PREPROCESSING
# ═════════════════════════════════════════════════════════════════════════════

@st.cache_data
def load_data():
    """Load and return the raw dataset."""
    base = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base, "dataset", "employee_threat_dataset_100_rows.csv")
    df = pd.read_csv(path)
    return df


@st.cache_data
def preprocess_data(df_raw):
    """
    Full preprocessing pipeline:
      1. Clean data
      2. Feature engineering
      3. Encoding & scaling
    Returns processed df and helper objects.
    """
    df = df_raw.copy()

    # ── 1. Drop duplicates & fix missing values ──
    df.drop_duplicates(inplace=True)
    df['USB_Device_Usage'].fillna(df['USB_Device_Usage'].median(), inplace=True)
    df['Behavior_Risk_Score'].fillna(df['Behavior_Risk_Score'].median(), inplace=True)
    df['External_Website_Visits'].fillna(df['External_Website_Visits'].median(), inplace=True)

    # ── 2. Remove outliers via IQR (numerical cols only, only from normal class) ──
    num_cols = ['Daily_Login_Count', 'Failed_Login_Attempts', 'USB_Device_Usage',
                'Sensitive_File_Access', 'Confidential_File_Downloads',
                'Email_Attachments_Sent', 'External_Website_Visits',
                'Behavior_Risk_Score']
    df_normal = df[df['Threat_Status'] == 0]
    df_threat = df[df['Threat_Status'] == 1]
    
    Q1_norm = df_normal[num_cols].quantile(0.25)
    Q3_norm = df_normal[num_cols].quantile(0.75)
    IQR_norm = Q3_norm - Q1_norm
    
    normal_mask = ~((df_normal[num_cols] < (Q1_norm - 1.5 * IQR_norm)) | (df_normal[num_cols] > (Q3_norm + 1.5 * IQR_norm))).any(axis=1)
    df_normal_cleaned = df_normal[normal_mask]
    
    df = pd.concat([df_normal_cleaned, df_threat], ignore_index=True)

    # ── 3. Feature Engineering ──
    df['Activity_Score'] = (df['Daily_Login_Count'] +
                            df['USB_Device_Usage'] +
                            df['Sensitive_File_Access'])
    df['Security_Risk_Index'] = (df['Behavior_Risk_Score'] +
                                  df['Failed_Login_Attempts'] +
                                  df['Previous_Warnings'])

    # ── 4. Label Encoding ──
    le_dept  = LabelEncoder()
    le_priv  = LabelEncoder()
    df['Department_enc']    = le_dept.fit_transform(df['Department'])
    df['Remote_Work_enc']   = (df['Remote_Work'] == 'Yes').astype(int)
    df['After_Hours_enc']   = (df['After_Hours_Login'] == 'Yes').astype(int)
    df['VPN_Usage_enc']     = (df['VPN_Usage'] == 'Yes').astype(int)
    df['Privilege_Level_enc'] = le_priv.fit_transform(df['Privilege_Level'])

    # ── 5. Feature matrix ──
    feature_cols = [
        'Department_enc', 'Years_of_Experience', 'Remote_Work_enc',
        'Daily_Login_Count', 'Failed_Login_Attempts', 'USB_Device_Usage',
        'Sensitive_File_Access', 'Confidential_File_Downloads',
        'After_Hours_enc', 'VPN_Usage_enc', 'Email_Attachments_Sent',
        'External_Website_Visits', 'Privilege_Level_enc',
        'Previous_Warnings', 'Behavior_Risk_Score',
        'Activity_Score', 'Security_Risk_Index'
    ]
    X = df[feature_cols]
    y = df['Threat_Status']

    # ── 6. Scaling ──
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=feature_cols)

    return df, X_scaled, y, scaler, le_dept, le_priv, feature_cols


@st.cache_data
def train_models(X_scaled, y):
    """Train all 8 classifiers with SMOTE + GridSearchCV tuning."""
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    # SMOTE
    smote = SMOTE(random_state=42)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

    # ── Base models ──
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Decision Tree':       DecisionTreeClassifier(random_state=42),
        'Random Forest':       RandomForestClassifier(random_state=42),
        'KNN':                 KNeighborsClassifier(),
        'SVM':                 SVC(probability=True, random_state=42),
        'Naive Bayes':         GaussianNB(),
        'Gradient Boosting':   GradientBoostingClassifier(random_state=42),
        'Extra Trees':         ExtraTreesClassifier(random_state=42),
    }

    # ── GridSearch configs ──
    grid_params = {
        'Random Forest':     {'n_estimators': [50, 100], 'max_depth': [None, 5, 10]},
        'Decision Tree':     {'max_depth': [None, 3, 5, 10], 'min_samples_split': [2, 5]},
        'Gradient Boosting': {'n_estimators': [50, 100], 'learning_rate': [0.05, 0.1]},
    }

    results   = {}
    trained   = {}
    best_model_name = None
    best_f1 = -1

    for name, model in models.items():
        t0 = time.time()
        if name in grid_params:
            gs = GridSearchCV(model, grid_params[name], cv=3,
                              scoring='f1', n_jobs=-1)
            gs.fit(X_train_sm, y_train_sm)
            clf = gs.best_estimator_
        else:
            clf = model
            clf.fit(X_train_sm, y_train_sm)
        train_time = time.time() - t0

        t1 = time.time()
        y_pred  = clf.predict(X_test)
        pred_time = time.time() - t1
        y_prob  = clf.predict_proba(X_test)[:, 1]

        cv_scores = cross_val_score(clf, X_scaled, y, cv=5, scoring='accuracy')

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score(y_test, y_pred, zero_division=0)
        f1   = f1_score(y_test, y_pred, zero_division=0)
        auc  = roc_auc_score(y_test, y_prob)
        cm   = confusion_matrix(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        prec_c, rec_c, _ = precision_recall_curve(y_test, y_prob)

        results[name] = {
            'Accuracy': round(acc, 4),
            'Precision': round(prec, 4),
            'Recall': round(rec, 4),
            'F1 Score': round(f1, 4),
            'ROC-AUC': round(auc, 4),
            'CV Mean': round(cv_scores.mean(), 4),
            'CV Std': round(cv_scores.std(), 4),
            'Train Time': round(train_time, 4),
            'Predict Time': round(pred_time, 6),
            'Confusion Matrix': cm,
            'FPR': fpr, 'TPR': tpr,
            'Precision Curve': prec_c,
            'Recall Curve': rec_c,
        }
        trained[name] = clf

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name

    return results, trained, best_model_name, X_test, y_test


def get_feature_importance(trained_models, feature_cols):
    """Extract feature importance from Random Forest."""
    rf = trained_models.get('Random Forest')
    if rf and hasattr(rf, 'feature_importances_'):
        imp = pd.Series(rf.feature_importances_, index=feature_cols)
        return imp.sort_values(ascending=False)
    return None


def save_best_model(trained_models, best_model_name, scaler, le_dept, le_priv, feature_cols):
    """Persist the best model + preprocessing objects."""
    base = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base, "models", "best_model.pkl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump({
        'model': trained_models[best_model_name],
        'scaler': scaler,
        'le_dept': le_dept,
        'le_priv': le_priv,
        'feature_cols': feature_cols,
        'model_name': best_model_name,
    }, path)
    return path


def load_best_model():
    """Load persisted best model bundle."""
    base = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base, "models", "best_model.pkl")
    if os.path.exists(path):
        return joblib.load(path)
    return None


# ─── PLOT HELPERS ─────────────────────────────────────────────────────────────

DARK_BG    = "#0D0D1A"
CARD_BG    = "#1A1A2E"
GRID_COLOR = "rgba(255,255,255,0.07)"
TEXT_COLOR = "#E2E8F0"
PALETTE    = ['#6C63FF', '#FF6584', '#00C9A7', '#FFD93D', '#A855F7', '#3B82F6']

def plotly_layout(title="", xlab="", ylab=""):
    return dict(
        title=dict(text=title, font=dict(color=TEXT_COLOR, size=16, family="Outfit")),
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font=dict(color=TEXT_COLOR, family="Inter"),
        xaxis=dict(title=xlab, gridcolor=GRID_COLOR, color=TEXT_COLOR,
                   zerolinecolor=GRID_COLOR),
        yaxis=dict(title=ylab, gridcolor=GRID_COLOR, color=TEXT_COLOR,
                   zerolinecolor=GRID_COLOR),
        legend=dict(bgcolor="rgba(0,0,0,0.3)", bordercolor=GRID_COLOR),
        margin=dict(l=40, r=20, t=50, b=40),
    )


# ═════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1.2rem 0;">
        <div style="font-size:3rem;">🛡️</div>
        <div style="font-family:'Outfit',sans-serif; font-size:1.2rem;
                    font-weight:700; color:#FFFFFF; margin-top:0.5rem;">
            InsiderShield AI
        </div>
        <div style="color:#A0AEC0; font-size:0.8rem; margin-top:0.3rem;">
            Employee Threat Detection
        </div>
    </div>
    <hr style="border-color:rgba(108,99,255,0.3); margin:0.5rem 0 1rem 0;">
    """, unsafe_allow_html=True)

    page = st.radio(
        "📌 Navigation",
        ["🏠 Home", "📊 Dataset Overview", "📈 Exploratory Data Analysis",
         "🏆 Model Performance", "🔮 Prediction", "ℹ️ About"],
        label_visibility="collapsed"
    )

    st.markdown("""
    <hr style="border-color:rgba(108,99,255,0.3); margin:1rem 0;">
    <div style="text-align:center; color:#4A5568; font-size:0.75rem; padding-bottom:1rem;">
        B.Tech IT — Final Year Project<br>
        <span style="color:#6C63FF;">AI-Based Insider Threat Detection</span>
    </div>
    """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
#  LOAD & PROCESS DATA (shared across pages)
# ═════════════════════════════════════════════════════════════════════════════

df_raw = load_data()
df, X_scaled, y, scaler, le_dept, le_priv, feature_cols = preprocess_data(df_raw)


# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: HOME
# ═════════════════════════════════════════════════════════════════════════════

if page == "🏠 Home":
    st.markdown("""
    <div class="hero-card">
        <div class="hero-title">🛡️ InsiderShield AI</div>
        <div style="font-family:'Outfit',sans-serif; font-size:1.4rem;
                    color:#E2E8F0; font-weight:500; margin-bottom:0.8rem;">
            AI-Based Employee Insider Threat Detection
        </div>
        <div class="hero-subtitle">
            Binary Classification · Machine Learning · Cybersecurity Intelligence
        </div>
        <div style="display:flex; justify-content:center; gap:1rem; flex-wrap:wrap;">
            <span class="badge badge-purple">🤖 8 ML Models</span>
            <span class="badge badge-green">📊 100 Records</span>
            <span class="badge badge-red">🔍 15 Features</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Quick Stats ──
    st.markdown('<div class="section-header">📌 Dataset Quick Stats</div>', unsafe_allow_html=True)
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Total Records", f"{len(df_raw)}")
    with col2:
        st.metric("Features", f"{len(df_raw.columns)-1}")
    with col3:
        st.metric("Normal Employees", f"{(df_raw['Threat_Status']==0).sum()}")
    with col4:
        st.metric("Insider Threats", f"{(df_raw['Threat_Status']==1).sum()}")
    with col5:
        st.metric("Departments", f"{df_raw['Department'].nunique()}")

    st.divider()

    # ── Feature Summary Cards ──
    st.markdown('<div class="section-header">🔬 What This System Does</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="feature-card">
            <div style="font-size:2rem;">🔍</div>
            <div style="color:#FFFFFF; font-weight:600; font-size:1rem; margin:0.5rem 0;">
                Behavioral Analysis
            </div>
            <div style="color:#A0AEC0; font-size:0.85rem;">
                Analyzes login patterns, file access, USB usage, and after-hours activity
                to identify suspicious behavioral anomalies.
            </div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="feature-card">
            <div style="font-size:2rem;">🤖</div>
            <div style="color:#FFFFFF; font-weight:600; font-size:1rem; margin:0.5rem 0;">
                ML Classification
            </div>
            <div style="color:#A0AEC0; font-size:0.85rem;">
                Trains 8 machine learning algorithms and selects the best performing
                model using F1 Score and ROC-AUC metrics.
            </div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="feature-card">
            <div style="font-size:2rem;">📊</div>
            <div style="color:#FFFFFF; font-weight:600; font-size:1rem; margin:0.5rem 0;">
                Real-Time Prediction
            </div>
            <div style="color:#A0AEC0; font-size:0.85rem;">
                Provides instant threat predictions with probability scores, confidence
                levels, dynamic risk meters, and security recommendations.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # ── ML Pipeline Diagram ──
    st.markdown('<div class="section-header">🔄 ML Pipeline Overview</div>', unsafe_allow_html=True)
    steps = [
        ("📥", "Data Loading"),
        ("🧹", "Data Cleaning"),
        ("📊", "EDA"),
        ("⚙️", "Feature Eng."),
        ("✂️", "Train/Test Split"),
        ("🔄", "SMOTE"),
        ("🤖", "Model Training"),
        ("📈", "Evaluation"),
        ("💾", "Deployment"),
    ]
    cols = st.columns(len(steps))
    for i, (icon, label) in enumerate(steps):
        with cols[i]:
            st.markdown(f"""
            <div style="text-align:center; background:rgba(108,99,255,0.1);
                        border:1px solid rgba(108,99,255,0.3); border-radius:10px;
                        padding:0.8rem 0.3rem;">
                <div style="font-size:1.4rem;">{icon}</div>
                <div style="color:#E2E8F0; font-size:0.72rem; margin-top:0.3rem;
                            font-weight:500;">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    st.divider()

    # ── Class Distribution Chart ──
    st.markdown('<div class="section-header">🎯 Target Distribution</div>', unsafe_allow_html=True)
    col1, col2 = st.columns([1, 1])
    with col1:
        vc = df_raw['Threat_Status'].value_counts()
        fig = go.Figure(data=[go.Pie(
            labels=['Normal Employee (0)', 'Insider Threat (1)'],
            values=vc.values,
            hole=0.55,
            marker=dict(colors=['#00C9A7', '#FF6B6B'],
                        line=dict(color='#0D0D1A', width=3)),
            textfont=dict(color='white', size=13),
        )])
        fig.update_layout(
            **plotly_layout("Class Distribution"),
            showlegend=True,
            height=340,
            annotations=[dict(text=f"<b>{len(df_raw)}</b><br>Records",
                              x=0.5, y=0.5, font_size=16,
                              font_color=TEXT_COLOR, showarrow=False)]
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        dept_counts = df_raw.groupby(['Department','Threat_Status']).size().reset_index(name='count')
        fig2 = px.bar(dept_counts, x='Department', y='count', color='Threat_Status',
                      barmode='group',
                      color_discrete_map={0: '#00C9A7', 1: '#FF6B6B'},
                      labels={'Threat_Status': 'Threat Status', 'count': 'Count'})
        fig2.update_layout(**plotly_layout("Threats by Department"), height=340)
        st.plotly_chart(fig2, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: DATASET OVERVIEW
# ═════════════════════════════════════════════════════════════════════════════

elif page == "📊 Dataset Overview":
    st.markdown('<div class="section-header">📊 Dataset Overview</div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["📋 Data Preview", "🔢 Statistics", "🔍 Data Quality", "📝 Feature Info"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**First 10 Rows**")
            st.dataframe(df_raw.head(10), use_container_width=True)
        with col2:
            st.markdown("**Last 10 Rows**")
            st.dataframe(df_raw.tail(10), use_container_width=True)

        st.markdown(f"""
        <div class="info-box">
            📐 <b>Dataset Shape:</b> {df_raw.shape[0]} rows × {df_raw.shape[1]} columns
        </div>
        """, unsafe_allow_html=True)

    with tab2:
        st.markdown("**Statistical Summary**")
        st.dataframe(df_raw.describe().round(3), use_container_width=True)

        st.markdown("**Data Types**")
        dtype_df = pd.DataFrame({'Column': df_raw.dtypes.index,
                                  'Data Type': df_raw.dtypes.values,
                                  'Non-Null Count': df_raw.notna().sum().values,
                                  'Null Count': df_raw.isna().sum().values})
        st.dataframe(dtype_df, use_container_width=True)

    with tab3:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Missing Values", df_raw.isna().sum().sum())
        with col2:
            st.metric("Duplicate Rows", df_raw.duplicated().sum())
        with col3:
            st.metric("Clean Rows (after processing)", len(df))

        st.markdown("**Missing Values Per Column**")
        mv = df_raw.isna().sum().reset_index()
        mv.columns = ['Column', 'Missing Count']
        mv['Missing %'] = (mv['Missing Count'] / len(df_raw) * 100).round(2)
        mv = mv[mv['Missing Count'] > 0]
        if len(mv) > 0:
            st.dataframe(mv, use_container_width=True)
            fig = px.bar(mv, x='Column', y='Missing Count',
                         color='Missing Count',
                         color_continuous_scale=['#6C63FF', '#FF6B6B'])
            fig.update_layout(**plotly_layout("Missing Values by Column"), height=300)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.success("✅ No missing values found!")

        st.markdown("**Outlier Detection (IQR Method)**")
        num_cols = ['Daily_Login_Count', 'Failed_Login_Attempts', 'USB_Device_Usage',
                    'Sensitive_File_Access', 'Confidential_File_Downloads',
                    'Email_Attachments_Sent', 'External_Website_Visits', 'Behavior_Risk_Score']
        Q1 = df_raw[num_cols].quantile(0.25)
        Q3 = df_raw[num_cols].quantile(0.75)
        IQR = Q3 - Q1
        outliers = ((df_raw[num_cols] < (Q1 - 1.5*IQR)) |
                    (df_raw[num_cols] > (Q3 + 1.5*IQR))).sum()
        out_df = pd.DataFrame({'Column': outliers.index,
                                'Outlier Count': outliers.values})
        st.dataframe(out_df, use_container_width=True)
        st.info(f"📌 Rows before cleaning: **{len(df_raw)}** → After: **{len(df)}**")

    with tab4:
        feature_info = {
            'Feature': ['Department', 'Years_of_Experience', 'Remote_Work',
                        'Daily_Login_Count', 'Failed_Login_Attempts', 'USB_Device_Usage',
                        'Sensitive_File_Access', 'Confidential_File_Downloads',
                        'After_Hours_Login', 'VPN_Usage', 'Email_Attachments_Sent',
                        'External_Website_Visits', 'Privilege_Level',
                        'Previous_Warnings', 'Behavior_Risk_Score'],
            'Type': ['Categorical', 'Numerical', 'Binary', 'Numerical', 'Numerical',
                     'Numerical', 'Numerical', 'Numerical', 'Binary', 'Binary',
                     'Numerical', 'Numerical', 'Categorical', 'Numerical', 'Numerical'],
            'Description': [
                'Employee department (IT/HR/Finance/Sales/Operations)',
                'Years of work experience',
                'Whether employee works remotely (Yes/No)',
                'Number of daily system logins',
                'Number of failed login attempts',
                'USB device usage count',
                'Number of sensitive files accessed',
                'Number of confidential file downloads',
                'Login activity outside working hours',
                'VPN usage status (Yes/No)',
                'Number of email attachments sent',
                'Count of external website visits',
                'System access privilege level (Low/Medium/High)',
                'Number of HR warnings received',
                'Composite behavioral risk score (0-100)',
            ],
            'Risk Indicator': ['Low', 'Low', 'Medium', 'Medium', 'High',
                               'High', 'High', 'High', 'High', 'Medium',
                               'Medium', 'Medium', 'High', 'High', 'High'],
        }
        fi_df = pd.DataFrame(feature_info)
        st.dataframe(fi_df, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: EDA
# ═════════════════════════════════════════════════════════════════════════════

elif page == "📈 Exploratory Data Analysis":
    st.markdown('<div class="section-header">📈 Exploratory Data Analysis</div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["🥧 Distributions", "📊 Feature Analysis",
                                       "🔥 Correlations", "📦 Boxplots"])

    with tab1:
        # Class distribution
        col1, col2 = st.columns(2)
        with col1:
            vc = df_raw['Threat_Status'].value_counts()
            fig = go.Figure(go.Pie(
                labels=['Normal (0)', 'Threat (1)'],
                values=vc.values, hole=0.5,
                marker=dict(colors=['#00C9A7','#FF6B6B'],
                            line=dict(color='#0D0D1A', width=3)),
            ))
            fig.update_layout(**plotly_layout("Class Distribution"), height=320)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            dept_vc = df_raw['Department'].value_counts()
            fig = go.Figure(go.Bar(
                x=dept_vc.index, y=dept_vc.values,
                marker_color=PALETTE[:len(dept_vc)],
                text=dept_vc.values, textposition='auto',
            ))
            fig.update_layout(**plotly_layout("Department Distribution",
                                              "Department", "Count"), height=320)
            st.plotly_chart(fig, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            rw = df_raw['Remote_Work'].value_counts()
            fig = go.Figure(go.Pie(
                labels=rw.index, values=rw.values, hole=0.45,
                marker=dict(colors=['#6C63FF','#FFD93D'],
                            line=dict(color='#0D0D1A', width=3)),
            ))
            fig.update_layout(**plotly_layout("Remote Work Distribution"), height=300)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            pl = df_raw['Privilege_Level'].value_counts()
            fig = go.Figure(go.Bar(
                x=pl.index, y=pl.values,
                marker_color=['#A855F7','#3B82F6','#00C9A7'],
                text=pl.values, textposition='auto',
            ))
            fig.update_layout(**plotly_layout("Privilege Level Distribution",
                                              "Privilege Level", "Count"), height=300)
            st.plotly_chart(fig, use_container_width=True)

        # Behavior Risk Score histogram
        fig = px.histogram(df_raw, x='Behavior_Risk_Score', color='Threat_Status',
                           nbins=20, barmode='overlay',
                           color_discrete_map={0:'#00C9A7', 1:'#FF6B6B'},
                           opacity=0.75,
                           labels={'Threat_Status':'Threat Status'})
        fig.update_layout(**plotly_layout("Behavior Risk Score Distribution",
                                          "Score", "Count"), height=320)
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            # Threat by Department
            dept_t = df_raw.groupby(['Department','Threat_Status']).size().reset_index(name='count')
            fig = px.bar(dept_t, x='Department', y='count', color='Threat_Status',
                         barmode='stack',
                         color_discrete_map={0:'#00C9A7',1:'#FF6B6B'})
            fig.update_layout(**plotly_layout("Threat Status by Department"), height=320)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            # Threat by Privilege Level
            priv_t = df_raw.groupby(['Privilege_Level','Threat_Status']).size().reset_index(name='count')
            fig = px.bar(priv_t, x='Privilege_Level', y='count', color='Threat_Status',
                         barmode='group',
                         color_discrete_map={0:'#00C9A7',1:'#FF6B6B'})
            fig.update_layout(**plotly_layout("Threat Status by Privilege Level"), height=320)
            st.plotly_chart(fig, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            # Threat by Remote Work
            rw_t = df_raw.groupby(['Remote_Work','Threat_Status']).size().reset_index(name='count')
            fig = px.bar(rw_t, x='Remote_Work', y='count', color='Threat_Status',
                         barmode='group',
                         color_discrete_map={0:'#00C9A7',1:'#FF6B6B'})
            fig.update_layout(**plotly_layout("Threat Status by Remote Work"), height=300)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            # Failed Login Distribution
            fig = px.histogram(df_raw, x='Failed_Login_Attempts', color='Threat_Status',
                               nbins=15, barmode='overlay', opacity=0.75,
                               color_discrete_map={0:'#6C63FF',1:'#FF6B6B'})
            fig.update_layout(**plotly_layout("Failed Login Attempts Distribution"), height=300)
            st.plotly_chart(fig, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            fig = px.histogram(df_raw, x='Sensitive_File_Access', color='Threat_Status',
                               nbins=15, barmode='overlay', opacity=0.75,
                               color_discrete_map={0:'#6C63FF',1:'#FF6B6B'})
            fig.update_layout(**plotly_layout("Sensitive File Access Distribution"), height=300)
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.histogram(df_raw, x='Confidential_File_Downloads', color='Threat_Status',
                               nbins=15, barmode='overlay', opacity=0.75,
                               color_discrete_map={0:'#6C63FF',1:'#FF6B6B'})
            fig.update_layout(**plotly_layout("Confidential File Downloads Distribution"), height=300)
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        # Correlation heatmap
        num_df = df_raw.select_dtypes(include=np.number).dropna()
        corr = num_df.corr()

        fig = go.Figure(go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.index.tolist(),
            colorscale='RdBu',
            zmid=0,
            text=corr.round(2).values,
            texttemplate="%{text}",
            showscale=True,
        ))
        fig.update_layout(**plotly_layout("Correlation Heatmap"), height=550,
                          margin=dict(l=80, r=20, t=60, b=100))
        fig.update_xaxes(tickangle=45)
        st.plotly_chart(fig, use_container_width=True)

        # Top correlations with target
        st.markdown("**Top Correlations with Threat_Status**")
        target_corr = num_df.corr()['Threat_Status'].drop('Threat_Status').sort_values()
        fig = go.Figure(go.Bar(
            x=target_corr.values,
            y=target_corr.index,
            orientation='h',
            marker=dict(
                color=target_corr.values,
                colorscale='RdBu',
                cmid=0,
            )
        ))
        fig.update_layout(**plotly_layout("Feature Correlation with Target",
                                          "Correlation", "Feature"), height=420)
        st.plotly_chart(fig, use_container_width=True)

    with tab4:
        num_features = ['Daily_Login_Count', 'Failed_Login_Attempts', 'USB_Device_Usage',
                        'Sensitive_File_Access', 'Confidential_File_Downloads',
                        'Email_Attachments_Sent', 'Behavior_Risk_Score', 'Previous_Warnings']
        for i in range(0, len(num_features), 2):
            col1, col2 = st.columns(2)
            for j, col in enumerate([col1, col2]):
                idx = i + j
                if idx < len(num_features):
                    feat = num_features[idx]
                    with col:
                        fig = go.Figure()
                        for status, color in [(0,'#00C9A7'),(1,'#FF6B6B')]:
                            vals = df_raw[df_raw['Threat_Status']==status][feat].dropna()
                            fig.add_trace(go.Box(
                                y=vals, name=f"{'Normal' if status==0 else 'Threat'}",
                                marker_color=color,
                                boxmean=True,
                            ))
                        fig.update_layout(**plotly_layout(f"{feat}", "", feat), height=300)
                        st.plotly_chart(fig, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: MODEL PERFORMANCE
# ═════════════════════════════════════════════════════════════════════════════

elif page == "🏆 Model Performance":
    st.markdown('<div class="section-header">🏆 Model Performance & Comparison</div>',
                unsafe_allow_html=True)

    with st.spinner("🤖 Training all models... Please wait (this may take ~30 seconds)"):
        results, trained_models, best_model_name, X_test, y_test = train_models(X_scaled, y)
        model_path = save_best_model(trained_models, best_model_name,
                                      scaler, le_dept, le_priv, feature_cols)

    st.success(f"✅ All models trained! Best Model: **{best_model_name}** — saved to `models/best_model.pkl`")

    # ── Comparison Table ──
    st.markdown("### 📊 Model Comparison Table")
    table_data = {
        'Algorithm': [],
        'Accuracy': [], 'Precision': [], 'Recall': [],
        'F1 Score': [], 'ROC-AUC': [], 'CV Score': [],
        'Train Time (s)': [], 'Predict Time (s)': [],
    }
    for name, r in results.items():
        table_data['Algorithm'].append(name)
        table_data['Accuracy'].append(r['Accuracy'])
        table_data['Precision'].append(r['Precision'])
        table_data['Recall'].append(r['Recall'])
        table_data['F1 Score'].append(r['F1 Score'])
        table_data['ROC-AUC'].append(r['ROC-AUC'])
        table_data['CV Score'].append(f"{r['CV Mean']:.4f} ± {r['CV Std']:.4f}")
        table_data['Train Time (s)'].append(r['Train Time'])
        table_data['Predict Time (s)'].append(r['Predict Time'])

    comp_df = pd.DataFrame(table_data)

    def highlight_best(s):
        is_best = comp_df['Algorithm'] == best_model_name
        return ['background-color: rgba(108,99,255,0.25); color: #E2E8F0; font-weight: bold'
                if v else '' for v in is_best]

    styled_df = comp_df.style.apply(highlight_best, axis=1)
    st.dataframe(styled_df, use_container_width=True)
    st.caption(f"🏆 Highlighted row = Best Model: **{best_model_name}**")

    st.divider()

    # ── Metric Bar Charts ──
    st.markdown("### 📈 Model Metrics Comparison")
    col1, col2 = st.columns(2)
    with col1:
        metrics = ['Accuracy','Precision','Recall','F1 Score']
        fig = go.Figure()
        for i, metric in enumerate(metrics):
            vals = [results[n][metric] for n in results]
            fig.add_trace(go.Bar(
                name=metric, x=list(results.keys()), y=vals,
                marker_color=PALETTE[i],
            ))
        fig.update_layout(**plotly_layout("Classification Metrics by Model"), barmode='group',
                          height=380, xaxis_tickangle=30)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        auc_vals = [results[n]['ROC-AUC'] for n in results]
        cv_vals  = [results[n]['CV Mean'] for n in results]
        fig = go.Figure()
        fig.add_trace(go.Bar(name='ROC-AUC', x=list(results.keys()), y=auc_vals,
                             marker_color='#6C63FF'))
        fig.add_trace(go.Bar(name='CV Score', x=list(results.keys()), y=cv_vals,
                             marker_color='#00C9A7'))
        fig.update_layout(**plotly_layout("ROC-AUC vs Cross-Validation Score"),
                          barmode='group', height=380, xaxis_tickangle=30)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ── Select Model for Detailed View ──
    st.markdown("### 🔍 Detailed Model Analysis")
    selected_model = st.selectbox("Select a model to inspect:", list(results.keys()),
                                   index=list(results.keys()).index(best_model_name))
    r = results[selected_model]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy",  f"{r['Accuracy']:.2%}")
    c2.metric("Precision", f"{r['Precision']:.2%}")
    c3.metric("Recall",    f"{r['Recall']:.2%}")
    c4.metric("F1 Score",  f"{r['F1 Score']:.2%}")
    c5.metric("ROC-AUC",   f"{r['ROC-AUC']:.2%}")

    col1, col2, col3 = st.columns(3)
    with col1:
        # Confusion Matrix
        cm = r['Confusion Matrix']
        fig = go.Figure(go.Heatmap(
            z=cm, x=['Pred Normal','Pred Threat'],
            y=['Actual Normal','Actual Threat'],
            colorscale=[[0,'#1A1A2E'],[1,'#6C63FF']],
            text=cm, texttemplate="%{text}",
            showscale=False,
        ))
        fig.update_layout(**plotly_layout(f"Confusion Matrix — {selected_model}"), height=300)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # ROC Curve
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=r['FPR'], y=r['TPR'], mode='lines',
                                  name=f"AUC={r['ROC-AUC']:.3f}",
                                  line=dict(color='#6C63FF', width=2.5)))
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines',
                                  line=dict(dash='dash', color='#FF6584'), name='Random'))
        fig.update_layout(**plotly_layout("ROC Curve", "FPR", "TPR"), height=300)
        st.plotly_chart(fig, use_container_width=True)

    with col3:
        # PR Curve
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=r['Recall Curve'], y=r['Precision Curve'],
                                  mode='lines', name='PR Curve',
                                  line=dict(color='#00C9A7', width=2.5)))
        fig.update_layout(**plotly_layout("Precision-Recall Curve", "Recall", "Precision"),
                          height=300)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ── Feature Importance ──
    st.markdown("### 🌟 Top 10 Feature Importances (Random Forest)")
    fi = get_feature_importance(trained_models, feature_cols)
    if fi is not None:
        top10 = fi.head(10)
        fig = go.Figure(go.Bar(
            x=top10.values, y=top10.index,
            orientation='h',
            marker=dict(
                color=top10.values,
                colorscale=[[0,'#6C63FF'],[1,'#FF6584']],
            ),
            text=[f"{v:.4f}" for v in top10.values],
            textposition='outside',
            textfont=dict(color=TEXT_COLOR),
        ))
        fig.update_layout(**plotly_layout("Feature Importance — Top 10 Features",
                                          "Importance Score", "Feature"), height=400)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
        <div class="info-box">
        <b>Why These Features Matter:</b><br>
        • <b>Behavior_Risk_Score</b> — Composite score; highest direct threat indicator<br>
        • <b>Security_Risk_Index</b> — Combines risk, failed logins, and warnings<br>
        • <b>Sensitive_File_Access</b> — Unauthorized data browsing is a top threat signal<br>
        • <b>Confidential_File_Downloads</b> — Direct data exfiltration indicator<br>
        • <b>Failed_Login_Attempts</b> — Brute-force or unauthorized access signals<br>
        • <b>Activity_Score</b> — Aggregate activity unusually high = red flag<br>
        • <b>Email_Attachments_Sent</b> — Exfiltration via email channel<br>
        • <b>Previous_Warnings</b> — Historical behavior pattern indicator
        </div>
        """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: PREDICTION
# ═════════════════════════════════════════════════════════════════════════════

elif page == "🔮 Prediction":
    st.markdown('<div class="section-header">🔮 Real-Time Threat Prediction</div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
        🎯 Fill in the employee's behavioral and system activity data below.
        The AI model will instantly predict whether this employee poses an insider threat risk.
    </div>
    """, unsafe_allow_html=True)

    # ── Input Form ──
    with st.form("prediction_form", clear_on_submit=False):
        st.markdown("### 👤 Employee Profile")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**🏢 Basic Information**")
            department = st.selectbox("Department",
                                       ["IT", "HR", "Finance", "Sales", "Operations"],
                                       key="dept")
            years_exp  = st.slider("Years of Experience", 0, 30, 5, key="yoe")
            remote_work = st.selectbox("Remote Work", ["No", "Yes"], key="rw")
            privilege_level = st.selectbox("Privilege Level",
                                            ["Low", "Medium", "High"], key="pl")

        with col2:
            st.markdown("**🔐 Login & Access Activity**")
            daily_login      = st.slider("Daily Login Count", 0, 30, 5, key="dlc")
            failed_login     = st.slider("Failed Login Attempts", 0, 15, 1, key="fla")
            after_hours      = st.selectbox("After Hours Login", ["No", "Yes"], key="ahl")
            vpn_usage        = st.selectbox("VPN Usage", ["Yes", "No"], key="vpn")

        with col3:
            st.markdown("**📁 File & Device Activity**")
            usb_usage        = st.slider("USB Device Usage", 0, 10, 1, key="usb")
            sensitive_access = st.slider("Sensitive File Access", 0, 120, 10, key="sfa")
            conf_downloads   = st.slider("Confidential Downloads", 0, 20, 2, key="cfd")
            prev_warnings    = st.slider("Previous Warnings", 0, 10, 0, key="pw")

        st.markdown("### 📡 Network & Communication Activity")
        col4, col5, col6 = st.columns(3)
        with col4:
            email_attachments = st.slider("Email Attachments Sent", 0, 70, 10, key="eas")
        with col5:
            ext_visits = st.slider("External Website Visits", 0, 100, 20, key="evv")
        with col6:
            behavior_risk = st.slider("Behavior Risk Score", 0, 100, 30, key="brs")

        submitted = st.form_submit_button("🔮 Predict Threat Status", use_container_width=True)

    if submitted:
        # ── Encode inputs ──
        dept_map  = {"IT": 1, "HR": 0, "Finance": 2, "Sales": 3, "Operations": 4}
        priv_map  = {"Low": 1, "Medium": 2, "High": 0}
        dept_enc  = dept_map.get(department, 0)
        priv_enc  = priv_map.get(privilege_level, 0)
        rw_enc    = 1 if remote_work == "Yes" else 0
        ahl_enc   = 1 if after_hours == "Yes" else 0
        vpn_enc   = 1 if vpn_usage == "Yes" else 0

        activity_score     = daily_login + usb_usage + sensitive_access
        security_risk_idx  = behavior_risk + failed_login + prev_warnings

        input_data = pd.DataFrame([[
            dept_enc, years_exp, rw_enc, daily_login, failed_login, usb_usage,
            sensitive_access, conf_downloads, ahl_enc, vpn_enc,
            email_attachments, ext_visits, priv_enc, prev_warnings,
            behavior_risk, activity_score, security_risk_idx
        ]], columns=feature_cols)

        # Scale
        input_scaled = pd.DataFrame(scaler.transform(input_data), columns=feature_cols)

        # Load or use best model
        bundle = load_best_model()
        if bundle:
            model = bundle['model']
            model_name = bundle['model_name']
        else:
            # Fallback: train inline
            with st.spinner("Training model..."):
                _, trained_models, best_model_name, _, _ = train_models(X_scaled, y)
            model = trained_models[best_model_name]
            model_name = best_model_name

        prediction = model.predict(input_scaled)[0]
        prob       = model.predict_proba(input_scaled)[0]
        threat_prob    = prob[1]
        normal_prob    = prob[0]
        confidence = max(prob)

        st.divider()
        st.markdown("## 📊 Prediction Results")

        # ── Status Cards ──
        col1, col2, col3 = st.columns(3)
        with col1:
            if prediction == 0:
                st.markdown(f"""
                <div class="status-normal">
                    <div style="font-size:3rem;">✅</div>
                    <div style="color:#00C9A7; font-size:1.4rem; font-weight:700; margin:0.5rem 0;">
                        NORMAL EMPLOYEE
                    </div>
                    <div style="color:#E2E8F0;">No Insider Threat Detected</div>
                </div>
                """, unsafe_allow_html=True)
            elif threat_prob < 0.65:
                st.markdown(f"""
                <div class="status-warning">
                    <div style="font-size:3rem;">⚠️</div>
                    <div style="color:#FFD93D; font-size:1.4rem; font-weight:700; margin:0.5rem 0;">
                        MODERATE RISK
                    </div>
                    <div style="color:#E2E8F0;">Monitor this Employee</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="status-threat">
                    <div style="font-size:3rem;">🚨</div>
                    <div style="color:#FF6B6B; font-size:1.4rem; font-weight:700; margin:0.5rem 0;">
                        INSIDER THREAT
                    </div>
                    <div style="color:#E2E8F0;">Immediate Action Required</div>
                </div>
                """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
            <div style="background:rgba(255,255,255,0.04); border:1px solid rgba(108,99,255,0.3);
                        border-radius:16px; padding:1.5rem; text-align:center;">
                <div style="color:#A0AEC0; font-size:0.9rem; margin-bottom:0.5rem;">
                    Threat Probability
                </div>
                <div style="font-size:2.8rem; font-weight:700;
                            color:{'#FF6B6B' if threat_prob>0.5 else '#00C9A7'};">
                    {threat_prob:.1%}
                </div>
                <div style="color:#A0AEC0; font-size:0.85rem; margin-top:0.5rem;">
                    Normal: {normal_prob:.1%}
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            st.markdown(f"""
            <div style="background:rgba(255,255,255,0.04); border:1px solid rgba(108,99,255,0.3);
                        border-radius:16px; padding:1.5rem; text-align:center;">
                <div style="color:#A0AEC0; font-size:0.9rem; margin-bottom:0.5rem;">
                    Model Confidence
                </div>
                <div style="font-size:2.8rem; font-weight:700; color:#6C63FF;">
                    {confidence:.1%}
                </div>
                <div style="color:#A0AEC0; font-size:0.85rem; margin-top:0.5rem;">
                    Using: {model_name}
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.divider()

        # ── Risk Meter ──
        st.markdown("### 🎯 Risk Meter")
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=round(threat_prob * 100, 1),
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Threat Risk Level (%)",
                   'font': {'size': 18, 'color': TEXT_COLOR, 'family': 'Outfit'}},
            number={'font': {'size': 40, 'color': TEXT_COLOR},
                    'suffix': '%'},
            delta={'reference': 50, 'increasing': {'color': '#FF6B6B'},
                   'decreasing': {'color': '#00C9A7'}},
            gauge={
                'axis': {'range': [0, 100],
                         'tickcolor': TEXT_COLOR,
                         'tickfont': {'color': TEXT_COLOR}},
                'bar': {'color': '#FF6B6B' if threat_prob > 0.5 else '#00C9A7',
                        'thickness': 0.3},
                'bgcolor': CARD_BG,
                'borderwidth': 2,
                'bordercolor': GRID_COLOR,
                'steps': [
                    {'range': [0, 30],   'color': 'rgba(0,201,167,0.15)'},
                    {'range': [30, 60],  'color': 'rgba(255,217,61,0.15)'},
                    {'range': [60, 100], 'color': 'rgba(255,107,107,0.15)'},
                ],
                'threshold': {
                    'line': {'color': '#6C63FF', 'width': 4},
                    'thickness': 0.75,
                    'value': threat_prob * 100,
                }
            }
        ))
        fig.update_layout(
            paper_bgcolor=CARD_BG,
            font=dict(color=TEXT_COLOR, family='Inter'),
            height=320,
            margin=dict(l=30, r=30, t=50, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

        # ── Probability Bar ──
        fig2 = go.Figure(go.Bar(
            x=['Normal Employee', 'Insider Threat'],
            y=[normal_prob, threat_prob],
            marker_color=['#00C9A7', '#FF6B6B'],
            text=[f"{normal_prob:.1%}", f"{threat_prob:.1%}"],
            textposition='outside',
            textfont=dict(color=TEXT_COLOR, size=14),
        ))
        fig2.update_layout(**plotly_layout("Class Probability Distribution",
                                            "Class", "Probability"),
                           height=280, yaxis_range=[0, 1.1])
        st.plotly_chart(fig2, use_container_width=True)

        st.divider()

        # ── Recommendations ──
        st.markdown("### 💡 Security Recommendations")
        if prediction == 0 and threat_prob < 0.3:
            color_box = "status-normal"
            recs = [
                "✅ Employee activity appears normal — no immediate action required.",
                "📋 Continue routine quarterly behavioral monitoring.",
                "🔒 Ensure standard security policies are being followed.",
                "📊 Schedule regular security awareness training.",
            ]
        elif threat_prob < 0.65:
            color_box = "status-warning"
            recs = [
                "⚠️ Moderate risk detected — initiate enhanced monitoring.",
                "🔍 Review recent file access logs and download history.",
                "💬 Schedule a confidential HR meeting to assess concerns.",
                "📋 Temporarily restrict access to highly sensitive systems.",
                "🛡️ Enable enhanced logging for this user account.",
            ]
        else:
            color_box = "status-threat"
            recs = [
                "🚨 HIGH RISK — Immediate escalation to Security Team required.",
                "🔐 Suspend access to sensitive systems and confidential files immediately.",
                "🕵️ Initiate a full digital forensics investigation.",
                "📞 Notify the CISO, IT Security Manager, and HR department.",
                "📁 Preserve all activity logs, emails, and download records as evidence.",
                "🚫 Revoke VPN access, USB permissions, and elevated privileges.",
            ]

        for rec in recs:
            st.markdown(f"""
            <div class="feature-card">
                <span style="color:#E2E8F0;">{rec}</span>
            </div>
            """, unsafe_allow_html=True)

        # ── Computed Feature Summary ──
        st.divider()
        st.markdown("### 📐 Computed Feature Values")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Activity Score",
                      f"{activity_score}",
                      help="Daily_Login_Count + USB_Device_Usage + Sensitive_File_Access")
        with col2:
            st.metric("Security Risk Index",
                      f"{security_risk_idx}",
                      help="Behavior_Risk_Score + Failed_Login_Attempts + Previous_Warnings")
        with col3:
            st.metric("Risk Category",
                      "🔴 High" if threat_prob > 0.65 else ("🟡 Medium" if threat_prob > 0.3 else "🟢 Low"))


# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: ABOUT
# ═════════════════════════════════════════════════════════════════════════════

elif page == "ℹ️ About":
    st.markdown('<div class="section-header">ℹ️ About This Project</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        <div class="feature-card">
            <div style="font-family:'Outfit',sans-serif; font-size:1.6rem; font-weight:700;
                        color:#FFFFFF; margin-bottom:1rem;">
                🛡️ AI-Based Employee Insider Threat Detection
            </div>
            <p>This project implements a complete end-to-end Machine Learning system to detect
            potential insider threats within an organization. It leverages behavioral analytics
            and system activity monitoring data to build predictive models that identify
            employees who may pose a security risk.</p>
            <p>Built as a final-year B.Tech Information Technology project, this system
            demonstrates the practical application of machine learning in the cybersecurity domain.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 🔬 Technical Stack")
        tech = {
            "Python": "Core programming language",
            "Scikit-learn": "ML algorithms, preprocessing, evaluation",
            "Pandas & NumPy": "Data manipulation and analysis",
            "Matplotlib & Seaborn": "Statistical visualizations",
            "Plotly": "Interactive charts and graphs",
            "Streamlit": "Web application framework",
            "Imbalanced-learn": "SMOTE for class balancing",
            "Joblib": "Model serialization and persistence",
        }
        for tech_name, desc in tech.items():
            st.markdown(f"""
            <div class="feature-card">
                <b style="color:#6C63FF;">{tech_name}</b>
                <span style="color:#A0AEC0;"> — {desc}</span>
            </div>
            """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="background:rgba(108,99,255,0.1); border:1px solid rgba(108,99,255,0.3);
                    border-radius:16px; padding:1.5rem; text-align:center;">
            <div style="font-size:4rem; margin-bottom:1rem;">🎓</div>
            <div style="color:#FFFFFF; font-weight:700; font-size:1.1rem; margin-bottom:0.5rem;">
                Final Year Project
            </div>
            <div style="color:#A0AEC0; font-size:0.9rem; margin-bottom:1.5rem;">
                B.Tech — Information Technology
            </div>
            <hr style="border-color:rgba(108,99,255,0.3); margin:1rem 0;">
            <div style="color:#A0AEC0; font-size:0.85rem; text-align:left;">
                <b style="color:#6C63FF;">Domain:</b> Cybersecurity / ML<br><br>
                <b style="color:#6C63FF;">Type:</b> Binary Classification<br><br>
                <b style="color:#6C63FF;">Dataset:</b> 100 Employee Records<br><br>
                <b style="color:#6C63FF;">Models:</b> 8 ML Algorithms<br><br>
                <b style="color:#6C63FF;">Features:</b> 15 + 2 Engineered<br><br>
                <b style="color:#6C63FF;">Imbalance:</b> SMOTE Applied
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()
    st.markdown("### 🚀 Future Enhancements")
    futures = [
        ("🔄", "Real-Time SIEM Integration", "Connect to security information systems for live monitoring"),
        ("🧠", "Deep Learning Models", "Implement LSTM for time-series behavioral analysis"),
        ("🔍", "Anomaly Detection", "Unsupervised learning for zero-day threat detection"),
        ("📧", "Alert System", "Email/SMS notifications when a threat is flagged"),
        ("📊", "Analytics Dashboard", "Organization-wide threat analytics and trends"),
        ("🔌", "REST API", "API for enterprise integration with existing security tools"),
        ("🧩", "Explainable AI", "SHAP/LIME integration for model interpretability"),
        ("🌐", "Multi-tenant", "Support multiple organizations from a single deployment"),
    ]
    cols = st.columns(4)
    for i, (icon, title, desc) in enumerate(futures):
        with cols[i % 4]:
            st.markdown(f"""
            <div class="feature-card" style="text-align:center; min-height:140px;">
                <div style="font-size:2rem;">{icon}</div>
                <div style="color:#FFFFFF; font-weight:600; font-size:0.9rem; margin:0.5rem 0;">
                    {title}
                </div>
                <div style="color:#718096; font-size:0.78rem;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    st.divider()
    st.markdown("""
    <div style="text-align:center; padding:2rem 0; color:#4A5568;">
        <div style="font-size:2rem; margin-bottom:0.5rem;">🛡️</div>
        <div style="color:#6C63FF; font-weight:600; font-size:1.1rem;">InsiderShield AI</div>
        <div style="margin-top:0.3rem; font-size:0.85rem;">
            AI-Based Employee Insider Threat Detection System<br>
            B.Tech Information Technology — Final Year Project
        </div>
    </div>
    """, unsafe_allow_html=True)
