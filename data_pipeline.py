import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, f1_score, precision_score, recall_score
)
import xgboost as xgb # type: ignore
import warnings
warnings.filterwarnings('ignore')


# ─── CLEANING ────────────────────────────────────────────────────────────────

def clean_text_field(series, valid_map):
    """Normalize a messy categorical column using a mapping dict."""
    def normalize(val):
        if pd.isna(val):
            return np.nan
        val = str(val).strip()
        return valid_map.get(val.lower(), np.nan)
    return series.apply(normalize)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # ── Hours_Studied: remove '!!', 'unknown', 'N/A', then cast to float
    def parse_hours(v):
        if pd.isna(v):
            return np.nan
        v = str(v).strip()
        if v in ('!!', 'unknown', 'N/A', 'n/a', ''):
            return np.nan
        try:
            return float(v)
        except:
            return np.nan

    df['Hours_Studied'] = df['Hours_Studied'].apply(parse_hours)

    # ── Previous_Scores: same treatment
    def parse_score(v):
        if pd.isna(v):
            return np.nan
        v = str(v).strip()
        if v in ('N/A', 'n/a', 'unknown', '!!', ''):
            return np.nan
        try:
            f = float(v)
            return f if 0 <= f <= 100 else np.nan
        except:
            return np.nan

    df['Previous_Scores'] = df['Previous_Scores'].apply(parse_score)

    # ── Exam_Score: remove obvious outliers (keep 30–100)
    df['Exam_Score'] = pd.to_numeric(df['Exam_Score'], errors='coerce')
    df.loc[~df['Exam_Score'].between(30, 100), 'Exam_Score'] = np.nan

    # ── Categorical normalization maps
    yn_map = {
        'yes': 'Yes', 'no': 'No', 'y': 'Yes', 'n': 'No',
        'yess': 'Yes', 'YES': 'Yes', 'NO': 'No'
    }
    for col in ['Extracurricular_Activities', 'Internet_Access', 'Learning_Disabilities']:
        df[col] = df[col].apply(
            lambda v: yn_map.get(str(v).strip(), str(v).strip()) if pd.notna(v) else np.nan
        )

    gender_map = {
        'male': 'Male', 'female': 'Female',
        'm': 'Male', 'f': 'Female',
        'mal': 'Male', 'MALE': 'Male', 'FEMALE': 'Female'
    }
    df['Gender'] = df['Gender'].apply(
        lambda v: gender_map.get(str(v).strip(), gender_map.get(str(v).strip().lower(), str(v).strip())) if pd.notna(v) else np.nan
    )

    level_map = {
        'low': 'Low', 'medium': 'Medium', 'high': 'High',
        'hig': 'High', 'lw': 'Low', 'med': 'Medium'
    }
    for col in ['Parental_Involvement', 'Motivation_Level', 'Family_Income',
                'Teacher_Quality', 'Access_to_Resources']:
        df[col] = df[col].apply(
            lambda v: level_map.get(str(v).strip().lower(), str(v).strip()) if pd.notna(v) else np.nan
        )

    school_map = {
        'public': 'Public', 'private': 'Private',
        'publik': 'Public', 'PRIVATE': 'Private', 'PUBLIC': 'Public'
    }
    df['School_Type'] = df['School_Type'].apply(
        lambda v: school_map.get(str(v).strip(), school_map.get(str(v).strip().lower(), str(v).strip())) if pd.notna(v) else np.nan
    )

    peer_map = {'positive': 'Positive', 'negative': 'Negative', 'neutral': 'Neutral'}
    df['Peer_Influence'] = df['Peer_Influence'].apply(
        lambda v: peer_map.get(str(v).strip().lower(), str(v).strip()) if pd.notna(v) else np.nan
    )

    # ── Numeric bounds
    df.loc[~df['Attendance'].between(0, 100), 'Attendance'] = np.nan
    df.loc[~df['Sleep_Hours'].between(2, 14), 'Sleep_Hours'] = np.nan
    df.loc[~df['Tutoring_Sessions'].between(0, 20), 'Tutoring_Sessions'] = np.nan
    df.loc[~df['Physical_Activity'].between(0, 20), 'Physical_Activity'] = np.nan
    df.loc[~df['Hours_Studied'].between(0, 24), 'Hours_Studied'] = np.nan

    # ── Drop rows where Exam_Score is still missing (target)
    df = df.dropna(subset=['Exam_Score'])

    # ── Impute numerics with median
    num_cols = ['Hours_Studied', 'Attendance', 'Sleep_Hours', 'Previous_Scores',
                'Tutoring_Sessions', 'Physical_Activity']
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())

    # ── Impute categoricals with mode
    cat_cols = ['Parental_Involvement', 'Family_Income', 'Teacher_Quality',
                'Parental_Education_Level', 'Distance_from_Home', 'Gender',
                'Internet_Access', 'Learning_Disabilities', 'Extracurricular_Activities',
                'School_Type', 'Peer_Influence', 'Motivation_Level', 'Access_to_Resources']
    for col in cat_cols:
        mode = df[col].mode()
        if len(mode) > 0:
            df[col] = df[col].fillna(mode[0])

    df = df.reset_index(drop=True)
    return df


# ─── FEATURE ENGINEERING ─────────────────────────────────────────────────────

def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Risk target: Exam_Score < 65 → at_risk=1
    df['at_risk'] = (df['Exam_Score'] < 65).astype(int)

    # Engagement score
    df['Engagement_Score'] = (
        df['Attendance'] / 100 * 40 +
        df['Hours_Studied'] / 24 * 30 +
        df['Tutoring_Sessions'] / 5 * 15 +
        df['Physical_Activity'] / 5 * 15
    )

    # Study efficiency
    df['Study_Efficiency'] = df['Previous_Scores'] / (df['Hours_Studied'] + 1)

    # Ordinal encoding
    level_ord = {'Low': 0, 'Medium': 1, 'High': 2}
    for col in ['Parental_Involvement', 'Motivation_Level', 'Family_Income',
                'Teacher_Quality', 'Access_to_Resources']:
        df[col + '_ord'] = df[col].map(level_ord)

    edu_ord = {'High School': 0, 'College': 1, 'Postgraduate': 2}
    df['Parental_Education_ord'] = df['Parental_Education_Level'].map(edu_ord)

    dist_ord = {'Near': 0, 'Moderate': 1, 'Far': 2}
    df['Distance_ord'] = df['Distance_from_Home'].map(dist_ord)

    peer_ord = {'Negative': -1, 'Neutral': 0, 'Positive': 1}
    df['Peer_ord'] = df['Peer_Influence'].map(peer_ord)

    # Binary
    df['Has_Internet'] = (df['Internet_Access'] == 'Yes').astype(int)
    df['Has_Disability'] = (df['Learning_Disabilities'] == 'Yes').astype(int)
    df['Extracurricular'] = (df['Extracurricular_Activities'] == 'Yes').astype(int)
    df['Is_Private'] = (df['School_Type'] == 'Private').astype(int)
    df['Is_Female'] = (df['Gender'] == 'Female').astype(int)

    # Composite risk
    df['Support_Index'] = (
        df['Parental_Involvement_ord'] +
        df['Teacher_Quality_ord'] +
        df['Has_Internet'] * 2 +
        df['Tutoring_Sessions']
    )

    return df


# ─── MODEL TRAINING ──────────────────────────────────────────────────────────

FEATURE_COLS = [
    'Hours_Studied', 'Attendance', 'Sleep_Hours', 'Previous_Scores',
    'Tutoring_Sessions', 'Physical_Activity',
    'Parental_Involvement_ord', 'Motivation_Level_ord', 'Family_Income_ord',
    'Teacher_Quality_ord', 'Access_to_Resources_ord',
    'Parental_Education_ord', 'Distance_ord', 'Peer_ord',
    'Has_Internet', 'Has_Disability', 'Extracurricular',
    'Is_Private', 'Is_Female',
    'Engagement_Score', 'Study_Efficiency', 'Support_Index'
]


def train_models(df: pd.DataFrame):
    df_fe = feature_engineering(df)

    X = df_fe[FEATURE_COLS].fillna(0)
    y = df_fe['at_risk']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=6, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1),
        'XGBoost': xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
                                      random_state=42, eval_metric='logloss', verbosity=0)
    }

    results = {}
    trained_models = {}

    for name, model in models.items():
        use_scaled = name == 'Logistic Regression'
        Xtr = X_train_sc if use_scaled else X_train.values
        Xte = X_test_sc if use_scaled else X_test.values

        model.fit(Xtr, y_train)
        y_pred = model.predict(Xte)
        y_prob = model.predict_proba(Xte)[:, 1]

        results[name] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_prob),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'y_test': y_test.values,
            'y_prob': y_prob,
        }
        trained_models[name] = model

    # Feature importances from RF
    rf = trained_models['Random Forest']
    fi = pd.Series(rf.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)

    return results, trained_models, scaler, df_fe, fi, X_test, y_test


def get_eda_stats(df_clean: pd.DataFrame) -> dict:
    df_fe = feature_engineering(df_clean)
    stats = {
        'total': len(df_fe),
        'at_risk': int(df_fe['at_risk'].sum()),
        'not_at_risk': int((df_fe['at_risk'] == 0).sum()),
        'risk_pct': round(df_fe['at_risk'].mean() * 100, 1),
        'avg_exam': round(df_fe['Exam_Score'].mean(), 1),
        'avg_attendance': round(df_fe['Attendance'].mean(), 1),
        'avg_hours': round(df_fe['Hours_Studied'].mean(), 1),
        'avg_prev': round(df_fe['Previous_Scores'].mean(), 1),
    }
    return stats, df_fe
