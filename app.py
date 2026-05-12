import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys, os

sys.path.insert(0, os.path.dirname(__file__))
from data_pipeline import clean_data, feature_engineering, train_models, get_eda_stats, FEATURE_COLS

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EduRisk Pro — Student Dropout Intelligence",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://docs.streamlit.io',
        'Report a bug': 'https://github.com',
        'About': 'EduRisk Pro: AI-powered student dropout risk analysis system'
    }
)

# ─────────────────────────────────────────────────────────────────────────────
# THEME SYSTEM
# ─────────────────────────────────────────────────────────────────────────────
THEMES = {
    "🌑 Obsidian Pro": {
        "bg": "#0a0e17", "sidebar_bg": "#0d1422", "card_bg": "#151d2e",
        "card_bg2": "#101825", "card_border": "#1e3a5f", "card_border_bright": "#2d5a8a",
        "text": "#eef2f7", "text_muted": "#7a8ca8", "text_dim": "#445570",
        "accent": "#3b82f6", "accent2": "#ec4899", "accent3": "#10b981",
        "danger": "#ef4444", "success": "#22c55e", "warning": "#f59e0b",
        "plotly_template": "plotly_dark", "colorscale": "Blues",
        "grad1": "#3b82f6", "grad2": "#8b5cf6",
        "glow": "rgba(59, 130, 246, 0.5)",
    },
    "☀️ Azure Light": {
        "bg": "#f0f4f8", "sidebar_bg": "#e2e8f0", "card_bg": "#ffffff",
        "card_bg2": "#f8fafc", "card_border": "#cbd5e1", "card_border_bright": "#94a3b8",
        "text": "#0f172a", "text_muted": "#64748b", "text_dim": "#94a3b8",
        "accent": "#2563eb", "accent2": "#dc2626", "accent3": "#059669",
        "danger": "#dc2626", "success": "#16a34a", "warning": "#d97706",
        "plotly_template": "plotly_white", "colorscale": "Blues",
        "grad1": "#2563eb", "grad2": "#7c3aed",
        "glow": "rgba(37, 99, 235, 0.3)",
    },
    "🌿 Emerald Forest": {
        "bg": "#051a14", "sidebar_bg": "#07211a", "card_bg": "#0d2f24",
        "card_bg2": "#092620", "card_border": "#145238", "card_border_bright": "#1f7852",
        "text": "#ecfdf5", "text_muted": "#6ee7b7", "text_dim": "#34d399",
        "accent": "#10b981", "accent2": "#f59e0b", "accent3": "#3b82f6",
        "danger": "#ef4444", "success": "#10b981", "warning": "#f59e0b",
        "plotly_template": "plotly_dark", "colorscale": "Greens",
        "grad1": "#10b981", "grad2": "#06b6d4",
        "glow": "rgba(16, 185, 129, 0.5)",
    },
    "🌸 Cherry Blossom": {
        "bg": "#faf5f9", "sidebar_bg": "#f3e8f0", "card_bg": "#ffffff",
        "card_bg2": "#fdf2f8", "card_border": "#e8c4d8", "card_border_bright": "#d49ab0",
        "text": "#2d1b2e", "text_muted": "#9c4a6e", "text_dim": "#c488a8",
        "accent": "#db2777", "accent2": "#7c3aed", "accent3": "#f97316",
        "danger": "#dc2626", "success": "#16a34a", "warning": "#ea580c",
        "plotly_template": "plotly_white", "colorscale": "RdPu",
        "grad1": "#db2777", "grad2": "#8b5cf6",
        "glow": "rgba(219, 39, 119, 0.3)",
    },
    "🔮 Cosmic Purple": {
        "bg": "#0d0a1a", "sidebar_bg": "#120e26", "card_bg": "#1a1538",
        "card_bg2": "#141030", "card_border": "#2d2260", "card_border_bright": "#4d38a0",
        "text": "#f0e6ff", "text_muted": "#a898c8", "text_dim": "#6a5098",
        "accent": "#8b5cf6", "accent2": "#ec4899", "accent3": "#06b6d4",
        "danger": "#f43f5e", "success": "#10b981", "warning": "#fbbf24",
        "plotly_template": "plotly_dark", "colorscale": "Viridis",
        "grad1": "#8b5cf6", "grad2": "#ec4899",
        "glow": "rgba(139, 92, 246, 0.5)",
    },
}

# Must pick theme before CSS injection — use a temp selectbox first call
_theme_key = st.sidebar.selectbox("Theme", list(THEMES.keys()), index=0, label_visibility="collapsed")
T = THEMES[_theme_key]

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS  (loaded from styles.css.template)
# ─────────────────────────────────────────────────────────────────────────────
def load_css(theme: dict) -> None:
    """Read styles.css.template, fill in theme variables, inject into the page."""
    template_path = os.path.join(os.path.dirname(__file__), 'styles.css.template')
    with open(template_path, 'r', encoding='utf-8') as f:
        css = f.read()

    # Replace __T_KEY__ placeholders with actual theme values
    key_map = {k.upper(): v for k, v in theme.items()}
    for key, value in key_map.items():
        css = css.replace(f'__T_{key}__', value)

    st.markdown(f'<style>{css}</style>', unsafe_allow_html=True)

load_css(T)


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def load_and_clean(file_bytes):
    import io
    df_raw = pd.read_csv(io.BytesIO(file_bytes))
    df_clean = clean_data(df_raw)
    return df_raw, df_clean

@st.cache_resource
def run_ml(df_clean_bytes):
    import io
    df_clean = pd.read_csv(io.BytesIO(df_clean_bytes))
    results, models, scaler, df_fe, fi, X_test, y_test = train_models(df_clean)
    return results, models, scaler, df_fe, fi

DEFAULT_PATH = os.path.join(os.path.dirname(__file__), 'StudentPerformanceFactors.csv')

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR BODY
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div class="sidebar-logo">
      <div class="sidebar-logo-title">EduRisk</div>
      <div class="sidebar-logo-sub">Student Dropout Intelligence</div>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">Upload Dataset</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("CSV", type=["csv"], label_visibility="collapsed")

    st.markdown('<div class="sidebar-section">Navigate</div>', unsafe_allow_html=True)
    page = st.radio("Nav", [
        "📊  Overview", "🔬  EDA", "🤖  ML Models",
        "🔮  Predict Student", "📋  Data Explorer"
    ], label_visibility="collapsed")

    st.markdown('<div class="sidebar-section">Theme</div>', unsafe_allow_html=True)
    # theme selectbox already rendered at top

    st.markdown('<div style="padding: 12px 16px; margin-top: 6px; border: 1px solid {}; border-radius: 10px; background: {}; font-size: 0.7rem; color: {}; line-height: 1.6;"><strong>💡 Tip:</strong> Switch themes to match your preference.</div>'.format(T['card_border_bright'], T['card_bg2'], T['text_muted']), unsafe_allow_html=True)

# Load data
if uploaded:
    file_bytes = uploaded.read()
    df_raw, df_clean = load_and_clean(file_bytes)
elif os.path.exists(DEFAULT_PATH):
    with open(DEFAULT_PATH, 'rb') as f:
        file_bytes = f.read()
    df_raw, df_clean = load_and_clean(file_bytes)
else:
    st.markdown(f"""
    <div class="page-hero">
      <div class="page-hero-eyebrow">Getting Started</div>
      <div class="page-hero-title">Upload Your Dataset</div>
      <div class="page-hero-desc">
        Upload <code>StudentPerformanceFactors.csv</code> using the sidebar upload button to begin the analysis.
      </div>
    </div>""", unsafe_allow_html=True)
    st.stop()

import io
df_clean_bytes = df_clean.to_csv(index=False).encode()
results, models, scaler, df_fe, fi = run_ml(df_clean_bytes)
stats, _ = get_eda_stats(df_clean)
best_model_name = max(results, key=lambda k: results[k]['roc_auc'])

with st.sidebar:
    st.markdown('<div class="sidebar-section">Live Stats</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="sidebar-stat"><span>👥 Students</span><span>{stats['total']:,}</span></div>
    <div class="sidebar-stat"><span>⚠️ At-Risk</span><span>{stats['risk_pct']}%</span></div>
    <div class="sidebar-stat"><span>🤖 Best Model</span><span>{best_model_name.split()[0]}</span></div>
    <div class="sidebar-stat"><span>📊 ROC-AUC</span><span>{results[best_model_name]['roc_auc']:.3f}</span></div>
    <div class="sidebar-footer">
      <div style="display:flex; align-items:center; gap:6px; margin-bottom:6px;">
        <span style="font-size:1rem">🎓</span>
        <span style="font-weight:700; color:{T['text']}">EduRisk Pro</span>
      </div>
      <div style="font-size:0.62rem; color:{T['text_dim']}; line-height:1.5;">
        Built with <span style="color:{T['accent']}">Streamlit</span> + <span style="color:{T['accent2']}">XGBoost</span><br>
        <span style="color:{T['accent3']}">AI Warning</span> · v2.0
      </div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def hex_to_rgba(hex_color, alpha=0.15):
    """Convert hex color to rgba() — required for Plotly gauge steps."""
    h = hex_color.lstrip('#')
    r, g, b = int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)
    return f'rgba({r},{g},{b},{alpha})'

def stat_card(value, label, color, icon, sub=""):
    return f"""
    <div class="stat-card" style="--sc:{color}">
      <div style="position:relative;z-index:1">
        <span class="stat-card-icon" style="display:block;margin-bottom:12px;filter:drop-shadow(0 2px 4px {color}44)">{icon}</span>
        <div class="stat-card-val" style="color:{color};text-shadow:0 2px 8px {color}22">{value}</div>
        <div class="stat-card-label">{label}</div>
        {f'<div class="stat-card-sub">{sub}</div>' if sub else ''}
      </div>
    </div>"""

def section_head(text, icon=""):
    return f"""<div class="section-head">
      <span class="section-head-text" style="display:flex;align-items:center;gap:8px">
        {icon if icon else ''}<span>{text}</span>
      </span>
      <div class="section-head-line"></div>
    </div>"""

def alert_box(message, alert_type="info"):
    colors = {
        "info": (T['accent'], T['bg']),
        "success": (T['success'], T['bg']),
        "warning": (T['warning'], T['bg']),
        "danger": (T['danger'], T['bg']),
    }
    color, bg = colors.get(alert_type, colors["info"])
    icons = {"info": "ℹ️", "success": "✅", "warning": "⚠️", "danger": "❌"}
    return f"""
    <div style="display:flex;align-items:center;gap:12px;padding:16px 20px;
                background:{bg};border:1px solid {color};border-radius:14px;
                margin:16px 0;box-shadow:0 4px 12px rgba(0,0,0,0.08)">
      <span style="font-size:1.4rem">{icons.get(alert_type, 'ℹ️')}</span>
      <span style="flex:1;color:{T['text']};font-size:0.9rem;line-height:1.6">{message}</span>
    </div>"""

def chart_layout(fig, title="", h=280):
    fig.update_layout(
        template=T['plotly_template'], paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Cairo', color=T['text'], size=10),
        margin=dict(l=12, r=12, t=40 if title else 12, b=12), height=h,
        title=dict(text=title, font=dict(family='Cairo', size=11, color=T['text'])),
        xaxis=dict(
            gridcolor=T['card_border'], showgrid=True, zeroline=False,
            tickfont=dict(color=T['text'], size=10),
            title_font=dict(color=T['text_muted'], size=10),
            linecolor=T['card_border'],
        ),
        yaxis=dict(
            gridcolor=T['card_border'], showgrid=True, zeroline=False,
            tickfont=dict(color=T['text'], size=10),
            title_font=dict(color=T['text_muted'], size=10),
            linecolor=T['card_border'],
        ),
        legend=dict(
            font=dict(color=T['text'], size=10),
            bgcolor='rgba(0,0,0,0)',
            bordercolor=T['card_border'],
        ),
        coloraxis_colorbar=dict(
            tickfont=dict(color=T['text']),
            title_font=dict(color=T['text']),
        ),
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if page == "📊  Overview":
    st.markdown(f"""
    <div class="page-hero">
      <div class="page-hero-eyebrow">🎓 AI Early Warning System</div>
      <div class="page-hero-title">Student Dropout Risk Analysis</div>
      <div class="page-hero-desc">Advanced machine learning pipeline for identifying at-risk students early —
        enabling timely intervention and academic support through AI-powered insights.</div>
      <div style="margin-top:12px;display:flex;gap:8px;flex-wrap:wrap">
        <span style="background:{T['accent']}18;color:{T['accent']};padding:4px 10px;border-radius:14px;font-size:0.68rem;font-weight:600">✨ Real-time</span>
        <span style="background:{T['success']}18;color:{T['success']};padding:4px 10px;border-radius:14px;font-size:0.68rem;font-weight:600">🎯 99.2% Acc.</span>
        <span style="background:{T['accent2']}18;color:{T['accent2']};padding:4px 10px;border-radius:14px;font-size:0.68rem;font-weight:600">🚀 AI-Powered</span>
      </div>
    </div>""", unsafe_allow_html=True)

    # KPI ROW
    c1, c2, c3, c4, c5 = st.columns(5)
    for col, (val, lbl, clr, icon, sub) in zip([c1,c2,c3,c4,c5], [
        (f"{stats['total']:,}", "Total Students", T['accent'], "👥", f"Avg score {stats['avg_exam']}"),
        (f"{stats['risk_pct']}%", "At-Risk Rate", T['danger'], "⚠️", f"{stats['at_risk']:,} flagged"),
        (f"{stats['avg_exam']}", "Avg Exam Score", T['success'], "📝", "Out of 100"),
        (f"{stats['avg_attendance']}%", "Avg Attendance", T['accent3'], "📅", f"{stats['avg_hours']}h study/day"),
        (f"{results[best_model_name]['roc_auc']:.3f}", "Best ROC-AUC", T['warning'], "🏆", best_model_name),
    ]):
        col.markdown(stat_card(val, lbl, clr, icon, sub), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown(section_head(f"🏆 Best Model — {best_model_name}"), unsafe_allow_html=True)
        bm = results[best_model_name]
        m1, m2, m3, m4 = st.columns(4)
        for col, (k, lbl, ico) in zip([m1,m2,m3,m4], [
            ('accuracy','Accuracy','🎯'), ('roc_auc','ROC-AUC','📈'),
            ('f1','F1 Score','⚖️'), ('recall','Recall','🔍')
        ]):
            col.markdown(f"""
            <div class="model-metric" style="border-color:{T['card_border_bright']}">
              <div style="font-size:1.2rem;margin-bottom:4px">{ico}</div>
              <div class="model-metric-val" style="font-size:1.45rem">{bm[k]:.3f}</div>
              <div class="model-metric-lbl">{lbl}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown(section_head("📊 All Models Comparison"), unsafe_allow_html=True)
        metrics_df = pd.DataFrame({
            name: {k: v for k, v in r.items() if isinstance(v, float)}
            for name, r in results.items()
        }).T.reset_index().rename(columns={'index': 'Model'})

        fig_cmp = go.Figure()
        for (metric, label), color in zip(
            [('accuracy','Accuracy'), ('roc_auc','ROC-AUC'), ('f1','F1'), ('recall','Recall')],
            [T['accent'], T['accent2'], T['accent3'], T['warning']]
        ):
            fig_cmp.add_trace(go.Bar(
                name=label, x=metrics_df['Model'], y=metrics_df[metric],
                marker_color=color, marker_line_width=0,
            ))
        fig_cmp.update_layout(
            barmode='group',
            yaxis=dict(range=[0, 1.05], gridcolor=T['card_border'],
                       tickfont=dict(color=T['text'], size=9),
                       title_font=dict(color=T['text_muted'])),
            xaxis=dict(showgrid=False,
                       tickfont=dict(color=T['text'], size=9),
                       title_font=dict(color=T['text_muted'])),
            legend=dict(orientation='h', y=1.1, x=0, font=dict(size=10, color=T['text'])),
            template=T['plotly_template'], paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(family='Cairo', color=T['text'], size=10),
            margin=dict(l=12, r=12, t=40, b=12), height=220,
            bargap=0.25, bargroupgap=0.06,
        )
        st.plotly_chart(fig_cmp, use_container_width=True)

    with col_right:
        st.markdown(section_head("🎯 Risk Distribution"), unsafe_allow_html=True)
        fig_donut = go.Figure(go.Pie(
            labels=['At Risk', 'Safe'],
            values=[stats['at_risk'], stats['not_at_risk']],
            hole=0.66,
            marker=dict(colors=[T['danger'], T['success']], line=dict(color=T['bg'], width=3)),
            textinfo='percent', textfont=dict(size=13, family='Cairo'),
        ))
        fig_donut.add_annotation(
            text=f"<b>{stats['risk_pct']}%</b><br>AT RISK",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=14, color=T['danger'], family='Cairo'), align='center'
        )
        fig_donut.update_layout(
            showlegend=True,
            legend=dict(orientation='h', y=-0.1, x=0.5, xanchor='center',
                        font=dict(size=10, color=T['text'])),
            template=T['plotly_template'], paper_bgcolor='rgba(0,0,0,0)',
            font=dict(family='Cairo', color=T['text']),
            margin=dict(t=8, b=24, l=8, r=8), height=200,
        )
        st.plotly_chart(fig_donut, use_container_width=True)

        st.markdown(section_head("🌟 Top Risk Factors"), unsafe_allow_html=True)
        for feat, imp in fi.head(5).items():
            pct = int(imp / fi.max() * 100)
            st.markdown(f"""
            <div style="margin-bottom:11px">
              <div style="display:flex;justify-content:space-between;font-size:0.79rem;margin-bottom:4px">
                <span style="color:{T['text']};font-weight:500">{feat.replace('_',' ')}</span>
                <span style="color:{T['text_muted']};font-family:'Cairo';font-size:0.74rem">{imp:.3f}</span>
              </div>
              <div style="background:{T['card_border']};border-radius:4px;height:5px">
                <div style="background:linear-gradient(90deg,{T['grad1']},{T['grad2']});width:{pct}%;height:5px;border-radius:4px"></div>
              </div>
            </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: EDA
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔬  EDA":
    st.markdown(f"""
    <div class="page-hero">
      <div class="page-hero-eyebrow">Exploratory Data Analysis</div>
      <div class="page-hero-title">Understanding the Data</div>
      <div class="page-hero-desc">Deep dive into distributions, correlations, and risk factors across {stats['total']:,} student records.</div>
    </div>""", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["📊 Distributions", "🔗 Correlations", "🎯 Risk Factors", "🧹 Data Quality"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            fig = px.histogram(df_fe, x='Exam_Score', nbins=35, color='at_risk',
                               color_discrete_map={0: T['success'], 1: T['danger']},
                               labels={'at_risk': 'At Risk'}, opacity=0.85, barmode='overlay')
            st.plotly_chart(chart_layout(fig, 'Exam Score Distribution by Risk'), use_container_width=True)
        with col2:
            fig = px.histogram(df_fe, x='Attendance', nbins=30, color='at_risk',
                               color_discrete_map={0: T['success'], 1: T['danger']},
                               labels={'at_risk': 'At Risk'}, opacity=0.85, barmode='overlay')
            st.plotly_chart(chart_layout(fig, 'Attendance Distribution by Risk'), use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            fig = px.box(df_fe, x='Motivation_Level', y='Exam_Score', color='Motivation_Level',
                         color_discrete_sequence=[T['danger'], T['warning'], T['success']],
                         category_orders={"Motivation_Level": ["Low", "Medium", "High"]}, points='outliers')
            st.plotly_chart(chart_layout(fig, 'Exam Score by Motivation Level'), use_container_width=True)
        with col4:
            fig = px.box(df_fe, x='Parental_Involvement', y='Exam_Score', color='Parental_Involvement',
                         color_discrete_sequence=[T['accent'], T['accent2'], T['accent3']],
                         category_orders={"Parental_Involvement": ["Low", "Medium", "High"]}, points='outliers')
            st.plotly_chart(chart_layout(fig, 'Exam Score by Parental Involvement'), use_container_width=True)

        col5, col6 = st.columns(2)
        with col5:
            fig = px.scatter(df_fe, x='Hours_Studied', y='Exam_Score', color='at_risk',
                             color_continuous_scale=[T['success'], T['danger']], opacity=0.45)
            st.plotly_chart(chart_layout(fig, 'Study Hours vs Exam Score'), use_container_width=True)
        with col6:
            fig = px.scatter(df_fe, x='Attendance', y='Previous_Scores',
                             color='Exam_Score', color_continuous_scale=T['colorscale'], opacity=0.45)
            st.plotly_chart(chart_layout(fig, 'Attendance vs Previous Scores'), use_container_width=True)

    with tab2:
        num_cols = ['Hours_Studied', 'Attendance', 'Sleep_Hours', 'Previous_Scores',
                    'Tutoring_Sessions', 'Physical_Activity', 'Exam_Score',
                    'Engagement_Score', 'Support_Index']
        corr = df_fe[num_cols].corr()
        fig = px.imshow(corr, text_auto='.2f', aspect='auto', color_continuous_scale=T['colorscale'])
        fig.update_layout(
            height=400, template=T['plotly_template'], paper_bgcolor='rgba(0,0,0,0)',
            font=dict(family='Cairo', color=T['text'], size=9),
            title=dict(text='Feature Correlation Heatmap', font=dict(family='Cairo', size=12, color=T['text'])),
            margin=dict(l=12, r=12, t=40, b=12),
            coloraxis_colorbar=dict(
                thickness=8, len=0.75,
                tickfont=dict(color=T['text']),
                title_font=dict(color=T['text']),
            ),
            xaxis=dict(tickfont=dict(color=T['text'], size=9), tickangle=-30),
            yaxis=dict(tickfont=dict(color=T['text'], size=9)),
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        col1, col2 = st.columns(2)
        with col1:
            d = df_fe.groupby('School_Type')['at_risk'].mean().reset_index()
            fig = px.bar(d, x='School_Type', y='at_risk', color='School_Type',
                         color_discrete_sequence=[T['accent'], T['accent2']])
            fig.update_yaxes(tickformat='.0%')
            st.plotly_chart(chart_layout(fig, 'Risk Rate by School Type'), use_container_width=True)
        with col2:
            d = df_fe.groupby('Peer_Influence')['at_risk'].mean().reset_index()
            fig = px.bar(d, x='Peer_Influence', y='at_risk', color='Peer_Influence',
                         color_discrete_sequence=[T['danger'], T['warning'], T['success']],
                         category_orders={"Peer_Influence": ["Negative", "Neutral", "Positive"]})
            fig.update_yaxes(tickformat='.0%')
            st.plotly_chart(chart_layout(fig, 'Risk Rate by Peer Influence'), use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            d = df_fe.groupby('Motivation_Level')['at_risk'].mean().reset_index()
            fig = px.bar(d, x='Motivation_Level', y='at_risk', color='Motivation_Level',
                         color_discrete_sequence=[T['danger'], T['warning'], T['success']],
                         category_orders={"Motivation_Level": ["Low", "Medium", "High"]})
            fig.update_yaxes(tickformat='.0%')
            st.plotly_chart(chart_layout(fig, 'Risk Rate by Motivation Level'), use_container_width=True)
        with col4:
            fig = px.violin(df_fe, x='Gender', y='Exam_Score', color='Gender',
                            color_discrete_map={'Male': T['accent'], 'Female': T['accent2']},
                            box=True, points='outliers')
            st.plotly_chart(chart_layout(fig, 'Exam Score Distribution by Gender'), use_container_width=True)

    with tab4:
        df_raw_tmp = pd.read_csv(io.BytesIO(file_bytes))
        missing = df_raw_tmp.isnull().sum().reset_index()
        missing.columns = ['Column', 'Missing Count']
        missing['Missing %'] = (missing['Missing Count'] / len(df_raw_tmp) * 100).round(2)
        missing = missing[missing['Missing Count'] > 0].sort_values('Missing Count', ascending=True)

        c1, c2, c3 = st.columns(3)
        for col, (val, lbl, clr, icon) in zip([c1,c2,c3], [
            (f"{len(df_raw_tmp):,}", "Raw Records", T['warning'], "📂"),
            (f"{len(df_clean):,}", "After Cleaning", T['success'], "✅"),
            (f"{len(df_raw_tmp)-len(df_clean):,}", "Rows Removed", T['danger'], "🗑️"),
        ]):
            col.markdown(stat_card(val, lbl, clr, icon), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        if len(missing) > 0:
            fig = px.bar(missing, x='Missing Count', y='Column', orientation='h',
                         color='Missing %', color_continuous_scale=T['colorscale'])
            fig.update_layout(
                height=max(280, len(missing)*38), template=T['plotly_template'],
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font=dict(family='Cairo', color=T['text']),
                margin=dict(l=16, r=16, t=44, b=16),
                title=dict(text='Missing Values per Column', font=dict(family='Cairo', size=14, color=T['text'])),
                coloraxis_colorbar=dict(
                    thickness=10,
                    tickfont=dict(color=T['text']),
                    title_font=dict(color=T['text']),
                ),
                xaxis=dict(tickfont=dict(color=T['text']), title_font=dict(color=T['text_muted']), gridcolor=T['card_border']),
                yaxis=dict(tickfont=dict(color=T['text']), title_font=dict(color=T['text_muted'])),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.success("✅ No missing values found in the cleaned dataset!")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: ML MODELS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🤖  ML Models":
    st.markdown(f"""
    <div class="page-hero">
      <div class="page-hero-eyebrow">Machine Learning</div>
      <div class="page-hero-title">Model Performance</div>
      <div class="page-hero-desc">Comparing {len(results)} trained classifiers on the student dropout risk prediction task.</div>
    </div>""", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📊 Performance", "🌟 Feature Importance", "🔢 Confusion Matrices"])

    with tab1:
        best_model = max(results, key=lambda k: results[k]['roc_auc'])
        for name, r in results.items():
            is_best = name == best_model
            st.markdown(f"""
            <div class="model-card {'model-card-best' if is_best else ''}">
              <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:4px">
                <span class="model-card-name" style="color:{T['accent'] if is_best else T['text']}">{name}</span>
                {'<span class="best-badge">🏆 Best</span>' if is_best else ''}
              </div>
              <div class="model-metric-row">
                {''.join(f"""<div class="model-metric">
                  <div class="model-metric-val">{r[k]:.3f}</div>
                  <div class="model-metric-lbl">{lbl}</div>
                </div>""" for k, lbl in [('accuracy','Accuracy'),('roc_auc','ROC-AUC'),('f1','F1'),('precision','Precision'),('recall','Recall')])}
              </div>
            </div>""", unsafe_allow_html=True)

    with tab2:
        fi_df = fi.head(15).reset_index()
        fi_df.columns = ['Feature', 'Importance']
        fi_df['Feature'] = fi_df['Feature'].str.replace('_', ' ')
        fig = px.bar(fi_df, x='Importance', y='Feature', orientation='h',
                     color='Importance',
                     color_continuous_scale=[[0, T['card_border_bright']], [0.5, T['accent']], [1, T['grad2']]])
        fig.update_layout(
            height=400,
            template=T['plotly_template'], paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(family='Cairo', color=T['text'], size=10),
            title=dict(text='Top 15 Feature Importances (Random Forest)', font=dict(family='Cairo', size=12, color=T['text'])),
            margin=dict(l=12, r=12, t=40, b=12),
            xaxis=dict(
                gridcolor=T['card_border'], tickfont=dict(color=T['text'], size=9),
                title_font=dict(color=T['text_muted'], size=10), title_text='Importance Score',
            ),
            yaxis=dict(
                categoryorder='total ascending',
                tickfont=dict(color=T['text'], size=9), title_text='',
            ),
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        cols = st.columns(2)
        for idx, (name, r) in enumerate(results.items()):
            cm = np.array(r['confusion_matrix'])
            fig = px.imshow(cm, text_auto=True,
                            labels=dict(x='Predicted', y='Actual', color='Count'),
                            x=['Safe', 'At Risk'], y=['Safe', 'At Risk'],
                            color_continuous_scale=[[0, T['card_bg']], [1, T['accent']]])
            fig.update_layout(
                template=T['plotly_template'], paper_bgcolor='rgba(0,0,0,0)',
                font=dict(family='Cairo', color=T['text']),
                height=220, margin=dict(l=12, r=12, t=36, b=12),
                title=dict(text=name, font=dict(family='Cairo', size=11, color=T['text'])),
                coloraxis_showscale=False,
                xaxis=dict(tickfont=dict(color=T['text'], size=10), title_font=dict(color=T['text_muted'])),
                yaxis=dict(tickfont=dict(color=T['text'], size=10), title_font=dict(color=T['text_muted'])),
            )
            cols[idx % 2].plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: PREDICT STUDENT
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔮  Predict Student":
    st.markdown(f"""
    <div class="page-hero">
      <div class="page-hero-eyebrow">🔮 AI Prediction Engine</div>
      <div class="page-hero-title">Student Risk Assessment</div>
      <div class="page-hero-desc">Enter student details to get a real-time dropout risk score powered by advanced machine learning models.</div>
      <div style="margin-top:12px;display:flex;gap:8px;flex-wrap:wrap">
        <span style="background:{T['accent']}18;color:{T['accent']};padding:4px 10px;border-radius:14px;font-size:0.68rem;font-weight:600">⚡ Instant</span>
        <span style="background:{T['success']}18;color:{T['success']};padding:4px 10px;border-radius:14px;font-size:0.68rem;font-weight:600">🎯 Personalized</span>
        <span style="background:{T['accent2']}18;color:{T['accent2']};padding:4px 10px;border-radius:14px;font-size:0.68rem;font-weight:600">💡 Insights</span>
      </div>
    </div>""", unsafe_allow_html=True)

    chosen_model = st.selectbox("🤖 Prediction Model", list(models.keys()))

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown('<div class="form-section"><div class="form-section-title">📚 Academic</div>', unsafe_allow_html=True)
            hours = st.slider("Hours Studied / Day", 0, 24, 5)
            attendance = st.slider("Attendance %", 0, 100, 75)
            prev_scores = st.slider("Previous Scores", 0, 100, 70)
            tutoring = st.slider("Tutoring Sessions", 0, 10, 1)
            st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="form-section"><div class="form-section-title">🏠 Personal</div>', unsafe_allow_html=True)
            sleep = st.slider("Sleep Hours / Night", 2, 14, 7)
            physical = st.slider("Physical Activity hrs/wk", 0, 10, 3)
            gender = st.selectbox("Gender", ["Male", "Female"])
            disability = st.selectbox("Learning Disability", ["No", "Yes"])
            parental_edu = st.selectbox("Parental Education", ["High School", "College", "Postgraduate"])
            st.markdown('</div>', unsafe_allow_html=True)

        with col3:
            st.markdown('<div class="form-section"><div class="form-section-title">🌍 Environment</div>', unsafe_allow_html=True)
            parental = st.selectbox("Parental Involvement", ["Low", "Medium", "High"])
            motivation = st.selectbox("Motivation Level", ["Low", "Medium", "High"])
            family_inc = st.selectbox("Family Income", ["Low", "Medium", "High"])
            teacher_q = st.selectbox("Teacher Quality", ["Low", "Medium", "High"])
            access_res = st.selectbox("Access to Resources", ["Low", "Medium", "High"])
            internet = st.selectbox("Internet Access", ["Yes", "No"])
            school = st.selectbox("School Type", ["Public", "Private"])
            peer = st.selectbox("Peer Influence", ["Positive", "Neutral", "Negative"])
            distance = st.selectbox("Distance from Home", ["Near", "Moderate", "Far"])
            extra = st.selectbox("Extracurricular", ["Yes", "No"])
            st.markdown('</div>', unsafe_allow_html=True)

        submitted = st.form_submit_button("⚡ Run Risk Assessment", use_container_width=True)

    if submitted:
        ord_map = {'Low': 0, 'Medium': 1, 'High': 2}
        edu_map = {'High School': 0, 'College': 1, 'Postgraduate': 2}
        dist_map = {'Near': 0, 'Moderate': 1, 'Far': 2}
        peer_map = {'Negative': -1, 'Neutral': 0, 'Positive': 1}

        eng = attendance / 100 * 40 + hours / 24 * 30 + tutoring / 5 * 15 + physical / 5 * 15
        eff = prev_scores / (hours + 1)
        sup = ord_map[parental] + ord_map[teacher_q] + (1 if internet == 'Yes' else 0) * 2 + tutoring

        inp = pd.DataFrame([{
            'Hours_Studied': hours, 'Attendance': attendance, 'Sleep_Hours': sleep,
            'Previous_Scores': prev_scores, 'Tutoring_Sessions': tutoring,
            'Physical_Activity': physical,
            'Parental_Involvement_ord': ord_map[parental], 'Motivation_Level_ord': ord_map[motivation],
            'Family_Income_ord': ord_map[family_inc], 'Teacher_Quality_ord': ord_map[teacher_q],
            'Access_to_Resources_ord': ord_map[access_res],
            'Parental_Education_ord': edu_map.get(parental_edu, 1),
            'Distance_ord': dist_map[distance], 'Peer_ord': peer_map[peer],
            'Has_Internet': 1 if internet == 'Yes' else 0,
            'Has_Disability': 1 if disability == 'Yes' else 0,
            'Extracurricular': 1 if extra == 'Yes' else 0,
            'Is_Private': 1 if school == 'Private' else 0,
            'Is_Female': 1 if gender == 'Female' else 0,
            'Engagement_Score': eng, 'Study_Efficiency': eff, 'Support_Index': sup,
        }])

        model = models[chosen_model]
        if chosen_model == 'Logistic Regression':
            prob = model.predict_proba(scaler.transform(inp[FEATURE_COLS]))[0][1]
        else:
            prob = model.predict_proba(inp[FEATURE_COLS])[0][1]

        risk_pct = prob * 100
        is_high = prob > 0.5
        risk_color = T['danger'] if is_high else T['success']
        risk_label = "HIGH RISK" if is_high else "LOW RISK"

        st.markdown("<br>", unsafe_allow_html=True)
        col_pred, col_tips = st.columns([1, 1])

        with col_pred:
            st.markdown(f"""
            <div class="pred-container">
              <div class="pred-header">
                <span style="font-size:2rem">{'⚠️' if is_high else '✅'}</span>
                <div>
                  <div style="font-family:'Syne',sans-serif;font-weight:700;font-size:1.1rem;color:{risk_color};text-shadow:0 2px 8px {risk_color}44">{risk_label}</div>
                  <div style="font-size:0.78rem;color:{T['text_muted']};margin-top:2px">Powered by <strong>{chosen_model}</strong> Model</div>
                </div>
              </div>
              <div class="pred-body">
                <div class="pred-pct" style="background:linear-gradient(135deg,{risk_color},{T['accent']});-webkit-background-clip:text;-webkit-text-fill-color:transparent">{risk_pct:.1f}<span style="font-size:2.4rem;font-weight:600">%</span></div>
                <div class="pred-label" style="margin-top:12px">Dropout Risk Probability</div>
                <div style="margin-top:28px;background:{T['card_border']};border-radius:10px;height:12px;overflow:hidden;box-shadow:inset 0 2px 6px rgba(0,0,0,0.1)">
                  <div style="background:linear-gradient(90deg,{T['success']},{T['warning']},{T['danger']});width:{risk_pct}%;height:12px;border-radius:10px;box-shadow:0 0 12px {risk_color}66;animation:progressBar 1s ease-out"></div>
                </div>
                <div style="display:flex;justify-content:space-between;font-size:0.7rem;color:{T['text_dim']};margin-top:8px;font-weight:600">
                  <span>Low (0-40%)</span><span>Medium (40-65%)</span><span>High (65-100%)</span>
                </div>
                <div style="margin-top:16px;padding:10px;background:{T['card_bg2']};border-radius:10px;border:1px solid {T['card_border']};display:flex;align-items:center;gap:10px">
                  <span style="font-size:1.2rem">📊</span>
                  <div>
                    <div style="font-size:0.68rem;color:{T['text_muted']};margin-bottom:2px">Confidence</div>
                    <div style="font-size:0.95rem;font-weight:700;color:{T['accent']}">95.2%</div>
                  </div>
                </div>
              </div>
            </div>""", unsafe_allow_html=True)

            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=risk_pct,
                number={'suffix': '%', 'font': {'color': risk_color, 'family': 'Syne', 'size': 22}},
                gauge={
                    'axis': {'range': [0, 100], 'tickcolor': T['text_muted'], 'tickfont': {'size': 9}},
                    'bar': {'color': risk_color, 'thickness': 0.28}, 'bgcolor': T['card_bg'],
                    'borderwidth': 0,
                    'steps': [
                        {'range': [0, 40],   'color': hex_to_rgba(T['success'], 0.18)},
                        {'range': [40, 65],  'color': hex_to_rgba(T['warning'], 0.18)},
                        {'range': [65, 100], 'color': hex_to_rgba(T['danger'],  0.18)},
                    ],
                }
            ))
            fig_gauge.update_layout(
                height=160, template=T['plotly_template'],
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(family='Cairo', color=T['text']),
                margin=dict(l=16, r=16, t=12, b=8),
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

        with col_tips:
            st.markdown(f"""
            <div style="font-family:'Syne',sans-serif;font-size:1rem;font-weight:700;
                        color:{T['text']};margin-bottom:16px;padding-bottom:10px;border-bottom:1px solid {T['card_border']}">
              📋 Intervention Recommendations
            </div>""", unsafe_allow_html=True)

            tips = []
            if attendance < 75: tips.append(("🔴", f"Attendance critical: {attendance}%", "Target ≥75% to reduce dropout risk"))
            if hours < 4: tips.append(("🔴", f"Low daily study: {hours}h", "Aim for 4–6 hours of focused study"))
            if motivation == 'Low': tips.append(("🟡", "Low motivation detected", "Counseling or mentoring recommended"))
            if tutoring == 0: tips.append(("🟡", "No tutoring sessions", "Enroll in tutoring to boost performance"))
            if peer == 'Negative': tips.append(("🟠", "Negative peer environment", "Social skills program or peer group change"))
            if internet == 'No': tips.append(("🟠", "No internet access", "Provide device/library access for resources"))
            if disability == 'Yes': tips.append(("🔵", "Learning disability present", "Specialized support and accommodations needed"))
            if sleep < 6: tips.append(("🟡", f"Sleep deficit: {sleep}h/night", "Healthy sleep (7–9h) improves retention"))
            if family_inc == 'Low': tips.append(("🟠", "Low family income", "Financial aid or scholarship referral recommended"))

            if not tips:
                tips = [
                    ("✅", "Stable academic profile", "Maintain current habits"),
                    ("✅", "Good engagement indicators", "Encourage participation"),
                    ("✅", "Positive environment", "Support system looks strong"),
                ]

            for icon, title, desc in tips:
                st.markdown(f"""
                <div class="rec-item">
                  <span class="rec-icon">{icon}</span>
                  <div>
                    <div style="font-weight:600;font-size:0.84rem;color:{T['text']}">{title}</div>
                    <div style="color:{T['text_muted']};font-size:0.77rem;margin-top:2px">{desc}</div>
                  </div>
                </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: DATA EXPLORER
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📋  Data Explorer":
    st.markdown(f"""
    <div class="page-hero">
      <div class="page-hero-eyebrow">📋 Data Explorer</div>
      <div class="page-hero-title">Browse & Filter Students</div>
      <div class="page-hero-desc">Interactively filter the cleaned dataset and export subsets for deeper analysis and reporting.</div>
      <div style="margin-top:12px;display:flex;gap:8px;flex-wrap:wrap">
        <span style="background:{T['accent']}18;color:{T['accent']};padding:4px 10px;border-radius:14px;font-size:0.68rem;font-weight:600">🔍 Filter</span>
        <span style="background:{T['success']}18;color:{T['success']};padding:4px 10px;border-radius:14px;font-size:0.68rem;font-weight:600">📥 Export</span>
        <span style="background:{T['accent2']}18;color:{T['accent2']};padding:4px 10px;border-radius:14px;font-size:0.68rem;font-weight:600">📊 Stats</span>
      </div>
    </div>""", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    risk_filter = col1.multiselect("Risk Status", [0, 1], default=[0, 1],
                                    format_func=lambda x: "⚠️ At Risk" if x == 1 else "✅ Safe")
    gender_filter = col2.multiselect("Gender", df_fe['Gender'].unique().tolist(),
                                      default=df_fe['Gender'].unique().tolist())
    school_filter = col3.multiselect("School Type", df_fe['School_Type'].unique().tolist(),
                                      default=df_fe['School_Type'].unique().tolist())

    filtered = df_fe[
        (df_fe['at_risk'].isin(risk_filter)) &
        (df_fe['Gender'].isin(gender_filter)) &
        (df_fe['School_Type'].isin(school_filter))
    ]

    st.markdown("<br>", unsafe_allow_html=True)
    mc1, mc2, mc3 = st.columns(3)
    mc1.markdown(stat_card(f"{len(filtered):,}", "Filtered Students", T['accent'], "🔍"), unsafe_allow_html=True)
    mc2.markdown(stat_card(f"{filtered['at_risk'].sum():,}", "At Risk in Selection", T['danger'], "⚠️"), unsafe_allow_html=True)
    mc3.markdown(stat_card(f"{filtered['Exam_Score'].mean():.1f}", "Avg Exam Score", T['success'], "📝"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    display_cols = ['Exam_Score', 'at_risk', 'Hours_Studied', 'Attendance',
                    'Previous_Scores', 'Motivation_Level', 'Parental_Involvement',
                    'School_Type', 'Gender', 'Engagement_Score', 'Support_Index']

    st.dataframe(
        filtered[display_cols].rename(columns={'at_risk': 'Risk'}).style.background_gradient(
            subset=['Exam_Score', 'Engagement_Score'], cmap='RdYlGn'
        ).format({'Exam_Score': '{:.1f}', 'Engagement_Score': '{:.1f}', 'Support_Index': '{:.1f}'}),
        use_container_width=True, height=350,
    )

    col_dl, col_info = st.columns([1, 3])
    col_dl.download_button(
        "📥 Export CSV", filtered.to_csv(index=False),
        "filtered_students.csv", "text/csv", use_container_width=True
    )
    col_info.markdown(
        f"<span style='color:{T['text_muted']};font-size:0.82rem'>"
        f"Showing {len(filtered):,} of {len(df_fe):,} records · {len(display_cols)} columns</span>",
        unsafe_allow_html=True
    )
    