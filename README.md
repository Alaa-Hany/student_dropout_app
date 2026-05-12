<<<<<<< HEAD
# 🎓 Student Dropout Risk Analysis Dashboard

## مشروع تحليل مخاطر التسرب الدراسي بالذكاء الاصطناعي

---

## 📁 هيكل المشروع

```
student_dropout_app/
│
├── app.py               # الداشبورد الرئيسي (Streamlit)
├── data_pipeline.py     # تنظيف البيانات + Feature Engineering + ML
├── requirements.txt     # المتطلبات
└── README.md
```

---

## 🔧 التثبيت والتشغيل

```bash
# 1. تثبيت المتطلبات
pip install -r requirements.txt

# 2. تشغيل التطبيق
streamlit run app.py
```

ضع ملف `StudentPerformanceFactors.csv` في نفس مجلد المشروع أو ارفعه من داخل التطبيق.

---

## 🚀 مراحل المشروع

### 1. 🧹 Data Cleaning
- إزالة القيم الغريبة: `!!`, `unknown`, `N/A`
- تطبيع الكاتيجوريز (مثلاً: `PUBLIC` → `Public`, `HIGH` → `High`)
- معالجة الـ outliers في `Exam_Score` (إزالة 999, 888, -99)
- Imputation بالـ median للأرقام، والـ mode للـ categoricals

### 2. 🔬 Exploratory Data Analysis (EDA)
- توزيع الدرجات حسب الخطر
- Correlation heatmap
- تحليل عوامل الخطر (دخل الأسرة، الحضور، التحفيز)
- جودة البيانات قبل وبعد التنظيف

### 3. ⚙️ Feature Engineering
- **`at_risk`**: target variable (Exam_Score < 65 → 1)
- **`Engagement_Score`**: مزيج من الحضور + ساعات الدراسة + التدريس
- **`Study_Efficiency`**: الدرجة السابقة ÷ ساعات الدراسة
- **`Support_Index`**: مزيج من دعم الأهل + جودة التعليم + الإنترنت
- Ordinal encoding للمستويات (Low/Medium/High)

### 4. 🤖 ML Models
| Model | Accuracy | ROC-AUC | F1 |
|-------|----------|---------|-----|
| Logistic Regression | 89.5% | 94.1% | 74.9% |
| Decision Tree | 84.5% | 87.2% | 58.3% |
| Random Forest | 86.9% | 92.7% | 62.6% |
| XGBoost | 89.2% | 94.2% | 73.8% |

### 5. 📊 Dashboard Pages
- **Overview**: KPIs + best model + risk distribution
- **EDA**: توزيعات + correlations + عوامل الخطر
- **ML Models**: مقارنة النماذج + Feature Importance + Confusion Matrices
- **Predict Student**: إدخال بيانات طالب والحصول على تقييم الخطر فوراً
- **Data Explorer**: فلترة وتصفح البيانات + تحميل

---

## 🎨 الثيمات المتاحة
- 🌙 **Dark Cosmos** (داكن أزرق كوني)
- ☀️ **Light Scholar** (فاتح احترافي)
- 🌿 **Forest Focus** (داكن أخضر)
- 🌸 **Soft Blossom** (فاتح وردي)

---

## 📊 Dataset Features
| Feature | Type | Description |
|---------|------|-------------|
| Hours_Studied | Numeric | ساعات الدراسة يومياً |
| Attendance | Numeric | نسبة الحضور % |
| Parental_Involvement | Categorical | مشاركة الوالدين |
| Access_to_Resources | Categorical | الوصول للموارد |
| Sleep_Hours | Numeric | ساعات النوم |
| Previous_Scores | Numeric | الدرجات السابقة |
| Motivation_Level | Categorical | مستوى الدافعية |
| Tutoring_Sessions | Numeric | جلسات التدريس الخاص |
| Family_Income | Categorical | الدخل الأسري |
| Exam_Score | Numeric | درجة الامتحان (Target) |

---

## 🎯 Target Variable
`at_risk = 1` إذا كان `Exam_Score < 65` → الطالب في خطر تعليمي

---

Built with ❤️ using Python, Streamlit, XGBoost, and Plotly
=======
# student_dropout_app
>>>>>>> 2b22501ebbeb82e1bd0607ef26a1655145776aca
