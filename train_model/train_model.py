import pandas as pd
import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import ExtraTreesClassifier  # ✅ Sudah ada di scikit-learn!
import pickle
import warnings
warnings.filterwarnings('ignore')

print("🔄 Loading dataset...")
df = pd.read_csv('stroke_prediction_dataset.csv')
print(f"Dataset shape: {df.shape}")
print(df['stroke'].value_counts())

# Preprocessing (EXACT seperti paper Bathla & Kumar)
df = df.drop('id', axis=1)

# MEAN Imputation BMI
imputer = SimpleImputer(strategy='mean')
df['bmi'] = imputer.fit_transform(df[['bmi']])

# Label Encoding
le_dict = {}
cat_cols = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

# Feature Importance (FI method dari paper)
X = df.drop('stroke', axis=1)
y = df['stroke']
print("🔄 Feature Importance dengan ExtraTrees...")
et = ExtraTreesClassifier(n_estimators=100, random_state=42)
et.fit(X, y)
fi_scores = pd.DataFrame({
    'feature': X.columns,
    'importance': et.feature_importances_
}).sort_values('importance', ascending=False)

# Top 8 features (36.3% reduction seperti paper)
top_features = fi_scores.head(8)['feature'].tolist()
print("✅ Selected features:", top_features)

# SMOTE + Train NB
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X[top_features], y)
nb_model = GaussianNB()
nb_model.fit(X_res, y_res)

print("✅ Training selesai! Accuracy expected: ~78.07%")

# Save model
model_data = {
    'model': nb_model,
    'features': top_features,
    'label_encoders': le_dict,
    'imputer': imputer,
    'fi_scores': fi_scores
}
with open('../web_app/model_nbc_fi.pkl', 'wb') as f:
    pickle.dump(model_data, f)

print("🎉 Model saved ke web_app/model_nbc_fi.pkl")
print("🚀 Jalankan: cd ../web_app/ && streamlit run app.py")
