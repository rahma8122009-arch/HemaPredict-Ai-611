import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import shap
import os

class EnsembleInferenceCore:
    """
    Orchestrates tree-based ensemble models (XGBoost, LightGBM, CatBoost) to process clinical features
    and output weighted multi-class probabilities alongside game-theoretic SHAP explanations.
    Now trained on real-world dataset from Kaggle.
    """
    def __init__(self):
        # Initializing the ensemble with standard hyper-parameters
        self.xgb_model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
        self.lgb_model = lgb.LGBMClassifier(random_state=42)
        self.cat_model = CatBoostClassifier(verbose=0, random_state=42)
        self.explainer = None
        self.is_trained = False

    def train_ensemble(self, file_path="processed_training_data.csv"):
        """
        Trains the ensemble models on real data from Kaggle (processed_training_data.csv).
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"لم يتم العثور على ملف البيانات الحقيقية في المسار: {file_path}")
            
        # 1. تحميل البيانات الحقيقية من كاجل
        df = pd.read_csv(file_path)
        
        # 2. التحقق من وجود عمود RBC أو حسابه من المؤشرات الأخرى بيولوجياً
        if 'RBC' not in df.columns:
            if 'Hemoglobin' in df.columns and 'HRR' in df.columns:
                df['RBC'] = df['Hemoglobin'] / (df['HRR'] + 1e-9)
            else:
                df['RBC'] = 4.5  # قيمة افتراضية طبيعية في حال غيابها تماماً
                
        # 3. تحديد الميزات التسعة المطلوبة للتطبيق بالترتيب الهندسي الدقيق
        feature_columns = ['Neutrophils', 'Lymphocytes', 'Platelets', 'Hemoglobin', 'RBC', 'NLR', 'PLR', 'SII', 'HRR']
        
        X = df[feature_columns]
        y = df['CancerLabel']  # عمود التصنيف المستهدف الحقيقي (0 أو 1 أو 2)
        
        # 4. تدريب خوارزميات التعلم الآلي الثلاثة على البيانات الواقعية
        self.xgb_model.fit(X, y)
        self.lgb_model.fit(X, y)
        self.cat_model.fit(X, y)
        
        # 5. ربط أداة التفسير العلمي (SHAP) بالنموذج المدرب
        self.explainer = shap.TreeExplainer(self.xgb_model)
        self.is_trained = True

    def predict_risk(self, X_patient: pd.DataFrame) -> dict:
        """
        Computes consensus probability distributions across the gradient boosting architectures.
        """
        if not self.is_trained:
            self.train_ensemble()
            
        xgb_proba = self.xgb_model.predict_proba(X_patient)[0]
        lgb_proba = self.lgb_model.predict_proba(X_patient)[0]
        cat_proba = self.cat_model.predict_proba(X_patient)[0]
        
        # Calculating the multi-class consensus weighted probabilities
        consensus_proba = (xgb_proba + lgb_proba + cat_proba) / 3.0
        
        classes = ['Healthy Cohort Profile', 'Hematological Malignancy', 'Solid Tissue Neoplasm']
        pred_class_idx = np.argmax(consensus_proba)
        
        return {
            'predicted_class': classes[pred_class_idx],
            'confidence': consensus_proba[pred_class_idx],
            'probabilities': dict(zip(classes, consensus_proba)),
            'class_index': pred_class_idx
        }

    def get_shap_values(self, X_patient: pd.DataFrame):
        """
        Extracts game-theoretic feature attributions for personalized clinical interpretability.
        """
        if not self.is_trained:
            self.train_ensemble()
        return self.explainer(X_patient)