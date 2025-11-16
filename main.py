import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class ChurnPredictor:
    def __init__(self):
        self.rf_model = None
        self.xgb_model = None
        self.scaler = StandardScaler()

    def generate_sample_data(self, n_samples=1000):
        """Generate synthetic customer data"""
        np.random.seed(42)

        data = {
            'tenure': np.random.randint(1, 72, n_samples),
            'monthly_charges': np.random.uniform(20, 120, n_samples),
            'total_charges': np.random.uniform(100, 8000, n_samples),
            'contract_type': np.random.choice([0, 1, 2], n_samples),  # 0: Month-to-month, 1: One year, 2: Two year
            'payment_method': np.random.choice([0, 1, 2, 3], n_samples),
            'internet_service': np.random.choice([0, 1, 2], n_samples),
            'online_security': np.random.choice([0, 1], n_samples),
            'tech_support': np.random.choice([0, 1], n_samples),
            'num_services': np.random.randint(0, 8, n_samples),
            'customer_service_calls': np.random.randint(0, 10, n_samples)
        }

        df = pd.DataFrame(data)

        # Create target variable with realistic patterns
        churn_probability = (
            0.3 * (df['tenure'] < 12) +
            0.2 * (df['contract_type'] == 0) +
            0.15 * (df['customer_service_calls'] > 5) +
            0.1 * (df['monthly_charges'] > 80) +
            0.05 * (df['online_security'] == 0)
        )

        df['churn'] = (np.random.random(n_samples) < churn_probability).astype(int)

        return df

    def train_models(self, X_train, X_test, y_train, y_test):
        """Train Random Forest and XGBoost models"""
        print("\n🤖 Training Random Forest model...")
        self.rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        self.rf_model.fit(X_train, y_train)
        rf_score = self.rf_model.score(X_test, y_test)
        print(f"✓ Random Forest Accuracy: {rf_score:.4f}")

        print("\n🤖 Training XGBoost model...")
        self.xgb_model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            tree_method='hist'  # Compatible with M3/M4
        )
        self.xgb_model.fit(X_train, y_train)
        xgb_score = self.xgb_model.score(X_test, y_test)
        print(f"✓ XGBoost Accuracy: {xgb_score:.4f}")

        return rf_score, xgb_score

    def evaluate_model(self, model, X_test, y_test, model_name):
        """Evaluate model performance"""
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]

        print(f"\n{'='*60}")
        print(f"{model_name} Performance Metrics")
        print(f"{'='*60}")
        print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))
        print(f"ROC-AUC Score: {roc_auc_score(y_test, y_pred_proba):.4f}")

        return y_pred, y_pred_proba

    def plot_feature_importance(self, X, feature_names):
        """Plot feature importance for Random Forest"""
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': self.rf_model.feature_importances_
        }).sort_values('importance', ascending=False)

        plt.figure(figsize=(10, 6))
        sns.barplot(data=importance_df, x='importance', y='feature', palette='viridis')
        plt.title('Feature Importance - Random Forest', fontsize=14, fontweight='bold')
        plt.xlabel('Importance Score')
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        print("\n✓ Feature importance plot saved")
        plt.show()

        return importance_df

    def plot_confusion_matrices(self, y_test, rf_pred, xgb_pred):
        """Plot confusion matrices for both models"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Random Forest
        sns.heatmap(confusion_matrix(y_test, rf_pred), annot=True, fmt='d', 
                   cmap='Blues', ax=axes[0], cbar=False)
        axes[0].set_title('Random Forest', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Actual')
        axes[0].set_xlabel('Predicted')

        # XGBoost
        sns.heatmap(confusion_matrix(y_test, xgb_pred), annot=True, fmt='d',
                   cmap='Greens', ax=axes[1], cbar=False)
        axes[1].set_title('XGBoost', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Actual')
        axes[1].set_xlabel('Predicted')

        plt.tight_layout()
        plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
        print("✓ Confusion matrices saved")
        plt.show()

    def run_pipeline(self):
        """Execute full prediction pipeline"""
        print("\n" + "="*60)
        print("Customer Churn Prediction Pipeline")
        print("="*60)

        # Generate data
        print("\n📊 Generating synthetic customer data...")
        df = self.generate_sample_data(1000)
        print(f"✓ Generated {len(df)} customer records")
        print(f"✓ Churn rate: {df['churn'].mean():.2%}")

        # Prepare data
        X = df.drop('churn', axis=1)
        y = df['churn']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Train models
        self.train_models(X_train_scaled, X_test_scaled, y_train, y_test)

        # Evaluate models
        rf_pred, rf_proba = self.evaluate_model(self.rf_model, X_test_scaled, y_test, "Random Forest")
        xgb_pred, xgb_proba = self.evaluate_model(self.xgb_model, X_test_scaled, y_test, "XGBoost")

        # Visualizations
        print("\n📈 Generating visualizations...")
        feature_importance = self.plot_feature_importance(X_train_scaled, X.columns)
        self.plot_confusion_matrices(y_test, rf_pred, xgb_pred)

        # Save feature importance
        feature_importance.to_csv('feature_importance.csv', index=False)
        print("✓ Feature importance saved to CSV")

        print("\n" + "="*60)
        print("Pipeline Complete!")
        print("="*60 + "\n")

if __name__ == "__main__":
    predictor = ChurnPredictor()
    predictor.run_pipeline()
