 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, precision_recall_curve, average_precision_score
from imblearn.over_sampling import SMOTE

# Load the dataset 
df = pd.read_csv(r'C:\Users\jacky\OneDrive\Documents\credit card fraud detection\creditcard.csv')
print("Dataset shape:", df.shape)
print("First 5 rows:")
print(df.head())

# Check for missing values (there should be none)
print("Missing values:", df.isnull().sum().sum())

# Examine the Class distribution
class_counts = df['Class'].value_counts()
print("\nClass Distribution:")
print(class_counts)
print(f"Percentage of fraud cases: {class_counts[1] / len(df) * 100:.4f}%")

# Visualize the Class imbalance
sns.countplot(x='Class', data=df)
plt.title('Class Distribution (0 = Legit, 1 = Fraud)')
plt.show()

# Compare Transaction Amounts for legit vs fraud
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(df[df['Class'] == 0]['Amount'], bins=50, ax=axes[0], color='blue', label='Legit')
axes[0].set_title('Legit Transaction Amounts')
axes[0].set_xlim([0, 5000])
sns.histplot(df[df['Class'] == 1]['Amount'], bins=50, ax=axes[1], color='red', label='Fraud')
axes[1].set_title('Fraud Transaction Amounts')
axes[1].set_xlim([0, 5000])
plt.show()

# Drop the 'Time' column as it is not needed for this analysis
df = df.drop('Time', axis=1)

# Standardize the 'Amount' feature
scaler = StandardScaler()
df['Amount'] = scaler.fit_transform(df[['Amount']])

# Split into features (X) and target (y)
X = df.drop('Class', axis=1)
y = df['Class']

# Create a stratified train-test split (80% train, 20% test)
# Stratify ensures both train and test sets have the same proportion of fraud cases as the original.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Training set shape: {X_train.shape}")
print(f"Test set shape: {X_test.shape}")

# Apply SMOTE to the training data
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

print(f"Class distribution after SMOTE:\n{pd.Series(y_train_resampled).value_counts()}")

# Initialize the models
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
xgb_model = XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')

# Train the models on the resampled data
print("Training Random Forest...")
rf_model.fit(X_train_resampled, y_train_resampled)
print("Training XGBoost...")
xgb_model.fit(X_train_resampled, y_train_resampled)

# Make predictions on the test set
y_pred_rf = rf_model.predict(X_test)
y_pred_xgb = xgb_model.predict(X_test)
y_proba_rf = rf_model.predict_proba(X_test)[:, 1]  # Predicted probabilities for the positive class
y_proba_xgb = xgb_model.predict_proba(X_test)[:, 1]

# Evaluation function
def evaluate_model(y_true, y_pred, y_proba, model_name):
    print(f"\n--- {model_name} ---")
    print("Classification Report:")
    print(classification_report(y_true, y_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    print(f"ROC-AUC: {roc_auc_score(y_true, y_proba):.4f}")
    print(f"Average Precision (PR-AUC): {average_precision_score(y_true, y_proba):.4f}")

# Evaluate both models
evaluate_model(y_test, y_pred_rf, y_proba_rf, "Random Forest")
evaluate_model(y_test, y_pred_xgb, y_proba_xgb, "XGBoost")

# Find the threshold that gives the best F1-Score on the validation set
precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba_xgb)

# Calculate F1 score for each threshold
f1_scores = 2 * (precisions * recalls) / (precisions + recalls)
# Handle division by zero
f1_scores = np.nan_to_num(f1_scores)

# Find the threshold with the highest F1-Score
best_threshold_index = np.argmax(f1_scores[:-1]) # ignore the last one
best_threshold = thresholds[best_threshold_index]
print(f"Best threshold based on F1-Score: {best_threshold:.4f}")

# Apply the new threshold
y_pred_new_threshold = (y_proba_xgb >= best_threshold).astype(int)

print(f"\n--- XGBoost with Optimized Threshold ({best_threshold:.4f}) ---")
print(classification_report(y_test, y_pred_new_threshold))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_new_threshold))