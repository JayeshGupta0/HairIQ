import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score
import lightgbm as lgb
import warnings

warnings.filterwarnings("ignore")

# Load Dataset
data_path = "data/dataset.csv"
if not os.path.exists(data_path):
    print("Dataset not found!")
    exit()

df = pd.read_csv(data_path)

# Separate features and target
X_raw = df.drop(columns=["hairstyle"])
y_raw = df["hairstyle"]

# Encode categorical variables
X = X_raw.copy()
for col in X.columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])

le_y = LabelEncoder()
y = le_y.fit_transform(y_raw)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

models = {
    "Random Forest": RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42),
    "KNN (Hamming)": KNeighborsClassifier(n_neighbors=7, weights='distance', metric='hamming'),
    "LightGBM": lgb.LGBMClassifier(n_estimators=300, random_state=42, learning_rate=0.05, num_leaves=31, force_col_wise=True, verbose=-1)
}

results = {"Model": [], "Metric": [], "Score": []}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    prec = precision_score(y_test, y_pred, average='weighted')
    
    results["Model"].extend([name, name, name])
    results["Metric"].extend(["Accuracy", "F1-Score", "Precision"])
    results["Score"].extend([acc, f1, prec])

results_df = pd.DataFrame(results)

# Create Plot
sns.set_theme(style="whitegrid")
plt.figure(figsize=(10, 6))
palette = sns.color_palette("mako", 3)
ax = sns.barplot(x="Model", y="Score", hue="Metric", data=results_df, palette=palette)

# Styling
plt.title("Algorithm Performance: Accuracy, F1, & Precision", fontsize=16, weight="bold", pad=20)
plt.ylabel("Score (0.0 to 1.0)", fontsize=12)
plt.xlabel("Algorithm", fontsize=12)

# Zoom in on the variance since they are all 0.70+
plt.ylim(0.70, 0.81) 
plt.legend(loc='upper right', bbox_to_anchor=(1.15, 1.0))

# Add value labels on top of bars
for p in ax.patches:
    height = p.get_height()
    if height > 0:
        ax.annotate(f"{height:.3f}", 
                    (p.get_x() + p.get_width() / 2., height), 
                    ha='center', va='baseline', 
                    fontsize=10, xytext=(0, 5), 
                    textcoords='offset points')

os.makedirs("plots", exist_ok=True)
save_path = "plots/algorithm_metrics_comparison.png"
plt.tight_layout()
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"Graph saved to {save_path}")
