import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import joblib

# Load the Kaggle PHL dataset
# (Ensure your downloaded CSV file matches this exact filename)
df = pd.read_csv("data/raw/phl_exoplanet_catalog.csv")

# Select core physical predictors (avoid using direct habitability flags as features)
features = [
    'P_RADIUS',      # Planet Radius (Earth radii)
    'P_MASS',        # Planet Mass (Earth masses)
    'P_DISTANCE',    # Distance from host star (AU)
    'S_TEMPERATURE'  # Host Star Effective Temperature (Kelvin)
]

# Clean missing values from our specific columns
df_clean = df[features + ['P_ESI']].dropna()

X = df_clean[features]
y = df_clean['P_ESI']

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features (Critical for consistent deployment)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Train the Regression Model
model = RandomForestRegressor(n_estimators=150, random_state=42)
model.fit(X_train_scaled, y_train)

# Print accuracy metrics to ensure model quality
train_score = model.score(X_train_scaled, y_train)
print(f"Model trained successfully! R² Training Score: {train_score:.4f}")

# Export the files for your Streamlit UI
joblib.dump(model, 'exoplanet_model.pkl')
joblib.dump(scaler, 'exoplanet_scaler.pkl')
print("Saved: 'exoplanet_model.pkl' and 'exoplanet_scaler.pkl'")
