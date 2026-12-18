import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# 1. Load the housing dataset
df = pd.read_excel('housing.xlsx')


# 2. Define Features (X) and Target (y)
X = df[['median_income']]
y = df['median_house_value']


# 3. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# 4. Explicit Feature Scaling (Crucial for consistent inference)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)


# 5. Train the Linear Regression model
model = LinearRegression()
model.fit(X_train_scaled, y_train)


# 6. Package model and scaler into a single artifact dictionary and save via joblib
artifact = {'model': model, 'scaler': scaler}


joblib.dump(artifact, 'housing_model_artifact.pkl')
print('Model and Scaler successfully trained and saved as housing_model_artifact.pkl!')


