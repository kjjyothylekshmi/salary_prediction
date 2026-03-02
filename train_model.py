import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# Sample dataset
data = {
    "YearsExperience": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Salary": [30000, 35000, 40000, 50000, 60000, 65000, 70000, 80000, 90000, 100000]
}

df = pd.DataFrame(data)

X = df[["YearsExperience"]]
y = df["Salary"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
joblib.dump(model, "salary_model.pkl")

print("Model trained and saved successfully!")