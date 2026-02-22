import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


df = pd.read_csv(
    r"C:\Users\HP\OneDrive\Desktop\Internship\Data\IMDb Movies India.csv",
    encoding="latin-1"
)

print("First 5 rows:")
print(df.head())


df.columns = df.columns.str.strip()


df = df[['Genre', 'Director', 'Actor 1', 'Rating']]

df['Rating'] = pd.to_numeric(df['Rating'], errors='coerce')

df = df.dropna()


X = df[['Genre', 'Director', 'Actor 1']]
y = df['Rating']


categorical_features = ['Genre', 'Director', 'Actor 1']

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ]
)


model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model.fit(X_train, y_train)


y_pred = model.predict(X_test)


print("\nModel Performance:")
print("MAE :", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R² Score:", r2_score(y_test, y_pred))


new_movie = pd.DataFrame({
    'Genre': ['Drama'],
    'Director': ['Sanjay Leela Bhansali'],
    'Actor 1': ['Ranveer Singh']
})

predicted_rating = model.predict(new_movie)
print("\nPredicted Movie Rating:", round(predicted_rating[0], 2))
