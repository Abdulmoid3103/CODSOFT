import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


df = pd.read_csv(r"C:\Users\HP\OneDrive\Desktop\Internship\Data\Titanic-Dataset.csv")

print("First 5 rows of dataset:")
print(df.head())


df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df['Fare'] = df['Fare'].fillna(df['Fare'].median())


le = LabelEncoder()

df['Sex'] = le.fit_transform(df['Sex'])        # male=1, female=0
df['Embarked'] = le.fit_transform(df['Embarked'])


X = df[['Pclass', 'Sex', 'Age', 'Fare', 'Embarked']]
y = df['Survived']


print("\nMissing values in features:")
print(X.isna().sum())


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


print("\nModel Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


new_passenger = np.array([[3, 0, 22, 7.25, 2]])
prediction = model.predict(new_passenger)

print("\nNew Passenger Prediction:")
print("Survived" if prediction[0] == 1 else "Did not survive")
