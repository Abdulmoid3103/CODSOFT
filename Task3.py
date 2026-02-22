import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


df = pd.read_csv(r"C:\Users\HP\OneDrive\Desktop\Internship\Data\IRIS.csv")

print("First 5 rows of dataset:")
print(df.head())


df.columns = df.columns.str.strip().str.lower()


le = LabelEncoder()
df['species'] = le.fit_transform(df['species'])


X = df[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']]
y = df['species']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


print("\nModel Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))


new_flower = np.array([[5.1, 3.5, 1.4, 0.2]])
prediction = model.predict(new_flower)

species_name = le.inverse_transform(prediction)
print("\nPredicted Species:", species_name[0])
