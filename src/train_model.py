import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import joblib

print("Step 1: Loading dataset...")
data = pd.read_csv("data/house_data.csv")

X = data[['area','bedrooms','bathrooms','age']]
y = data['price']

print("Step 2: Splitting dataset...")
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

print("Step 3: Training model...")
model = LinearRegression()
model.fit(X_train,y_train)

print("Step 4: Testing model...")
pred = model.predict(X_test)

mae = mean_absolute_error(y_test,pred)
print("Model MAE:", mae)

print("Step 5: Saving model...")
joblib.dump(model,"models/house_price_model.pkl")

print("Model saved successfully!")