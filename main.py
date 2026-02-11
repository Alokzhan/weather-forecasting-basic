import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("weather_data.csv")

print("Dataset Preview:")
print(data.head())

# Features and Target
X = data[['humidity', 'pressure', 'wind_speed']]
y = data['temperature']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("\nModel Performance:")
print("R2 Score:", r2_score(y_test, y_pred))
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))

# Plot graph
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Temperature")
plt.ylabel("Predicted Temperature")
plt.title("Actual vs Predicted Temperature")
plt.show()

# Custom prediction
print("\nEnter weather details:")

humidity = float(input("Humidity (%): "))
pressure = float(input("Pressure (hPa): "))
wind_speed = float(input("Wind Speed (km/h): "))

prediction = model.predict([[humidity, pressure, wind_speed]])

print(f"\nPredicted Temperature: {prediction[0]:.2f} °C")
