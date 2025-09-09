# blood-donation-need-predictor
# my first github project
import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet

# Step 1: Load the Dataset (Sample format)
# You can replace this with your real hospital/blood bank data
data = {
    'ds': pd.date_range(start='2022-01-01', periods=30, freq='W'),
    'y': [120, 130, 150, 145, 160, 170, 165, 180, 190, 200,
          210, 215, 220, 225, 230, 240, 245, 250, 260, 270,
          280, 300, 310, 320, 340, 350, 360, 370, 390, 400]  # Units of blood needed
}

df = pd.DataFrame(data)

# Step 2: Initialize and fit the Prophet model
model = Prophet()
model.fit(df)

# Step 3: Create future dataframe (predict next 12 weeks)
future = model.make_future_dataframe(periods=12, freq='W')

# Step 4: Predict future blood demand
forecast = model.predict(future)

# Step 5: Plot the forecast
model.plot(forecast)
plt.title("Blood Demand Forecast")
plt.xlabel("Date")
plt.ylabel("Units of Blood Needed")
plt.tight_layout()
plt.show()

# Optional: Plot forecast components
model.plot_components(forecast)
plt.tight_layout()
plt.show()

# Step 6: Show future predictions
predicted = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(12)
print("\n📈 Future Blood Demand Predictions (Next 12 Weeks):")
print(predicted)
