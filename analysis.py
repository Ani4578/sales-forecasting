
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
import os

os.makedirs("visuals", exist_ok=True)

df = pd.read_csv("data/monthly_sales.csv", parse_dates=["date"])
df = df.set_index("date").asfreq("MS")

plt.figure(figsize=(10,4))
plt.plot(df.index, df['sales'], marker='o', linewidth=1)
plt.title("Monthly Sales (Synthetic)")
plt.ylabel("Sales")
plt.xlabel("Date")
plt.tight_layout()
plt.savefig("visuals/sales_timeseries.png")
plt.close()

decomp = seasonal_decompose(df['sales'], model='additive', period=12)
decomp.plot().suptitle("Seasonal Decompose", fontsize=12)
plt.savefig("visuals/decompose.png")
plt.close()

train = df.iloc[:-6]
test = df.iloc[-6:]

model = ARIMA(train['sales'], order=(1,1,1), seasonal_order=(1,1,1,12))
res = model.fit()
print(res.summary())

forecast = res.get_forecast(steps=12)
fc_index = pd.date_range(start=test.index[0], periods=12, freq='MS')
fc = forecast.predicted_mean
ci = forecast.conf_int()
fc_df = pd.DataFrame({"forecast": fc.values}, index=fc_index)
fc_df.to_csv("visuals/forecast_values.csv")

plt.figure(figsize=(10,5))
plt.plot(train.index, train['sales'], label="Train")
plt.plot(test.index, test['sales'], label="Test", marker='o')
plt.plot(fc_df.index, fc_df['forecast'], label="Forecast", marker='o')
plt.legend()
plt.title("Train / Test / Forecast")
plt.tight_layout()
plt.savefig("visuals/forecast_plot.png")
plt.close()

print("\\nForecast saved to visuals/forecast_values.csv")
