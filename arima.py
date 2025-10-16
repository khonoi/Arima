# --- 1. Import thư viện ---
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

# --- 2. Đọc dữ liệu ---
df = pd.read_csv("transactions.csv")

# --- 3. Kiểm tra dữ liệu ---
print("Dữ liệu ban đầu:")
print(df.head())

# Nếu cột date chưa ở dạng datetime → chuyển đổi
df["date"] = pd.to_datetime(df["date"])

# --- 4. Gộp dữ liệu theo tháng ---
# Dùng "M" thay bằng "ME" (MonthEnd) để tránh cảnh báo tương lai
monthly = df.resample("ME", on="date")["transactions"].sum()

# # Bỏ tháng cuối nếu dữ liệu chưa đầy đủ
# monthly = monthly.iloc[:-1]

print("\n5 dòng cuối cùng của dữ liệu tháng:")
print(monthly.tail())

# --- 5. Kiểm định tính dừng ---
result = adfuller(monthly)
print("\nADF Statistic:", result[0])
print("p-value:", result[1])
if result[1] < 0.05:
    print("✅ Chuỗi dừng")
else:
    print("⚠️ Chuỗi không dừng, mô hình sẽ tự sai phân")

# --- 6. Chia train/test ---
train = monthly.iloc[:-6]
test = monthly.iloc[-6:]

# --- 7. Huấn luyện mô hình SARIMA ---
model = SARIMAX(train,
                order=(1,1,1),
                seasonal_order=(1,1,1,12),
                enforce_stationarity=False,
                enforce_invertibility=False)
model_fit = model.fit(disp=False)

# --- 8. Dự báo 6 tháng tới ---
forecast = model_fit.get_forecast(steps=6)
forecast_mean = forecast.predicted_mean
forecast_ci = forecast.conf_int()

# --- 9. Vẽ biểu đồ ---
plt.figure(figsize=(12,6))
plt.plot(monthly.index, monthly / 1e6, color="black", label="Thực tế")
plt.plot(forecast_mean.index, forecast_mean / 1e6, color="blue", label="Dự báo")
plt.fill_between(forecast_mean.index,
                 forecast_ci.iloc[:,0] / 1e6,
                 forecast_ci.iloc[:,1] / 1e6,
                 color="blue", alpha=0.2)
plt.title("Dự báo số giao dịch hàng tháng (toàn hệ thống)")
plt.xlabel("Thời gian (tháng)")
plt.ylabel("Tổng giao dịch (triệu lượt/tháng)")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# --- 10. In kết quả dự báo ---
print("\n🔹 Dự báo 6 tháng tới")
print(forecast_mean.round(0).astype(int))
