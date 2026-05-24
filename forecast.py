import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(42)
days = np.arange(30)
y = 50 + 0.8 * days + 10 * np.sin(2 * np.pi * days / 7) + rng.normal(0, 3, 30)


def features(d: np.ndarray) -> np.ndarray:
    return np.column_stack([d, np.sin(2 * np.pi * d / 7), np.cos(2 * np.pi * d / 7)])


model = LinearRegression().fit(features(days), y)
future = np.arange(30, 35)
forecast = model.predict(features(future))

print("Прогноз на 5 дней:", np.round(forecast, 1))

plt.figure(figsize=(10, 5))
plt.plot(days, y, "o-", label="История")
plt.plot(future, forecast, "ro--", label="Прогноз")
plt.xlabel("День")
plt.ylabel("Количество")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("forecast.png", dpi=100, bbox_inches="tight")
plt.show()
