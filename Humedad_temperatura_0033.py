## Keyla Paola NC = 0033 | Fecha 27/nov/2026
# =====================================================
# EJEMPLO 1: Predicción de TEMPERATURA a partir de HUMEDAD
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================

# 1️⃣ IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2️⃣ CREAR LOS DATOS (simulamos 20 mediciones)
# Humedad relativa en porcentaje (entre 30% y 90%)
np.random.seed(42)  # Para que los resultados sean siempre iguales
humedad = np.random.uniform(30, 90, 20)

# Temperaturas generadas con una fórmula + ruido realista
# Fórmula base (relación inversa): temp ≈ 35 - 0.3*(humedad - 30)
temperaturas = 35 - 0.3 * (humedad - 30) + np.random.normal(0, 1.5, 20)

# Crear tabla (DataFrame)
datos = pd.DataFrame({
    'Humedad_pct': humedad,
    'Temperatura_C': temperaturas
})

print("📊 Primeros 5 datos:")
print(datos.head())

# 3️⃣ SEPARAR EN "ENTRENAMIENTO" Y "PRUEBA"
# X = entrada (humedad), y = salida (temperatura)
X = datos[['Humedad_pct']]   # debe ser matriz (con doble corchete)
y = datos['Temperatura_C']   # vector

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# test_size=0.2 → 80% para entrenar, 20% para probar

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)   # ¡Aquí el modelo "aprende"!

# 5️⃣ HACER PREDICCIONES
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR EL MODELO
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 Error cuadrático medio (MSE): {mse:.2f}")
print(f"📈 R² (qué tan bien ajusta, 1 es perfecto): {r2:.3f}")
print(f"📐 Fórmula aprendida: Temperatura = {modelo.intercept_:.2f} + ({modelo.coef_[0]:.2f}) * Humedad")

# 7️⃣ PREDECIR UN CASO NUEVO
nueva_humedad = np.array([[65.0]])  # medición con 65% de humedad
temp_predicha = modelo.predict(nueva_humedad)
print(f"\n🌡️ Para una humedad del 65%, la temperatura predicha es: {temp_predicha[0]:.2f} °C")

# 8️⃣ VISUALIZAR RESULTADOS
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Puntos de entrenamiento (azul) y prueba (rojo)
sns.scatterplot(x=X_train['Humedad_pct'], y=y_train,
                color='blue', s=80, label='Entrenamiento')
sns.scatterplot(x=X_test['Humedad_pct'], y=y_test,
                color='red', s=80, label='Prueba', marker='X')

# Línea de regresión
x_linea = np.linspace(30, 90, 100).reshape(-1, 1)
y_linea = modelo.predict(x_linea)
plt.plot(x_linea, y_linea, color='green', linewidth=2, label='Línea del modelo')

# Punto de la predicción nueva
plt.scatter(65.0, temp_predicha, color='orange',
            s=150, marker='*', zorder=5, label='Nueva predicción')

plt.title('🌡️ Predicción de Temperatura a partir de Humedad 0033', fontsize=14, fontweight='bold')
plt.xlabel('Humedad (%)')
plt.ylabel('Temperatura (°C)')
plt.legend()
plt.tight_layout()
plt.show()

# =====================================================
# EJEMPLO 2: Predicción de HUMEDAD a partir de DÍAS
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================

# 1️⃣ IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2️⃣ CREAR LOS DATOS (30 días de medición)
np.random.seed(7)
dias = np.arange(1, 31).reshape(-1, 1)  # días 1 a 30

# Humedad base: empieza en 45% y sube ~0.8% por día + ruido realista
humedades = 45 + 0.8 * dias.flatten() + np.random.normal(0, 2.5, 30)
humedades = np.clip(humedades, 0, 100)  # Evita valores fuera del rango 0% - 100%

datos = pd.DataFrame({
    'Dia': dias.flatten(),
    'Humedad_pct': humedades
})

print("📊 Primeros 5 días registrados:")
print(datos.head())

# 3️⃣ SEPARAR ENTRENAMIENTO Y PRUEBA
X = datos[['Dia']]
y = datos['Humedad_pct']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=7
)

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 5️⃣ PREDECIR
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 MSE: {mse:.2f}")
print(f"📈 R²: {r2:.3f}")
print(f"📐 Fórmula: Humedad = {modelo.intercept_:.2f} + {modelo.coef_[0]:.3f} * Día")

# 7️⃣ PREDECIR DÍAS FUTUROS (31 al 40)
dias_futuros = np.arange(31, 41).reshape(-1, 1)
humedades_futuras = modelo.predict(dias_futuros)

print("\n🔮 Predicción de humedad para los próximos 10 días:")
for d, h in zip(dias_futuros.flatten(), humedades_futuras):
    print(f"   Día {d:2d} → {h:.2f} %")

# 8️⃣ VISUALIZAR
plt.figure(figsize=(11, 6))
sns.set_theme(style="whitegrid")

# Datos históricos
sns.scatterplot(x=X_train['Dia'], y=y_train,
                color='dodgerblue', s=80, label='Entrenamiento')
sns.scatterplot(x=X_test['Dia'], y=y_test,
                color='crimson', s=100, marker='X', label='Prueba')

# Línea de tendencia histórica
x_linea = np.arange(1, 31).reshape(-1, 1)
y_linea = modelo.predict(x_linea)
plt.plot(x_linea, y_linea, color='green', linewidth=2, label='Modelo (histórico)')

# Predicción futura (zona punteada)
plt.plot(dias_futuros, humedades_futuras, color='purple',
         linewidth=2, linestyle='--', marker='o', label='Predicción futura')

plt.title('💧 Predicción de Humedad a partir de los Días 0033', fontsize=14, fontweight='bold')
plt.xlabel('Día')
plt.ylabel('Humedad (%)')
plt.legend()
plt.tight_layout()
plt.show()

print("Keyla Paola NC = 0033 | Fecha 27/nov/2026")