import pandas as pd
from sklearn.metrics import classification_report, accuracy_score

# Cargar el archivo
archivo = "reviews_analisis_contextual.xlsx"
df = pd.read_excel(archivo, sheet_name="Hoja2")  # Sheet1 es el índice 0 por defecto

# Limpiar y normalizar columnas
df['etiqueta'] = df['etiqueta'].astype(str).str.strip().str.lower()
df['etiqueta_real'] = df['etiqueta_real'].astype(str).str.strip().str.lower()

# Verificar si las columnas existen
if 'etiqueta' not in df.columns or 'etiqueta_real' not in df.columns:
    raise ValueError("El archivo debe contener las columnas 'etiqueta' y 'etiqueta_real'.")

# Comparación
y_pred = df['etiqueta']
y_true = df['etiqueta_real']

# Resultados
accuracy = accuracy_score(y_true, y_pred) * 100
print(f"\n🔍 Resultados de comparación de etiquetas:")
print(f"Accuracy: {accuracy:.2f}%")
print(f"Aciertos: {(y_pred == y_true).sum()} de {len(df)}")

# Reporte completo
print("\n📊 Classification Report:")
print(classification_report(y_true, y_pred, zero_division=0))
