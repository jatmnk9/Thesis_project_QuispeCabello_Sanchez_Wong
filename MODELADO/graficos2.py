import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import os
import plotly.express as px
from matplotlib.colors import to_hex

# Cargar datos
df_reviews = pd.read_excel("RESULTADOS/Resultados_Lexicon.xlsx")
df_lexicon = pd.read_excel("LEXICON/Lexicon.xlsx", sheet_name='lexiconv2_lematizado')

# Crear carpeta temporal
os.makedirs("graficos_tmp", exist_ok=True)

# =============================================
# 1. Gráfico de conteo por polaridad
# =============================================
plt.figure(figsize=(8, 5))
sns.countplot(data=df_reviews, x='prediccion_lexicon', hue='prediccion_lexicon', 
              palette='Set2', legend=False)
plt.title("Distribución de Polaridades en los Comentarios")
plt.xlabel("Polaridad")
plt.ylabel("Cantidad de Comentarios")
plt.tight_layout()
plt.savefig("graficos_tmp/polaridad_count.png", dpi=300, bbox_inches='tight')
plt.close()

# =============================================
# 2. Gráfico circular (pie chart)
# =============================================
conteo = df_reviews['prediccion_lexicon'].value_counts()
fig_pie = px.pie(values=conteo.values, 
                 names=conteo.index, 
                 title='Proporción de Comentarios por Polaridad',
                 color_discrete_sequence=px.colors.qualitative.Set2)
fig_pie.write_image("graficos_tmp/polaridad_pie.png")

# =============================================
# 3. Promedio de emociones por polaridad
# =============================================
plt.figure(figsize=(10, 6))
sns.barplot(data=df_reviews, x='prediccion_lexicon', y='anger', color='tomato', label='Anger', alpha=0.7)
sns.barplot(data=df_reviews, x='prediccion_lexicon', y='joy', color='gold', label='Joy', alpha=0.7)
sns.barplot(data=df_reviews, x='prediccion_lexicon', y='sadness', color='skyblue', label='Sadness', alpha=0.7)
plt.title("Promedio de Intensidad Emocional por Polaridad")
plt.xlabel("Polaridad")
plt.ylabel("Intensidad Promedio")
plt.legend(title="Emociones")
plt.tight_layout()
plt.savefig("graficos_tmp/promedio_emociones.png", dpi=300, bbox_inches='tight')
plt.close()

# =============================================
# 4. Correlación entre emociones
# =============================================
plt.figure(figsize=(8, 6))
sns.heatmap(df_reviews[['anger', 'joy', 'sadness']].corr(), 
            annot=True, 
            cmap='coolwarm', 
            vmin=-1, vmax=1,
            fmt=".2f",
            linewidths=.5)
plt.title("Correlación entre Emociones")
plt.tight_layout()
plt.savefig("graficos_tmp/correlacion_emociones.png", dpi=300, bbox_inches='tight')
plt.close()

# =============================================
# 5. Nubes de palabras por emoción (versión mejorada con léxico)
# =============================================
def generar_nube_emocional(df_reviews, df_lexicon, emocion, color_map, filename):
    try:
        # Convertir la columna de emoción a string y limpiar
        df_lexicon[emocion] = df_lexicon[emocion].astype(str).str.strip()
        
        # Obtener palabras relevantes para la emoción
        palabras_emocion = df_lexicon[df_lexicon[emocion] == '1']['Text'].astype(str).str.lower().tolist()
        
        # Filtrar y contar palabras en reviews
        frecuencias = {}
        for review in df_reviews['review_clean'].dropna().astype(str):
            palabras = review.lower().split()
            for palabra in palabras:
                if palabra in palabras_emocion:
                    frecuencias[palabra] = frecuencias.get(palabra, 0) + 1
        
        # Generar WordCloud solo si hay palabras
        if frecuencias:
            wordcloud = WordCloud(width=800, height=400, 
                                background_color='white', 
                                colormap=color_map,
                                max_words=100).generate_from_frequencies(frecuencias)
            plt.figure(figsize=(10, 5))
            plt.imshow(wordcloud, interpolation='bilinear')
            plt.axis('off')
            plt.title(f"Palabras Clave para {emocion.capitalize()}")
            plt.savefig(f"graficos_tmp/{filename}", dpi=300, bbox_inches='tight')
            plt.close()
            print(f"✅ Nube generada para {emocion} - {len(frecuencias)} palabras únicas")
        else:
            print(f"⚠️ No se encontraron palabras para {emocion} en los reviews")
    except Exception as e:
        print(f"❌ Error procesando {emocion}: {str(e)}")

# Configuración de emociones
emociones_config = {
    'Anger': {
        'color_map': 'Oranges',
        'color_header': '#FFA500'
    },
    'Joy': {
        'color_map': 'YlOrBr',
        'color_header': '#FFD700'
    },
    'Sadness': {
        'color_map': 'Blues',
        'color_header': '#1E90FF'
    }
}

# Generar nubes para cada emoción
for emocion, config in emociones_config.items():
    generar_nube_emocional(df_reviews, df_lexicon, emocion, config['color_map'], f'nube_{emocion.lower()}_lexicon.png')

# =============================================
# Generación del HTML completo
# =============================================
html_content = """
<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Análisis Completo de Sentimientos</title>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            line-height: 1.6;
            color: #333;
            background-color: #f5f7fa;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
        }
        header {
            background-color: #2c3e50;
            color: white;
            padding: 20px;
            border-radius: 8px;
            margin-bottom: 30px;
            text-align: center;
        }
        h1 {
            margin: 0;
            font-size: 2.2em;
        }
        h2 {
            color: #2c3e50;
            border-bottom: 2px solid #3498db;
            padding-bottom: 8px;
            margin-top: 40px;
        }
        .grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(500px, 1fr));
            gap: 30px;
            margin: 30px 0;
        }
        .chart-container {
            background: white;
            border-radius: 8px;
            box-shadow: 0 3px 10px rgba(0,0,0,0.1);
            padding: 20px;
            transition: transform 0.3s ease;
        }
        .chart-container:hover {
            transform: translateY(-5px);
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }
        .chart-title {
            color: #3498db;
            margin-top: 0;
            font-size: 1.3em;
        }
        img {
            width: 100%;
            height: auto;
            border-radius: 4px;
        }
        .two-columns {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 30px;
        }
        .emocion-card {
            background: white;
            border-radius: 8px;
            box-shadow: 0 3px 10px rgba(0,0,0,0.1);
            overflow: hidden;
        }
        .emocion-header {
            color: white;
            padding: 12px 15px;
            font-size: 1.2em;
            font-weight: bold;
        }
        footer {
            text-align: center;
            margin-top: 50px;
            padding: 20px;
            color: #7f8c8d;
            font-size: 0.9em;
            background-color: white;
            border-radius: 8px;
        }
        @media (max-width: 768px) {
            .grid, .two-columns {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>📊 Análisis Completo de Sentimientos</h1>
            <p>Visualización integrada de polaridad y emociones en comentarios</p>
        </header>

        <section>
            <h2>📌 Distribución General</h2>
            <div class="two-columns">
                <div class="chart-container">
                    <h3 class="chart-title">Distribución de Polaridades</h3>
                    <img src="graficos_tmp/polaridad_count.png" alt="Distribución de polaridades">
                </div>
                <div class="chart-container">
                    <h3 class="chart-title">Proporción de Polaridades</h3>
                    <img src="graficos_tmp/polaridad_pie.png" alt="Gráfico circular de polaridades">
                </div>
            </div>
        </section>

        <section>
            <h2>📈 Análisis Emocional</h2>
            <div class="chart-container">
                <h3 class="chart-title">Promedio de Emociones por Polaridad</h3>
                <img src="graficos_tmp/promedio_emociones.png" alt="Promedio de emociones por polaridad">
            </div>
            
            <div class="chart-container">
                <h3 class="chart-title">Correlación entre Emociones</h3>
                <img src="graficos_tmp/correlacion_emociones.png" alt="Correlación entre emociones">
            </div>
        </section>

        <section>
            <h2>🔍 Nubes de Palabras por Emoción</h2>
            <div class="grid">
"""

for emocion, config in emociones_config.items():
    html_content += f"""
                <div class="emocion-card">
                    <div class="emocion-header" style="background-color: {config['color_header']}">
                        {emocion}
                    </div>
                    <div class="chart-container">
                        <img src="graficos_tmp/nube_{emocion.lower()}_lexicon.png" alt="Nube de palabras para {emocion}">
                    </div>
                </div>
    """

html_content += """
            </div>
        </section>

        <footer>
            Reporte generado automáticamente | Análisis de sentimientos con léxico personalizado
        </footer>
    </div>
</body>
</html>
"""

with open("reporte_completo.html", "w", encoding="utf-8") as f:
    f.write(html_content)

print("✅ HTML completo generado: reporte_completo.html")