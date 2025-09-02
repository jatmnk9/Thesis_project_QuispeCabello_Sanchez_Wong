import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import os
from matplotlib.colors import to_hex

# Cargar datos
df_reviews = pd.read_excel("Resultados_Lexicon.xlsx")
df_lexicon = pd.read_excel("LEXICON/Lexicon.xlsx", sheet_name='lexiconv2_lematizado')

# Crear carpeta temporal
os.makedirs("graficos_tmp", exist_ok=True)

# Función mejorada para nubes de palabras por emoción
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
            plt.title(f"Nube de palabras: {emocion.capitalize()}")
            plt.savefig(f"graficos_tmp/{filename}")
            plt.close()
            print(f"✅ Nube generada para {emocion} - {len(frecuencias)} palabras únicas")
        else:
            print(f"⚠️ No se encontraron palabras para {emocion} en los reviews")
    except Exception as e:
        print(f"❌ Error procesando {emocion}: {str(e)}")

# Configuración de emociones y colores
emociones_config = {
    'Anger': {
        'color_map': 'Oranges',
        'color_header': '#FFA500'  # Naranja
    },
    'Joy': {
        'color_map': 'YlOrBr',
        'color_header': '#FFD700'  # Dorado
    },
    'Sadness': {
        'color_map': 'Blues',
        'color_header': '#1E90FF'  # Azul
    }
}

# Generar nubes para cada emoción
for emocion, config in emociones_config.items():
    generar_nube_emocional(df_reviews, df_lexicon, emocion, config['color_map'], f'nube_{emocion.lower()}_lexicon.png')

# HTML mejorado
html_content = """
<html>
<head>
    <title>Reporte de Emociones con Léxico</title>
    <style>
        body { 
            font-family: Arial, sans-serif; 
            margin: 0;
            padding: 20px;
            line-height: 1.6;
            color: #333;
            background-color: #f9f9f9;
        }
        h1 { 
            color: #2c3e50; 
            border-bottom: 2px solid #3498db;
            padding-bottom: 10px;
            margin-top: 0;
        }
        .grid { 
            display: grid; 
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr)); 
            gap: 25px;
            margin: 30px 0;
        }
        .emocion-card {
            background: white;
            border-radius: 8px;
            box-shadow: 0 3px 10px rgba(0,0,0,0.1);
            overflow: hidden;
            transition: transform 0.3s ease;
        }
        .emocion-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }
        .emocion-header {
            color: white;
            padding: 12px 15px;
            font-size: 1.2em;
            font-weight: bold;
        }
        .emocion-content {
            padding: 15px;
        }
        img { 
            width: 100%; 
            height: auto;
            border: 1px solid #eee;
            border-radius: 4px;
        }
        .footer {
            text-align: center;
            margin-top: 40px;
            color: #7f8c8d;
            font-size: 0.9em;
            padding: 15px;
            background-color: white;
            border-radius: 8px;
        }
        .intro {
            background-color: white;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 20px;
        }
    </style>
</head>
<body>
    <h1>🌦️ Análisis de Emociones en Reseñas</h1>
    <div class="intro">
        <p>Visualización de palabras asociadas a cada emoción según el léxico personalizado.</p>
    </div>
    
    <div class="grid">
"""

for emocion, config in emociones_config.items():
    html_content += f"""
        <div class="emocion-card">
            <div class="emocion-header" style="background-color: {config['color_header']};">
                {emocion}
            </div>
            <div class="emocion-content">
                <img src="graficos_tmp/nube_{emocion.lower()}_lexicon.png" alt="Nube de palabras para {emocion}">
            </div>
        </div>
    """

html_content += """
    </div>
    <div class="footer">
        Reporte generado automáticamente | Léxico: lexiconv2_lematizado
    </div>
</body>
</html>
"""

with open("reporte_emociones.html", "w", encoding="utf-8") as f:
    f.write(html_content)

print("✅ HTML final generado: reporte_emociones.html")