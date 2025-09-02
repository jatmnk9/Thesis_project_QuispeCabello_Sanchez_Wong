import pandas as pd
import re
import unicodedata
import spacy
from tqdm import tqdm

# Configuración inicial
tqdm.pandas()
nlp = spacy.load("es_core_news_sm")

# Cargar léxico NRC
df_nrc = pd.read_excel("MODELADO/nrc.xlsx", sheet_name="nrc")
df_nrc['Text'] = df_nrc['Text'].astype(str).str.lower()

# Preprocesamiento básico
def limpiar_texto(texto):
    texto = ''.join(c for c in unicodedata.normalize('NFD', str(texto).lower()))
    doc = nlp(texto)
    return ' '.join([token.lemma_ for token in doc if token.is_alpha])

# Función de análisis con NRC puro
def analizar_sentimiento_nrc(texto):
    texto_limpio = limpiar_texto(texto)
    positivo = 0
    negativo = 0
    
    # Buscar coincidencias directas
    for _, row in df_nrc.iterrows():
        termino = row['Text']
        if re.search(r'\b' + re.escape(termino) + r'\b', texto_limpio):
            positivo += row['Positive']
            negativo += row['Negative']
    
    # Reglas de decisión (sin ML)
    if positivo > negativo * 1.5:  # Umbral ajustable
        return 'positivo'
    elif negativo > positivo * 1.5:
        return 'negativo'
    else:
        return 'neutro'

# Aplicar a las reseñas
df_reviews = pd.read_excel("MODELADO/reviews_test.xlsx")
df_reviews['prediccion_nrc'] = df_reviews['review'].progress_apply(analizar_sentimiento_nrc)

# Evaluación (si hay etiquetas reales)
if 'etiqueta' in df_reviews.columns:
    from sklearn.metrics import classification_report
    print("\n📊 Resultados del NRC Lexicon:")
    print(classification_report(
        df_reviews['etiqueta'].str.lower(),
        df_reviews['prediccion_nrc'],
        target_names=['negativo', 'neutro', 'positivo']
    ))

# Guardar resultados
df_reviews[['review', 'prediccion_nrc']].to_excel("resultados_nrc_puro.xlsx", index=False)