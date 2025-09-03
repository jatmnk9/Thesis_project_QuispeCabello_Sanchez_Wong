import pandas as pd
import re
import unicodedata
import spacy
from tqdm import tqdm
from nltk.corpus import stopwords
import nltk
import numpy as np

# Preparación
tqdm.pandas()
nltk.download('stopwords')
stopwords_es = set(stopwords.words('spanish'))

# Cargar modelo SpaCy
nlp = spacy.load("es_core_news_sm")

# Modificadores y verbos auxiliares
modificadores = {'no', 'nunca', 'jamás', 'nada', 'nadie', 'ninguno', 'ni', 'poco', 'muy', 'tan', 'bastante', 'demasiado', 'otro', 'mucho'}
verbos_auxiliares = {'ser', 'estar', 'haber'}

# Función para quitar tildes
def quitar_tildes(texto):
    return ''.join(c for c in unicodedata.normalize('NFD', texto) if unicodedata.category(c) != 'Mn')

# Función de limpieza y lematización
def limpiar_texto(texto):
    texto = quitar_tildes(str(texto).lower())
    doc = nlp(texto)
    tokens = [
        token.lemma_ 
        for token in doc 
        if token.is_alpha and (token.lemma_ not in stopwords_es or token.lemma_ in modificadores)
        and token.lemma_ not in verbos_auxiliares
    ]
    return ' '.join(tokens)

# Cargar datos
print("Cargando datos...")
df_reviews = pd.read_excel("MODELADO/merged.xlsx", sheet_name="Sheet1")
df_lexicon = pd.read_excel("LEXICON/Lexicon.xlsx", sheet_name="lexiconv2_lematizado")

# Asegurar que las columnas existan
if 'reseña' not in df_reviews.columns:
    raise ValueError("El archivo Excel debe contener una columna llamada 'reseña'.")

# Preprocesar léxico y reseñas
print("Procesando reseñas...")
df_reviews['reseña_limpia'] = df_reviews['reseña'].progress_apply(limpiar_texto)
df_lexicon['Text'] = df_lexicon['Text'].astype(str).str.lower()
df_lexicon['pattern'] = df_lexicon['Text'].apply(lambda x: re.escape(x) if ' ' in x else r'\b' + re.escape(x) + r'\b')
lexicon_entries = df_lexicon.to_dict(orient='records')

def analyze_sentiment_advanced(text):
    doc = nlp(text)
    words = [token.text for token in doc if not token.is_punct]
    total_words = len(words)
    
    if total_words == 0:
        return pd.Series([0, 0, 0])
    
    anger_score = 0
    joy_score = 0
    sadness_score = 0
    
    for entry in lexicon_entries:
        phrase = entry['Text'].lower()
        pattern = re.escape(phrase)
        regex_pattern = r'\b' + pattern + r'\b'
        matches = len(re.findall(regex_pattern, text.lower()))
        
        anger_score += matches * entry.get('Anger', 0)
        joy_score += matches * entry.get('Joy', 0)
        sadness_score += matches * entry.get('Sadness', 0)
    
    anger_norm = (anger_score / total_words) * 100
    joy_norm = (joy_score / total_words) * 100
    sadness_norm = (sadness_score / total_words) * 100
    
    return pd.Series([anger_norm, joy_norm, sadness_norm])

# Aplicar análisis avanzado
print("Analizando el sentimiento...")
df_reviews[['anger', 'joy', 'sadness']] = df_reviews['reseña_limpia'].progress_apply(analyze_sentiment_advanced)

# Clasificación basada en emociones del léxico
def clasificar_por_emociones(row):
    joy = row['joy']
    neg = row['anger'] + row['sadness']
    
    if joy > neg:
        return 'positivo'
    elif neg > joy:
        return 'negativo'
    else:
        return 'neutro'

# Aplicar clasificación por emociones
df_reviews['prediccion_lexicon'] = df_reviews.apply(clasificar_por_emociones, axis=1)

# Guardar resultados en el nuevo archivo
output_columns = ['usuario', 'reseña', 'reseña_limpia', 'anger', 'joy', 'sadness', 'prediccion_lexicon']
output_path = "RESULTADOS/VerificacionNegativaTOTAL.xlsx"

print(f"\n✅ Análisis por léxico completado. Guardando resultados en '{output_path}'")
df_reviews[output_columns].to_excel(output_path, index=False)

print("\n¡Proceso finalizado!")