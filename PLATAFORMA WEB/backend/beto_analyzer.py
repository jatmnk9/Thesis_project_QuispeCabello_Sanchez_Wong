# backend/beto_analyzer.py
import pandas as pd
from transformers import pipeline
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import base64
from io import BytesIO
import re
import unicodedata

try:
    import spacy
    _spacy_available = True
    try:
        _nlp_es = spacy.load("es_core_news_sm")
    except Exception:
        _nlp_es = None
except Exception:
    _spacy_available = False
    _nlp_es = None

# Cargar stopwords de NLTK si están disponibles; si no, usar lista estática
try:
    from nltk.corpus import stopwords as _nltk_stopwords
    _STOPWORDS_NLTK = set(_nltk_stopwords.words('spanish'))
except Exception:
    _STOPWORDS_NLTK = None

# Stopwords en español (lista estática para evitar dependencias externas)
_SPANISH_STOPWORDS_STATIC = {
    "a","acá","ahí","al","algo","alguna","algunas","alguno","algunos","allá","allí","antes","aquel","aquella","aquellas","aquello","aquellos","aqui","aquí","arriba","así","atrás","aun","aún","cada","casi","como","con","contra","cual","cuales","cualquier","cualquiera","cualquieras","cuyo","cuya","cuyas","cuyos","de","debe","debemos","deben","debido","del","desde","donde","dos","el","él","ella","ellas","ello","ellos","en","entonces","entre","era","erais","éramos","eran","eres","es","esa","esas","ese","eso","esos","esta","estaba","estabais","estábamos","estaban","estado","estados","estáis","estamos","estan","están","estar","estará","estas","este","esto","estos","estoy","fin","fue","fueron","gran","ha","habéis","habíamos","habían","haber","habrá","habráis","habremos","habrían","he","hemos","hoy","la","las","le","les","lo","los","más","me","mi","mis","mismo","mismos","muy","nada","ni","no","nos","nosotras","nosotros","nuestra","nuestras","nuestro","nuestros","nunca","o","os","otra","otras","otro","otros","para","pero","poco","por","porque","primer","puede","pueden","qué","que","quien","quién","quienes","quiza","quizá","quizas","si","sí","siempre","sin","sobre","sois","solamente","solo","sólo","somos","son","soy","su","sus","suya","suyas","suyo","suyos","tal","tales","también","tampoco","tan","tanta","tantas","tanto","te","tenéis","tenemos","tener","tengo","ti","tiempo","toda","todas","todavía","todo","todos","tu","tus","tuya","tuyas","tuyo","tuyos","un","una","unas","uno","unos","usted","ustedes","va","vamos","van","vosotras","vosotros","voy","y","ya"
}

# Conjuntos usados en lexicon para un procesamiento justo
_MODIFICADORES = {'no', 'nunca', 'jamás', 'nada', 'nadie', 'ninguno', 'ni', 'poco', 'muy', 'tan', 'bastante', 'demasiado', 'otro', 'mucho'}
_VERBOS_AUXILIARES = {'ser', 'estar', 'haber'}

# Configuración inicial
tqdm.pandas()
analyzer = pipeline(
    "text-classification",
    model="finiteautomata/beto-sentiment-analysis",
    tokenizer="finiteautomata/beto-sentiment-analysis"
)

def _basic_clean(text):
    # Normaliza, elimina acentos y pasa a minúsculas (como lexicon)
    text = ''.join(c for c in unicodedata.normalize('NFD', str(text).lower()) if unicodedata.category(c) != 'Mn')
    # Limpieza de URLs, correos, menciones/hashtags y no-alfabéticos
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[@#]\w+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def _lemmatize_and_filter(text):
    # Usa spaCy si está disponible para lematizar y filtrar por is_alpha
    if _nlp_es is not None:
        doc = _nlp_es(text)
        # stopwords: usa NLTK si existe, sino lista estática
        sw = _STOPWORDS_NLTK if _STOPWORDS_NLTK is not None else _SPANISH_STOPWORDS_STATIC
        tokens = [
            t.lemma_
            for t in doc
            if t.is_alpha
            and ((t.lemma_ not in sw) or (t.lemma_ in _MODIFICADORES))
            and (t.lemma_ not in _VERBOS_AUXILIARES)
        ]
        return tokens
    # Fallback: sin spaCy, filtra con reglas básicas
    sw = _STOPWORDS_NLTK if _STOPWORDS_NLTK is not None else _SPANISH_STOPWORDS_STATIC
    tokens = [tok for tok in text.split() if tok.isalpha()]
    tokens = [tok for tok in tokens if (tok not in sw) or (tok in _MODIFICADORES)]
    tokens = [tok for tok in tokens if tok not in _VERBOS_AUXILIARES]
    return tokens

def preprocess_spanish(text):
    cleaned = _basic_clean(text)
    tokens = _lemmatize_and_filter(cleaned)
    return " ".join(tokens)

def analyze_with_beto(reviews_df):
    """
    Aplica el análisis de sentimiento con el modelo BETO a un DataFrame de reseñas.
    Args:
        reviews_df (pd.DataFrame): DataFrame con la columna 'review'.
    Returns:
        pd.DataFrame: DataFrame con la predicción de BETO.
    """
    if not isinstance(reviews_df, pd.DataFrame):
        reviews_df = pd.read_excel(reviews_df)
    
    def _clasificar_con_beto(texto):
        try:
            # Limitar a 512 tokens para evitar errores
            result = analyzer(str(texto)[:512])
            return result[0]['label'].lower()
        except:
            return 'neutro' # Manejo de errores para texto vacío o problemático

    reviews_df['review_clean'] = reviews_df['review'].astype(str).str.strip()
    reviews_df['review_preprocessed'] = reviews_df['review_clean'].apply(preprocess_spanish)
    print("🔍 Analizando reseñas con BETO...")
    reviews_df['prediccion_beto'] = reviews_df['review_preprocessed'].progress_apply(_clasificar_con_beto)
    
    # Mapeo de etiquetas
    label_map = {
        'pos': 'positivo',
        'neg': 'negativo',
        'neu': 'neutro'
    }
    reviews_df['prediccion_beto'] = reviews_df['prediccion_beto'].map(label_map).fillna(reviews_df['prediccion_beto'])
    
    return reviews_df[['review', 'review_clean', 'review_preprocessed', 'prediccion_beto']]

def generate_beto_plots(df_reviews):
    """
    Genera y devuelve los gráficos de análisis de BETO en formato Base64.
    Args:
        df_reviews (pd.DataFrame): DataFrame con resultados del análisis.
    Returns:
        dict: Diccionario con nombres de gráficos y sus datos en Base64.
    """
    plots = {}
    
    # 1. Gráfico de conteo por polaridad
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df_reviews, x='prediccion_beto', hue='prediccion_beto', palette='Set3', legend=False)
    plt.title("Distribución de Polaridades (BETO)")
    plt.xlabel("Polaridad")
    plt.ylabel("Cantidad de Comentarios")
    plt.tight_layout()
    buf = BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    plots['polaridad_count_beto'] = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    
    # 2. Nube de palabras (general)
    texto_completo = " ".join(review for review in df_reviews.get('review_preprocessed', df_reviews['review_clean']).dropna())
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(texto_completo)
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title("Nube de Palabras General (BETO)")
    buf = BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    plots['nube_palabras_beto'] = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    
    return plots