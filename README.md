# Análisis de Sentimientos en Reseñas de Clientes del Sector Asegurador Peruano mediante Técnicas de Procesamiento de Lenguaje Natural

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/Frontend-React%20%2B%20Vite-61DAFB.svg)](https://react.dev/)
[![Model](https://img.shields.io/badge/NLP%20Model-BETO%20(Spanish%20BERT)-orange.svg)](https://huggingface.co/finiteautomata/beto-sentiment-analysis)

---

## 📖 Descripción General

Este repositorio alberga el código fuente, la metodología, los experimentos de modelado y la plataforma web asociados a la investigación de tesis desarrollada en la **Universidad Nacional Mayor de San Marcos (UNMSM)**.

El objetivo central de la investigación es diseñar, implementar y evaluar un sistema integral de **Análisis de Sentimientos y Minería de Opiniones** aplicado al sector asegurador peruano (evaluando entidades como Mapfre, Rímac Seguros, Pacífico Seguros e Interseguro). La investigación contrasta enfoques basados en léxicos adaptados al dominio asegurador frente a modelos del estado del arte basados en Transformadores (específicamente **BETO**, una arquitectura BERT preentrenada en español), complementándolo con una plataforma web interactiva para la extracción y visualización analítica de resultados.

---

## 🏛️ Autores e Información Académica

- **Jose Alessandro Quispe Cabello** — *Universidad Nacional Mayor de San Marcos* ([jose.quispe35@unmsm.edu.pe](mailto:jose.quispe35@unmsm.edu.pe))
- **Jatziry Fernanda Sanchez Wong** — *Universidad Nacional Mayor de San Marcos* ([jatzirywong9@gmail.com](mailto:jatzirywong9@gmail.com))

---

## 🗂️ Estructura del Repositorio

```text
├── BIBLIOGRAFIA/                 # Documentos de referencia, antecedentes y papers de soporte
├── CREACION DEL DATASET/         # Scripts de web scraping (Selenium / BeautifulSoup para Google Maps)
├── ESTADO DEL ARTE/              # Ecuaciones de búsqueda bibliográfica y análisis bibliométrico
├── FIGURAS/                      # Gráficos, esquemas y diagramas metodológicos
├── INTRODUCCION/                 # Material introductorio y datos contextuales de penetración digital
├── MARCO TEORICO/                # Documentación del sustento teórico del proyecto
├── METODOLOGIA/                  # Diagramas de flujo del proceso metodológico
├── MODELADO/                     # Implementación y comparación de modelos de NLP:
│   ├── beto.py                   # Clasificación con modelo BERT en español (finiteautomata/beto)
│   ├── vader.py                  # Clasificación basada en reglas léxicas (VADER)
│   ├── nuevoLexicon.py           # Análisis con léxico enriquecido
│   └── nuevoNRC.py               # Análisis basado en léxico de emociones NRC
├── OTROS ARTICULOS/              # Literatura clasificada por áreas temáticas
├── PLATAFORMA WEB/               # Sistema web full-stack de visualización y análisis:
│   ├── backend/                  # API REST construida con FastAPI, scraping y módulos NLP
│   │   ├── backend.py            # Endpoints y controlador principal
│   │   ├── beto_analyzer.py      # Módulo de inferencia y generación de gráficas con BETO
│   │   ├── lexicon_analyzer.py   # Módulo de inferencia y gráficos basados en léxico
│   │   └── scraper.py            # Módulo de scraping dinámico para URLs de Google Maps
│   └── frontend/                 # Interfaz gráfica de usuario en React + Vite + Axios
├── Lexicon_final.xlsx            # Diccionario léxico refinado para el dominio de seguros
├── Script_twitter_Scraping.py    # Extracción de opiniones de Twitter/X vía Twikit
├── LICENSE                       # Licencia de código abierto MIT
└── README.md                     # Documentación principal del proyecto
```

---

## 🔬 Metodología y Componentes

1. **Extracción y Adquisición de Datos**:
   - Web scraping automatizado de reseñas en **Google Maps** (`CREACION DEL DATASET/web_scraping_tesis.py` y `PLATAFORMA WEB/backend/scraper.py`) mediante Selenium y BeautifulSoup.
   - Extracción de comentarios de **Twitter/X** (`Script_twitter_Scraping.py`) mediante Twikit.
   - Normalización de fechas relativas a marcas temporales absolutas y estructuración de calificaciones.

2. **Preprocesamiento Lingüístico (NLP)**:
   - Limpieza y normalización de texto (remoción de tildes/caracteres diacríticos preservando la semántica).
   - Lematización y filtrado de *stopwords* en español utilizando **spaCy** (`es_core_news_sm`) y **NLTK**, con preservación de modificadores de negación e intensidad (`no`, `jamás`, `muy`, `poco`).

3. **Estrategias de Modelado**:
   - **Enfoque Basado en Léxico**: Utilización de un léxico curado y adaptado (`Lexicon_final.xlsx`), evaluando polaridad ponderada, presencia de intensificadores y reglas de negación contextual.
   - **Enfoque Basado en Deep Learning**: Inferencia mediante **BETO** (`finiteautomata/beto-sentiment-analysis`), modelo Transformer bidireccional optimizado para clasificación de sentimientos en español.

4. **Plataforma Web para Analítica**:
   - **Backend (FastAPI)**: Orquesta la extracción en tiempo real de reseñas a partir de un enlace de Google Maps, aplica ambos motores de análisis y genera representaciones gráficas (distribución de polaridad, wordclouds, series temporales).
   - **Frontend (React + Vite)**: Panel interactivo moderno que permite ingresar URLs, disparar el procesamiento y explorar los hallazgos visuales.

---

## ⚙️ Requisitos del Entorno

- **Python**: Versión `3.10` o superior
- **Node.js**: Versión `18.0.0` o superior (con `npm`)
- **Google Chrome** y **ChromeDriver** compatibles (para scraping mediante Selenium)

---

## 🚀 Guía de Instalación y Uso

### 1. Clonar el Repositorio

```bash
git clone https://github.com/jatmnk9/Thesis_project_QuispeCabello_Sanchez_Wong.git
cd Thesis_project_QuispeCabello_Sanchez_Wong
```

### 2. Configurar el Entorno de Python

Se recomienda crear un entorno virtual para aislar las dependencias:

```bash
python -m venv venv

# En Windows:
venv\Scripts\activate

# En Linux / macOS:
source venv/bin/activate
```

Instale las dependencias de ciencia de datos, NLP y backend:

```bash
pip install fastapi uvicorn pydantic pandas openpyxl
pip install transformers torch scikit-learn tqdm
pip install spacy nltk matplotlib seaborn wordcloud plotly
pip install selenium beautifulsoup4 python-dateutil twikit
```

Descargue los recursos lingüísticos requeridos:

```bash
python -m spacy download es_core_news_sm
python -c "import nltk; nltk.download('stopwords')"
```

### 3. Ejecución de Modelos Individuales

Para ejecutar la evaluación del modelo BETO sobre conjuntos de prueba:

```bash
cd MODELADO
python beto.py
```

Para evaluar los clasificadores basados en léxicos:

```bash
python nuevoLexicon.py
```

### 4. Despliegue de la Plataforma Web

#### Backend (FastAPI):

Desde el directorio raíz del repositorio:

```bash
# Iniciar el servidor backend en http://localhost:8000
uvicorn "PLATAFORMA WEB.backend.backend:app" --reload --host 127.0.0.1 --port 8000
```

La documentación interactiva de la API (Swagger UI) estará disponible en `http://localhost:8000/docs`.

#### Frontend (React + Vite):

En una nueva terminal:

```bash
cd "PLATAFORMA WEB/frontend"
npm install
npm run dev
```

El aplicativo web se iniciará de manera predeterminada en `http://localhost:5173`.

---

## 📄 Licencia

Este proyecto está distribuido bajo los términos de la **Licencia MIT**. Consulte el archivo [LICENSE](LICENSE) para obtener los términos y condiciones completos de uso, modificación y distribución.

---

## 📚 Citación

Si utiliza el código, los datos o la metodología desarrollada en este proyecto como base para trabajos académicos o de investigación, por favor cite este repositorio de la siguiente manera:

```bibtex
@misc{quispe_sanchez_2026_tesis,
  author       = {Quispe Cabello, Jose Alessandro and Sanchez Wong, Jatziry Fernanda},
  title        = {Análisis de Sentimientos en Reseñas del Sector Asegurador Peruano mediante NLP y Deep Learning},
  year         = {2026},
  publisher    = {GitHub},
  journal      = {Repositorio de Tesis UNMSM},
  howpublished = {\url{https://github.com/jatmnk9/Thesis_project_QuispeCabello_Sanchez_Wong}}
}
```
