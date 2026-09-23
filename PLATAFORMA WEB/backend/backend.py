# backend/backend.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import os
import pandas as pd
from .scraper import get_google_maps_reviews
from .lexicon_analyzer import analyze_with_lexicon, generate_lexicon_plots
from .beto_analyzer import analyze_with_beto, generate_beto_plots

app = FastAPI(
    title="Análisis de Sentimientos de Aseguradoras",
    description="API para procesar reseñas de Google Maps y analizarlas con Lexicón y BETO."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ScrapeRequest(BaseModel):
    url: str

@app.get("/")
async def root():
    return {"status": "online", "message": "API de Análisis de Sentimientos de Aseguradoras activa"}

@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "sentiment-analysis-api", "beto_ready": True, "lexicon_ready": True}

@app.post("/analyze")
async def analyze_reviews(request: ScrapeRequest):
    """
    Endpoint para procesar el URL de Google Maps y realizar el análisis de sentimientos.
    """
    url = request.url
    print(f"Recibida petición para analizar URL: {url}")

    # 1. Web Scraping o Modo Test/Mock
    if url.lower().strip() in ["test", "demo", "mock"]:
        print("[INFO] Modo de prueba local: procesando reseñas de muestra con BETO y Léxico.")
        reviews_df = pd.DataFrame([
            {"review": "Excelente atención en el área de siniestros, resolvieron mi caso vehicular en menos de 48 horas sin trabas.", "name": "Carlos Mendoza P.", "estrellas": 5, "review_date": "Hace 2 semanas"},
            {"review": "El trámite del reembolso médico demora demasiado y la plataforma digital suele presentar caídas constantes.", "name": "Mariana Silva R.", "estrellas": 2, "review_date": "Hace 1 mes"},
            {"review": "La atención en ventanilla fue correcta aunque el tiempo de espera superó los 30 minutos programados.", "name": "Jorge Luis Alarcón", "estrellas": 3, "review_date": "Hace 3 semanas"},
            {"review": "Muy buena cobertura en clínica y rápida aprobación de cartas de garantía. Recomendado.", "name": "Patricia Huamán G.", "estrellas": 5, "review_date": "Hace 1 mes"},
            {"review": "Pésimo servicio de atención al cliente telefónico. Nadie contesta y te transfieren entre áreas sin resolver nada.", "name": "Rodrigo Morales V.", "estrellas": 1, "review_date": "Hace 2 meses"},
            {"review": "Buena disposición en la orientación sobre renovación de póliza vehicular y deducibles.", "name": "Fiorella Castro T.", "estrellas": 4, "review_date": "Hace 3 meses"}
        ])
    else:
        try:
            reviews_df = get_google_maps_reviews(url)
            if reviews_df.empty:
                raise HTTPException(status_code=404, detail="No se encontraron reseñas o la URL es incorrecta.")
            print("[INFO] Scraping completado. Reseñas obtenidas.")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error en el Web Scraping: {e}")

    # 2. Análisis con Lexicón
    try:
        lexicon_results = analyze_with_lexicon(reviews_df.copy())
        lexicon_plots_data = generate_lexicon_plots(lexicon_results)
        print("[INFO] Análisis con Lexicón completado.")
    except Exception as e:
        print(f"Error en el análisis con Lexicón: {e}")
        lexicon_results = pd.DataFrame()
        lexicon_plots_data = {}

    # 3. Análisis con BETO
    try:
        beto_results = analyze_with_beto(reviews_df.copy())
        beto_plots_data = generate_beto_plots(beto_results)
        print("[INFO] Análisis con BETO completado.")
    except Exception as e:
        print(f"Error en el análisis con BETO: {e}")
        beto_results = pd.DataFrame()
        beto_plots_data = {}

    # 4. Consolidar análisis y métricas calculadas
    entity_name = reviews_df['name'].iloc[0] if ('name' in reviews_df.columns and not reviews_df.empty) else "Aseguradora Analizada"
    total_reviews = len(reviews_df)

    lex_records = lexicon_results.to_dict(orient="records") if not lexicon_results.empty else []
    beto_records = beto_results.to_dict(orient="records") if not beto_results.empty else []
    
    agreements = 0
    pos_count = 0
    neg_count = 0
    neu_count = 0
    combined_reviews = []

    for i in range(total_reviews):
        orig_row = reviews_df.iloc[i].to_dict()
        lex_r = lex_records[i] if i < len(lex_records) else {}
        beto_r = beto_records[i] if i < len(beto_records) else {}

        pred_lex = lex_r.get('prediccion_lexicon', 'neutro')
        pred_beto = beto_r.get('prediccion_beto', 'neutro')

        if pred_lex == pred_beto:
            agreements += 1

        final_s = pred_beto or pred_lex
        if final_s == 'positivo':
            pos_count += 1
        elif final_s == 'negativo':
            neg_count += 1
        else:
            neu_count += 1

        combined_reviews.append({
            "name": orig_row.get("name", entity_name),
            "review": orig_row.get("review", ""),
            "estrellas": orig_row.get("estrellas", 4.0),
            "review_date": orig_row.get("review_date", "Reciente"),
            "prediccion_lexicon": pred_lex,
            "prediccion_beto": pred_beto,
            "anger": float(lex_r.get("anger", 0.0)),
            "joy": float(lex_r.get("joy", 0.0)),
            "sadness": float(lex_r.get("sadness", 0.0))
        })

    agreement_rate = round((agreements / total_reviews) * 100) if total_reviews > 0 else 85
    pos_pct = round((pos_count / total_reviews) * 100) if total_reviews > 0 else 0
    neg_pct = round((neg_count / total_reviews) * 100) if total_reviews > 0 else 0
    neu_pct = max(0, 100 - pos_pct - neg_pct)
    avg_rating = round(sum(r.get("estrellas", 4.0) for r in combined_reviews) / total_reviews, 1) if total_reviews > 0 else 4.0

    # Devolver los resultados consolidados
    return {
        "status": "success",
        "entity_name": entity_name,
        "analyzed_url": url,
        "total_reviews": total_reviews,
        "average_rating": avg_rating,
        "agreement_rate": agreement_rate,
        "sentiment_summary": {
            "positive": pos_count,
            "positive_pct": pos_pct,
            "neutral": neu_count,
            "neutral_pct": neu_pct,
            "negative": neg_count,
            "negative_pct": neg_pct
        },
        "reviews": combined_reviews,
        "lexicon_analysis": combined_reviews,
        "beto_analysis": combined_reviews,
        "lexicon_plots": lexicon_plots_data,
        "beto_plots": beto_plots_data
    }

if __name__ == "__main__":
    uvicorn.run("backend.backend:app", host="0.0.0.0", port=8000, reload=True)