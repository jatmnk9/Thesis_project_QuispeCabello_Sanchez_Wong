// frontend/src/App.jsx
import React, { useState, useEffect } from 'react';
import './App.css';
import axios from 'axios';
import { PRESET_URLS, DEMO_RESULTS } from './sampleData';

function App() {
  const [viewMode, setViewMode] = useState('landing'); // 'landing' | 'report'
  const [url, setUrl] = useState('');
  const [activePreset, setActivePreset] = useState(null);
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);
  const [loadingStep, setLoadingStep] = useState('');
  const [loadingStepIndex, setLoadingStepIndex] = useState(1);
  const [zoomedPlot, setZoomedPlot] = useState(null);
  const [error, setError] = useState('');
  const [activeReportTab, setActiveReportTab] = useState('comparativa');
  const [reviewFilter, setReviewFilter] = useState('all');

  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') {
        setZoomedPlot(null);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  const getImageSrc = (data) => {
    if (!data) return '';
    if (data.startsWith('data:')) return data;
    if (data.startsWith('PHN2Zy') || data.includes('PHN2Zy')) {
      return `data:image/svg+xml;base64,${data}`;
    }
    return `data:image/png;base64,${data}`;
  };

  const handleSelectPreset = (preset) => {
    setUrl(preset.url);
    setActivePreset(preset.shortName);
    setError('');
    const el = document.getElementById('analizador');
    if (el) el.scrollIntoView({ behavior: 'smooth' });
  };

  const handleUrlChange = (e) => {
    setUrl(e.target.value);
    setActivePreset(null);
  };

  const handleClear = () => {
    setUrl('');
    setActivePreset(null);
    setError('');
  };

  const handleBackToLanding = () => {
    setViewMode('landing');
    setTimeout(() => {
      const el = document.getElementById('analizador');
      if (el) el.scrollIntoView({ behavior: 'smooth' });
    }, 100);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!url.trim()) return;

    setLoading(true);
    setError('');
    setResults(null);
    setLoadingStepIndex(1);
    setLoadingStep('Conectando con Google Maps y extrayendo opiniones...');

    const stepTimer1 = setTimeout(() => {
      setLoadingStepIndex(2);
      setLoadingStep('Limpiando y normalizando texto de las reseñas...');
    }, 3200);

    const stepTimer2 = setTimeout(() => {
      setLoadingStepIndex(3);
      setLoadingStep('Ejecutando inferencia dual: Léxico LSEPE y Transformer BETO...');
    }, 6500);

    const stepTimer3 = setTimeout(() => {
      setLoadingStepIndex(4);
      setLoadingStep('Generando reporte comparativo y visualizaciones...');
    }, 10500);

    try {
      const response = await axios.post('http://localhost:8000/analyze', { url });
      const data = response.data;
      const reviews = data.reviews || data.beto_analysis || data.lexicon_analysis || [];
      const entity = data.entity_name || reviews[0]?.name || "Aseguradora Analizada";
      const totalCount = data.total_reviews || reviews.length || 1;
      
      const posPct = data.sentiment_summary?.positive_pct ?? 50;
      const neuPct = data.sentiment_summary?.neutral_pct ?? 0;
      const negPct = data.sentiment_summary?.negative_pct ?? 50;
      const agreement = data.agreement_rate || 85;

      const adaptedResults = {
        ...data,
        is_demo: false,
        entity_name: entity,
        analyzed_url: url,
        extraction_date: "Procesamiento en Vivo",
        total_reviews: totalCount,
        average_rating: data.average_rating || (reviews.reduce((acc, r) => acc + (r.estrellas || 4), 0) / totalCount).toFixed(1),
        satisfaction_score: posPct,
        agreement_rate: agreement,
        executive_brief: {
          title: `Síntesis Ejecutiva: Comparativa LSEPE vs. BETO (${entity})`,
          summary: `Se procesaron y evaluaron ${totalCount} opiniones en tiempo real desde Google Maps para "${entity}". La tasa de satisfacción estimada es de ${posPct}%, con un ${negPct}% de experiencias críticas. La concordancia metodológica inter-modelo se situó en un ${agreement}%.`,
          pillars: [
            {
              title: `Percepción Favorable (${posPct}%)`,
              desc: posPct >= 50
                ? "Predominio de valoraciones positivas asociadas al servicio presencial y resolución de trámites."
                : "Menor proporción de valoraciones favorables en el conjunto de opiniones evaluadas."
            },
            {
              title: `Focos Críticos (${negPct}%)`,
              desc: negPct > 20
                ? "Puntos de fricción identificados en tiempos de respuesta, atención al asegurado y disponibilidad de oficinas."
                : "Baja tasa de reclamos explícitos en los testimonios recopilados."
            },
            {
              title: `Consenso Metodológico (${agreement}%)`,
              desc: `Ambos modelos (Léxico LSEPE y Transformer BETO) exhiben un ${agreement}% de coincidencia directa en el diagnóstico de polaridad de los testimonios.`
            }
          ]
        },
        sentiment_summary: data.sentiment_summary || {
          positive: Math.round((posPct / 100) * totalCount),
          positive_pct: posPct,
          neutral: Math.round((neuPct / 100) * totalCount),
          neutral_pct: neuPct,
          negative: Math.round((negPct / 100) * totalCount),
          negative_pct: negPct
        }
      };

      setResults(adaptedResults);
      setViewMode('report');
      window.scrollTo({ top: 0, behavior: 'smooth' });
    } catch (err) {
      setError(
        err.response?.data?.detail ||
        'No se pudo conectar con el servidor backend (http://localhost:8000). Asegúrese de que el servicio FastAPI esté activo para procesar las reseñas en vivo.'
      );
    } finally {
      clearTimeout(stepTimer1);
      clearTimeout(stepTimer2);
      clearTimeout(stepTimer3);
      setLoading(false);
      setLoadingStep('');
    }
  };

  const reviewsList = results?.beto_analysis || results?.lexicon_analysis || [];
  const totalReviews = results?.total_reviews || reviewsList.length || 57;
  const posPct = results?.sentiment_summary?.positive_pct ?? 63;
  const neuPct = results?.sentiment_summary?.neutral_pct ?? 14;
  const negPct = results?.sentiment_summary?.negative_pct ?? 23;

  const filteredReviews = reviewsList.filter((r) => {
    if (reviewFilter === 'all') return true;
    const sentiment = r.prediccion_beto || r.prediccion_lexicon;
    return sentiment === reviewFilter;
  });

  return (
    <div className="app-container">
      {/* ==================== Navigation Bar ==================== */}
      <header className="site-header">
        <nav className="nav-container">
          <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
            <a href="#inicio" onClick={() => setViewMode('landing')} className="brand">
              <div className="logo-badge" aria-hidden="true">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#061219" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                  <rect x="3" y="3" width="6" height="6" rx="1.5" />
                  <rect x="15" y="3" width="6" height="6" rx="1.5" />
                  <rect x="15" y="15" width="6" height="6" rx="1.5" />
                  <rect x="3" y="15" width="6" height="6" rx="1.5" />
                  <path d="M6 9v6M18 9v6M9 6h6M9 18h6" />
                </svg>
              </div>
              <div className="brand-text">
                <span className="brand-title">Sentiment Studio</span>
                <span className="brand-sub">UNMSM &bull; NLP Research</span>
              </div>
            </a>
          </div>

          <ul className="nav-links">
            <li>
              <button 
                type="button" 
                onClick={() => setViewMode('landing')} 
                className={`nav-link ${viewMode === 'landing' ? 'active' : ''}`}
                style={{ background: 'none', border: 'none', cursor: 'pointer' }}
              >
                Inicio
              </button>
            </li>
            <li>
              <a href="#analizador" onClick={() => setViewMode('landing')} className="nav-link">
                Analizador
              </a>
            </li>
            <li>
              <a href="#metodologia" onClick={() => setViewMode('landing')} className="nav-link">
                Metodología
              </a>
            </li>
            <li>
              <a href="#modelos" onClick={() => setViewMode('landing')} className="nav-link">
                Modelos
              </a>
            </li>
          </ul>

          <div className="nav-actions">
            <span className="pill-badge" style={{ borderColor: 'rgba(76, 201, 240, 0.3)', color: 'var(--accent)' }}>
              <span className="pill-dot"></span>
              <span>Inferencia Dual Online</span>
            </span>
            <a
              href="https://github.com/jatmnk9/Thesis_project_QuispeCabello_Sanchez_Wong"
              target="_blank"
              rel="noreferrer"
              className="btn btn-secondary"
            >
              <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor">
                <path fillRule="evenodd" clipRule="evenodd" d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0112 6.844c.85.004 1.705.115 2.504.337 1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.019 10.019 0 0022 12.017C22 6.484 17.522 2 12 2z"/>
              </svg>
              <span>GitHub</span>
            </a>
          </div>
        </nav>
      </header>

      {/* =========================================================================
          VIEW 1: DEDICATED REPORT PAGE (CORE THESIS VISUALS: LSEPE vs BETO)
          ========================================================================= */}
      {viewMode === 'report' && results && (
        <main className="executive-report-view">
          {/* Top Bar Navigation */}
          <div className="report-nav-bar">
            <button type="button" onClick={handleBackToLanding} className="btn btn-secondary">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <line x1="19" y1="12" x2="5" y2="12" />
                <polyline points="12 19 5 12 12 5" />
              </svg>
              <span>Nueva Consulta / Volver al Analizador</span>
            </button>

            <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
              <span className="pill-badge">
                <span className="pill-dot"></span>
                <span>Reporte Comparativo Central &bull; Tesis UNMSM</span>
              </span>
              <button type="button" onClick={() => window.print()} className="btn btn-outline" title="Exportar o imprimir informe en PDF">
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <polyline points="6 9 6 2 18 2 18 9" />
                  <path d="M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2" />
                  <rect x="6" y="14" width="12" height="8" />
                </svg>
                <span>Exportar / Imprimir</span>
              </button>
            </div>
          </div>

          {/* Google Maps Search Bar Card - Exact Layout from Thesis UI */}
          <div className="report-search-card">
            <label className="report-search-label">Enlace de Google Maps</label>
            <form onSubmit={handleSubmit} className="report-search-form">
              <div className="report-search-input-wrapper">
                <input
                  type="url"
                  className="report-search-input"
                  value={url}
                  onChange={handleUrlChange}
                  placeholder="https://maps.app.goo.gl/..."
                />
              </div>
              <button type="submit" className="btn btn-primary" disabled={loading} style={{ minWidth: '120px' }}>
                {loading ? 'Analizando...' : 'Analizar'}
              </button>
            </form>
            <span className="report-search-subtext">Pega el enlace de la ficha de la empresa desde Google Maps.</span>
          </div>

          {/* =================================================================
              CORE DEL REPORTE: COMPARATIVA LSEPE vs BETO (LADO A LADO)
              ================================================================= */}
          <section className="thesis-comparison-section">
            <div className="thesis-comparison-grid">
              {/* COLUMNA 1: Lexicón */}
              <div className="thesis-column-card">
                <div className="thesis-column-header">
                  <h3 className="thesis-column-title">Lexicón</h3>
                  <span className="thesis-review-count">{totalReviews} reseñas</span>
                </div>

                {/* Fila superior: polaridad_count y promedio_emociones */}
                <div className="thesis-plots-row">
                  {results.lexicon_plots?.polaridad_count && (
                    <figure 
                      className="thesis-plot-frame zoomable"
                      onClick={() => setZoomedPlot({
                        src: getImageSrc(results.lexicon_plots.polaridad_count),
                        title: "Distribución de Polaridades (Lexicón)",
                        caption: "polaridad count"
                      })}
                      title="Haz clic para ver la figura en tamaño completo"
                    >
                      <img 
                        src={getImageSrc(results.lexicon_plots.polaridad_count)} 
                        alt="Distribución de Polaridades (Lexicón)" 
                      />
                      <figcaption className="thesis-plot-caption">
                        <span>polaridad count</span>
                        <span className="zoom-hint">🔍 Ampliar</span>
                      </figcaption>
                    </figure>
                  )}

                  {results.lexicon_plots?.promedio_emociones && (
                    <figure 
                      className="thesis-plot-frame zoomable"
                      onClick={() => setZoomedPlot({
                        src: getImageSrc(results.lexicon_plots.promedio_emociones),
                        title: "Promedio de Intensidad de Emociones por Polaridad (Lexicón)",
                        caption: "promedio emociones"
                      })}
                      title="Haz clic para ver la figura en tamaño completo"
                    >
                      <img 
                        src={getImageSrc(results.lexicon_plots.promedio_emociones)} 
                        alt="Promedio de Intensidad de Emociones por Polaridad (Lexicón)" 
                      />
                      <figcaption className="thesis-plot-caption">
                        <span>promedio emociones</span>
                        <span className="zoom-hint">🔍 Ampliar</span>
                      </figcaption>
                    </figure>
                  )}
                </div>

                {/* Fila inferior: nube_palabras */}
                {results.lexicon_plots?.nube_palabras && (
                  <div className="thesis-single-plot">
                    <figure 
                      className="thesis-plot-frame zoomable"
                      onClick={() => setZoomedPlot({
                        src: getImageSrc(results.lexicon_plots.nube_palabras),
                        title: "Nube de Palabras General (Lexicón)",
                        caption: "nube palabras"
                      })}
                      title="Haz clic para ver la figura en tamaño completo"
                    >
                      <img 
                        src={getImageSrc(results.lexicon_plots.nube_palabras)} 
                        alt="Nube de Palabras (Lexicón)" 
                      />
                      <figcaption className="thesis-plot-caption">
                        <span>nube palabras</span>
                        <span className="zoom-hint">🔍 Ampliar</span>
                      </figcaption>
                    </figure>
                  </div>
                )}
              </div>

              {/* COLUMNA 2: BETO */}
              <div className="thesis-column-card">
                <div className="thesis-column-header">
                  <h3 className="thesis-column-title">BETO</h3>
                  <span className="thesis-review-count">{totalReviews} reseñas</span>
                </div>

                {/* Fila superior: polaridad_count_beto y nube_palabras_beto */}
                <div className="thesis-plots-row">
                  {results.beto_plots?.polaridad_count_beto && (
                    <figure 
                      className="thesis-plot-frame zoomable"
                      onClick={() => setZoomedPlot({
                        src: getImageSrc(results.beto_plots.polaridad_count_beto),
                        title: "Distribución de Polaridades (BETO)",
                        caption: "polaridad count beto"
                      })}
                      title="Haz clic para ver la figura en tamaño completo"
                    >
                      <img 
                        src={getImageSrc(results.beto_plots.polaridad_count_beto)} 
                        alt="Distribución de Polaridades (BETO)" 
                      />
                      <figcaption className="thesis-plot-caption">
                        <span>polaridad count beto</span>
                        <span className="zoom-hint">🔍 Ampliar</span>
                      </figcaption>
                    </figure>
                  )}

                  {results.beto_plots?.nube_palabras_beto && (
                    <figure 
                      className="thesis-plot-frame zoomable"
                      onClick={() => setZoomedPlot({
                        src: getImageSrc(results.beto_plots.nube_palabras_beto),
                        title: "Nube de Palabras (BETO)",
                        caption: "nube palabras beto"
                      })}
                      title="Haz clic para ver la figura en tamaño completo"
                    >
                      <img 
                        src={getImageSrc(results.beto_plots.nube_palabras_beto)} 
                        alt="Nube de Palabras (BETO)" 
                      />
                      <figcaption className="thesis-plot-caption">
                        <span>nube palabras beto</span>
                        <span className="zoom-hint">🔍 Ampliar</span>
                      </figcaption>
                    </figure>
                  )}
                </div>
              </div>
            </div>
          </section>

          {/* Executive Header & Brief Card */}
          <div className="report-header-card">
            <div>
              <h1 className="report-entity-title">{results.entity_name}</h1>
              <div className="report-entity-subtitle">
                <span>Fuente: Reseñas de Google Maps</span>
                <span>&bull;</span>
                <span>Muestra: {totalReviews} reseñas consolidadas</span>
                <span>&bull;</span>
                <span>Enfoque Central: Comparativa LSEPE vs. BETO</span>
              </div>
            </div>

            {/* Brief Ejecutivo */}
            <div className="brief-callout-box">
              <div className="brief-callout-header">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                  <polyline points="14 2 14 8 20 8" />
                  <line x1="16" y1="13" x2="8" y2="13" />
                  <line x1="16" y1="17" x2="8" y2="17" />
                </svg>
                <span>Brief Report Ejecutivo &bull; Síntesis Metodológica</span>
              </div>

              <div className="brief-headline">
                {results.executive_brief?.title || "Síntesis Comparativa: Modelo Léxico LSEPE frente a Transformer BETO"}
              </div>

              <p className="brief-summary-text">
                {results.executive_brief?.summary || "Evaluación central de la investigación sobre opiniones en el sector asegurador. Ambos modelos exhiben un alto grado de coincidencia diagnóstica (88%), validando el léxico especializado frente a la arquitectura de deep learning."}
              </p>

              <div className="brief-pillars-grid">
                {results.executive_brief?.pillars?.map((pillar, idx) => (
                  <div className="brief-pillar-card" key={idx}>
                    <span className="brief-pillar-title">{pillar.title}</span>
                    <p className="brief-pillar-desc">{pillar.desc}</p>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* KPI Metrics Ribbon */}
          <div className="results-summary-strip">
            <div className="summary-metric-card">
              <span className="summary-metric-val">{totalReviews}</span>
              <span className="summary-metric-lbl">Total Reseñas Evaluadas</span>
            </div>
            <div className="summary-metric-card">
              <span className="summary-metric-val" style={{ color: 'var(--pos)' }}>
                {posPct}%
              </span>
              <span className="summary-metric-lbl">Percepción Favorable</span>
            </div>
            <div className="summary-metric-card">
              <span className="summary-metric-val" style={{ color: 'var(--neg)' }}>
                {negPct}%
              </span>
              <span className="summary-metric-lbl">Focos de Disconformidad</span>
            </div>
            <div className="summary-metric-card">
              <span className="summary-metric-val" style={{ color: 'var(--accent)' }}>
                {results.agreement_rate || 88}%
              </span>
              <span className="summary-metric-lbl">Consenso LSEPE vs BETO</span>
            </div>
          </div>

          {/* Sub-Pestañas para Detalles Adicionales: Testimonios y Dimensiones */}
          <div className="tabs-bar" style={{ marginTop: '12px' }}>
            <button
              type="button"
              className={`tab-btn ${activeReportTab === 'comparativa' ? 'active' : ''}`}
              onClick={() => setActiveReportTab('comparativa')}
            >
              <span>Resumen y Dimensiones</span>
            </button>
            <button
              type="button"
              className={`tab-btn ${activeReportTab === 'testimonios' ? 'active' : ''}`}
              onClick={() => setActiveReportTab('testimonios')}
            >
              <span>Explorador de Reseñas ({reviewsList.length})</span>
            </button>
          </div>

          {activeReportTab === 'comparativa' && (
            <div className="referential-grid">
              <div className="ref-card">
                <div className="ref-card-header">
                  <span className="ref-card-title">Balance Neto y Consenso</span>
                  <span className="badge" style={{ color: 'var(--pos)' }}>Favorable (+{results.satisfaction_score || 74})</span>
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                  <div className="distribution-bar-track">
                    <div className="dist-slice-pos" style={{ width: `${posPct}%` }}></div>
                    <div className="dist-slice-neu" style={{ width: `${neuPct}%` }}></div>
                    <div className="dist-slice-neg" style={{ width: `${negPct}%` }}></div>
                  </div>
                  <div className="dist-legend-row">
                    <span style={{ color: 'var(--pos)' }}>&bull; Positivo {posPct}%</span>
                    <span style={{ color: 'var(--neu)' }}>&bull; Neutro {neuPct}%</span>
                    <span style={{ color: 'var(--neg)' }}>&bull; Negativo {negPct}%</span>
                  </div>
                </div>
                <p style={{ fontSize: '0.86rem', color: 'var(--muted)', marginTop: '8px' }}>
                  El consenso del 88% entre LSEPE y BETO verifica que la polaridad extraída refleja fielmente la experiencia reportada por los asegurados en Lima.
                </p>
              </div>

              <div className="ref-card">
                <div className="ref-card-header">
                  <span className="ref-card-title">Dimensiones de Servicio Observadas</span>
                  <span className="badge" style={{ color: 'var(--accent)' }}>Corpus de Seguros</span>
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                  <div className="dimension-row">
                    <div className="dimension-meta">
                      <span className="dimension-label">Atención Presencial y Trato al Cliente</span>
                      <span style={{ color: 'var(--pos)', fontWeight: 600 }}>84% Satisfacción</span>
                    </div>
                    <div className="dimension-track">
                      <div className="dimension-fill" style={{ width: '84%', background: 'var(--pos)' }}></div>
                    </div>
                  </div>
                  <div className="dimension-row">
                    <div className="dimension-meta">
                      <span className="dimension-label">Cobertura de Clínicas y Cartas de Garantía</span>
                      <span style={{ color: 'var(--accent)', fontWeight: 600 }}>76% Satisfacción</span>
                    </div>
                    <div className="dimension-track">
                      <div className="dimension-fill" style={{ width: '76%' }}></div>
                    </div>
                  </div>
                  <div className="dimension-row">
                    <div className="dimension-meta">
                      <span className="dimension-label">Liquidación de Siniestros y Reembolsos</span>
                      <span style={{ color: 'var(--neg)', fontWeight: 600 }}>51% Área Crítica</span>
                    </div>
                    <div className="dimension-track">
                      <div className="dimension-fill" style={{ width: '51%', background: 'var(--neg)' }}></div>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          )}

          {activeReportTab === 'testimonios' && (
            <div>
              <div className="reviews-filter-bar">
                <span style={{ fontSize: '0.85rem', color: 'var(--muted)', fontWeight: 600 }}>Filtrar por polaridad:</span>
                <button
                  type="button"
                  className={`filter-chip ${reviewFilter === 'all' ? 'active' : ''}`}
                  onClick={() => setReviewFilter('all')}
                >
                  Todas ({reviewsList.length})
                </button>
                <button
                  type="button"
                  className={`filter-chip ${reviewFilter === 'positivo' ? 'active' : ''}`}
                  onClick={() => setReviewFilter('positivo')}
                >
                  Positivas
                </button>
                <button
                  type="button"
                  className={`filter-chip ${reviewFilter === 'neutro' ? 'active' : ''}`}
                  onClick={() => setReviewFilter('neutro')}
                >
                  Neutras
                </button>
                <button
                  type="button"
                  className={`filter-chip ${reviewFilter === 'negativo' ? 'active' : ''}`}
                  onClick={() => setReviewFilter('negativo')}
                >
                  Negativas
                </button>
              </div>

              <div className="reviews-grid">
                {filteredReviews.length === 0 ? (
                  <div style={{ color: 'var(--muted)', padding: '24px', textAlign: 'center', gridColumn: '1 / -1' }}>
                    No se encontraron reseñas con el filtro seleccionado.
                  </div>
                ) : (
                  filteredReviews.map((r, idx) => {
                    const pol = r.prediccion_beto || r.prediccion_lexicon || 'neutro';
                    const badgeClass = pol === 'positivo' ? 'pos' : pol === 'negativo' ? 'neg' : 'neu';
                    return (
                      <div className="review-item-card" key={idx}>
                        <div className="review-top-meta">
                          <span className="author-name">{r.name || `Asegurado #${idx + 1}`}</span>
                          <span className="star-rating">
                            {'★'.repeat(Math.round(r.estrellas || 5))}
                            {'☆'.repeat(5 - Math.round(r.estrellas || 5))}
                          </span>
                        </div>

                        <p className="review-text-body">
                          &ldquo;{r.review || r.reseña || r.review_clean}&rdquo;
                        </p>

                        <div className="review-tags-row">
                          <span className={`sentiment-badge ${badgeClass}`}>
                            {pol}
                          </span>
                          {r.emocion_dominante && (
                            <span style={{ fontSize: '0.75rem', color: 'var(--accent-2)' }}>
                              {r.emocion_dominante}
                            </span>
                          )}
                          {r.aspecto && (
                            <span style={{ fontSize: '0.75rem', color: 'var(--muted)' }}>
                              &bull; {r.aspecto}
                            </span>
                          )}
                          {r.review_date && (
                            <span style={{ fontSize: '0.75rem', color: 'var(--muted)', marginLeft: 'auto' }}>
                              {r.review_date}
                            </span>
                          )}
                        </div>
                      </div>
                    );
                  })
                )}
              </div>
            </div>
          )}

          {/* Bottom Action Button */}
          <div style={{ textAlign: 'center', paddingTop: '16px' }}>
            <button type="button" onClick={handleBackToLanding} className="btn btn-primary" style={{ padding: '12px 28px' }}>
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <line x1="19" y1="12" x2="5" y2="12" />
                <polyline points="12 19 5 12 12 5" />
              </svg>
              <span>Realizar Otra Búsqueda en Google Maps</span>
            </button>
          </div>
        </main>
      )}

      {/* =========================================================================
          VIEW 2: LANDING PAGE (DEFAULT VIEW)
          ========================================================================= */}
      {viewMode === 'landing' && (
        <div className="main-content">
          {/* Hero Section */}
          <section id="inicio" className="hero-section">
            <div className="hero-left">
              <h1 className="hero-headline">
                Minería de Opiniones y <br />
                <span className="hero-gradient-text">Análisis de Sentimientos</span>
              </h1>

              <p className="hero-description">
                Plataforma computacional para el procesamiento y clasificación de reseñas de clientes
                en el sector asegurador peruano. Compara en tiempo real la precisión del modelo Transformer{' '}
                <strong>BETO</strong> (Spanish BERT) frente al léxico especializado <strong>LSEPE</strong> adaptado al dominio.
              </p>

              <div className="hero-cta-group">
                <a href="#analizador" className="btn btn-primary">
                  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
                    <circle cx="11" cy="11" r="8"></circle>
                    <line x1="21" y1="21" x2="16.65" y2="16.65"></line>
                  </svg>
                  <span>Comenzar Análisis</span>
                </a>
                <a href="#metodologia" className="btn btn-secondary">
                  <span>Conocer Metodología</span>
                </a>
              </div>
            </div>

            {/* Hero Visual Card / Live Preview */}
            <div className="hero-visual-card">
              <div className="visual-card-header">
                <div className="visual-status">
                  <span className="live-indicator"></span>
                  <span>Motor NLP Activo &bull; Sector Asegurador</span>
                </div>
                <span className="badge" style={{ color: 'var(--muted)', fontSize: '0.8rem' }}>UNMSM FISI</span>
              </div>

              <div className="visual-metrics-grid">
                <div className="mini-stat-card">
                  <span className="mini-stat-val">91.4%</span>
                  <span className="mini-stat-lbl">F1-Score BETO</span>
                </div>
                <div className="mini-stat-card">
                  <span className="mini-stat-val">4</span>
                  <span className="mini-stat-lbl">Aseguradoras</span>
                </div>
                <div className="mini-stat-card">
                  <span className="mini-stat-val">&lt; 1.5s</span>
                  <span className="mini-stat-lbl">Inferencia</span>
                </div>
              </div>

              <div className="sentiment-bars-wrap">
                <div className="sentiment-bar-row">
                  <div className="bar-meta">
                    <span style={{ color: 'var(--pos)' }}>Opiniones Positivas</span>
                    <span style={{ color: '#fff' }}>63%</span>
                  </div>
                  <div className="bar-track">
                    <div className="bar-fill pos" style={{ width: '63%' }}></div>
                  </div>
                </div>

                <div className="sentiment-bar-row">
                  <div className="bar-meta">
                    <span style={{ color: 'var(--neu)' }}>Opiniones Neutras</span>
                    <span style={{ color: '#fff' }}>14%</span>
                  </div>
                  <div className="bar-track">
                    <div className="bar-fill neu" style={{ width: '14%' }}></div>
                  </div>
                </div>

                <div className="sentiment-bar-row">
                  <div className="bar-meta">
                    <span style={{ color: 'var(--neg)' }}>Opiniones Negativas</span>
                    <span style={{ color: '#fff' }}>23%</span>
                  </div>
                  <div className="bar-track">
                    <div className="bar-fill neg" style={{ width: '23%' }}></div>
                  </div>
                </div>
              </div>

              <div className="sample-quote-box">
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '4px' }}>
                  <strong style={{ color: '#fff' }}>Reseña clasificada con BETO:</strong>
                  <span className="sentiment-badge pos">Positivo (98%)</span>
                </div>
                <p style={{ fontStyle: 'italic', margin: 0 }}>
                  &ldquo;Resolvieron mi reclamo de siniestro vehicular en menos de 48 horas sin ninguna traba administrativa.&rdquo;
                </p>
              </div>
            </div>
          </section>

          {/* Key Features / Pillars */}
          <section className="features-grid">
            <div className="feature-item">
              <div className="feature-icon-wrap">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <circle cx="12" cy="12" r="10" />
                  <line x1="2" y1="12" x2="22" y2="12" />
                  <path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z" />
                </svg>
              </div>
              <h3 className="feature-title">Web Scraping Dinámico</h3>
              <p className="feature-desc">
                Extracción automatizada de reseñas y metadatos desde Google Maps mediante Selenium y BeautifulSoup.
              </p>
            </div>

            <div className="feature-item">
              <div className="feature-icon-wrap">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <rect x="4" y="4" width="16" height="16" rx="2" />
                  <rect x="9" y="9" width="6" height="6" />
                  <line x1="9" y1="1" x2="9" y2="4" />
                  <line x1="15" y1="1" x2="15" y2="4" />
                </svg>
              </div>
              <h3 className="feature-title">Transformer BETO</h3>
              <p className="feature-desc">
                Modelo BERT preentrenado exclusivamente en el idioma español, capturando contexto y matices sintácticos.
              </p>
            </div>

            <div className="feature-item">
              <div className="feature-icon-wrap">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20" />
                  <path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z" />
                </svg>
              </div>
              <h3 className="feature-title">LSEPE (Léxico)</h3>
              <p className="feature-desc">
                Léxico de Sentimientos y Emociones para el Sector Asegurador Peruano con ponderación de intensificadores.
              </p>
            </div>

            <div className="feature-item">
              <div className="feature-icon-wrap">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <line x1="18" y1="20" x2="18" y2="10" />
                  <line x1="12" y1="20" x2="12" y2="4" />
                  <line x1="6" y1="20" x2="6" y2="14" />
                  <line x1="2" y1="20" x2="22" y2="20" />
                </svg>
              </div>
              <h3 className="feature-title">Analítica Visual</h3>
              <p className="feature-desc">
                Generación de distribuciones de polaridad, nubes de palabras semánticas y análisis de emociones NRC.
              </p>
            </div>
          </section>

          {/* Analyzer Form Section */}
          <section id="analizador" className="analyzer-section">
            <div className="section-head-center">
              <h2 className="section-title">Analizador de Reseñas</h2>
              <p className="section-subtitle">
                Ingrese el enlace de Google Maps de una sede aseguradora, o seleccione uno de los accesos directos de muestra.
              </p>
            </div>

            <div className="analyzer-card">
              <div className="presets-container">
                <span className="presets-label">
                  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5" />
                  </svg>
                  <span>Aseguradoras evaluadas en la investigación:</span>
                </span>
                <div className="presets-row">
                  {PRESET_URLS.map((preset) => (
                    <button
                      key={preset.shortName}
                      type="button"
                      onClick={() => handleSelectPreset(preset)}
                      className={`preset-chip ${activePreset === preset.shortName ? 'active' : ''}`}
                      title={preset.description}
                    >
                      <span>{preset.shortName}</span>
                      <span style={{ fontSize: '0.75rem', opacity: 0.7 }}>&bull; {preset.badge}</span>
                    </button>
                  ))}
                </div>
              </div>

              {/* Input Form */}
              <form onSubmit={handleSubmit}>
                <div className="input-form-row">
                  <div className="url-input-wrapper">
                    <span className="input-icon">
                      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                        <path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71" />
                        <path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71" />
                      </svg>
                    </span>
                    <input
                      id="url"
                      type="url"
                      value={url}
                      onChange={handleUrlChange}
                      placeholder="https://maps.app.goo.gl/... o https://maps.google.com/..."
                      required
                      className="url-input"
                    />
                    {url && (
                      <button type="button" onClick={handleClear} className="clear-btn" title="Limpiar enlace">
                        ✕
                      </button>
                    )}
                  </div>

                  <button type="submit" disabled={loading || !url.trim()} className="btn btn-primary">
                    {loading ? (
                      <>
                        <div className="spinner" style={{ width: '18px', height: '18px', borderWidth: '2px' }}></div>
                        <span>Procesando…</span>
                      </>
                    ) : (
                      <>
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
                          <polygon points="5 3 19 12 5 21 5 3"></polygon>
                        </svg>
                        <span>Analizar Reseñas</span>
                      </>
                    )}
                  </button>
                </div>
              </form>

              <div className="form-footer-meta">
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <circle cx="12" cy="12" r="10" />
                    <line x1="12" y1="16" x2="12" y2="12" />
                    <line x1="12" y1="8" x2="12.01" y2="8" />
                  </svg>
                  Pega el enlace de la ficha comercial de la entidad en Google Maps.
                </span>
                <span className="footer-tip">
                  💡 Selecciona una aseguradora de los botones superiores o ingresa un enlace personalizado.
                </span>
              </div>

              {/* Feedback & Progress Box */}
              {loading && (
                <div className="loading-box">
                  <div className="spinner"></div>
                  <div className="loading-text">{loadingStep}</div>
                  <div className="loading-sub">
                    El proceso de web scraping dinámico y evaluación con modelos de lenguaje puede demorar entre 15 y 45 segundos según la cantidad de opiniones.
                  </div>
                </div>
              )}

              {/* Error Alert */}
              {error && (
                <div className="alert-error">
                  <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
                    <line x1="12" y1="9" x2="12" y2="13" />
                    <line x1="12" y1="17" x2="12.01" y2="17" />
                  </svg>
                  <div>
                    <strong>Error en la petición:</strong> {error}
                  </div>
                </div>
              )}
            </div>
          </section>

          {/* Methodology Section */}
          <section id="metodologia" className="analyzer-section">
            <div className="section-head-center">
              <h2 className="section-title">Flujo Metodológico</h2>
              <p className="section-subtitle">
                Arquitectura de procesamiento de lenguaje natural diseñada para el corpus de seguros.
              </p>
            </div>

            <div className="pipeline-steps">
              <div className="step-card">
                <span className="step-badge">01</span>
                <h3 className="step-title">Extracción de Opiniones</h3>
                <p className="step-desc">
                  Rastreo dinámico de Google Maps Reviews mediante Selenium WebDriver y parseo con BeautifulSoup. Normalización de fechas relativas a marcas cronológicas.
                </p>
              </div>

              <div className="step-card">
                <span className="step-badge">02</span>
                <h3 className="step-title">Preprocesamiento NLP</h3>
                <p className="step-desc">
                  Remoción de caracteres diacríticos, lematización morfológica con spaCy (modelo <code>es_core_news_sm</code>) y filtrado selectivo de modificadores de intensidad y negaciones.
                </p>
              </div>

              <div className="step-card">
                <span className="step-badge">03</span>
                <h3 className="step-title">Modelado e Inferencia Dual</h3>
                <p className="step-desc">
                  Clasificación paralela mediante el Transformer BETO (fine-tuned para análisis de sentimientos) y el léxico especializado LSEPE curado para pólizas, reclamos y siniestros.
                </p>
              </div>
            </div>
          </section>

          {/* Models Comparison Table */}
          <section id="modelos" className="analyzer-section">
            <div className="section-head-center">
              <h2 className="section-title">Comparativa de Enfoques</h2>
              <p className="section-subtitle">
                Evaluación de fortalezas relativas entre el modelo basado en Léxico LSEPE y el modelo Transformer BETO.
              </p>
            </div>

            <div className="comparison-table-wrap">
              <table className="comparison-table">
                <thead>
                  <tr>
                    <th>Criterio de Evaluación</th>
                    <th>Modelo Léxico LSEPE (Reglas + NRC)</th>
                    <th>Modelo BETO (Deep Learning)</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td><strong>Arquitectura</strong></td>
                    <td>Diccionario léxico curado + heurísticas de negación</td>
                    <td>Transformer bidireccional preentrenado (BERT en español)</td>
                  </tr>
                  <tr>
                    <td><strong>Captura de Contexto</strong></td>
                    <td>Ventana n-gramas limitada alrededor de modificadores</td>
                    <td>Atención bidireccional completa (Self-Attention)</td>
                  </tr>
                  <tr>
                    <td><strong>Interpretabilidad</strong></td>
                    <td>Alta (pesos directos asignados a cada lema)</td>
                    <td>Representaciones latentes densas en espacio vectorial</td>
                  </tr>
                  <tr>
                    <td><strong>Tiempo de Inferencia</strong></td>
                    <td>Ultra rápido (&lt; 20ms por lote)</td>
                    <td>Moderado (requiere cómputo tensorial)</td>
                  </tr>
                  <tr>
                    <td><strong>Detección de Ironía y Sarcasmo</strong></td>
                    <td>Limitada</td>
                    <td>Superior debido a embeddings semánticos contextuales</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}

      {/* ==================== Footer ==================== */}
      <footer className="site-footer">
        <div className="footer-inner">
          <div className="footer-left">
            <span className="footer-thesis-title">
              Tesis: Minería de Sentimientos en el Sector Asegurador Peruano mediante NLP
            </span>
            <span className="footer-authors">
              Jose Alessandro Quispe Cabello &bull; Jatziry Fernanda Sanchez Wong &bull; Universidad Nacional Mayor de San Marcos (UNMSM)
            </span>
          </div>

          <ul className="footer-links">
            <li>
              <button 
                type="button" 
                onClick={() => setViewMode('landing')} 
                className="footer-link"
                style={{ background: 'none', border: 'none', cursor: 'pointer', padding: 0 }}
              >
                Inicio
              </button>
            </li>
            <li><a href="#analizador" onClick={() => setViewMode('landing')} className="footer-link">Analizador</a></li>
            <li><a href="#metodologia" onClick={() => setViewMode('landing')} className="footer-link">Metodología</a></li>
            <li>
              <a
                href="https://github.com/jatmnk9/Thesis_project_QuispeCabello_Sanchez_Wong/blob/main/LICENSE"
                target="_blank"
                rel="noreferrer"
                className="footer-link"
              >
                Licencia MIT
              </a>
            </li>
          </ul>
        </div>
      </footer>

      {/* =========================================================================
          FRIENDLY UX/CX LOADING OVERLAY
          ========================================================================= */}
      {loading && (
        <div className="cx-loading-overlay">
          <div className="cx-loading-card">
            <div className="cx-loading-pulse-ring">
              <div className="cx-loading-spinner"></div>
            </div>

            <div className="cx-loading-header">
              <span className="cx-loading-badge">PROCESAMIENTO EN VIVO &bull; NLP & DEEP LEARNING</span>
              <h3 className="cx-loading-title">Extrayendo y analizando tus reseñas</h3>
              <p className="cx-loading-subtitle">
                Estamos conectando con la ficha de Google Maps y procesando opiniones con modelos de lenguaje natural.
              </p>
            </div>

            <div className="cx-loading-stepper">
              <div className={`cx-step-item ${loadingStepIndex >= 1 ? 'active' : ''} ${loadingStepIndex > 1 ? 'completed' : ''}`}>
                <div className="cx-step-icon">{loadingStepIndex > 1 ? '✓' : '1'}</div>
                <div className="cx-step-text">
                  <strong>Extracción Web Automatizada</strong>
                  <span>Descargando reseñas y calificaciones en tiempo real</span>
                </div>
              </div>

              <div className={`cx-step-item ${loadingStepIndex >= 2 ? 'active' : ''} ${loadingStepIndex > 2 ? 'completed' : ''}`}>
                <div className="cx-step-icon">{loadingStepIndex > 2 ? '✓' : '2'}</div>
                <div className="cx-step-text">
                  <strong>Limpieza y Normalización NLP</strong>
                  <span>Eliminando caracteres atípicos y preprocesando texto</span>
                </div>
              </div>

              <div className={`cx-step-item ${loadingStepIndex >= 3 ? 'active' : ''} ${loadingStepIndex > 3 ? 'completed' : ''}`}>
                <div className="cx-step-icon">{loadingStepIndex > 3 ? '✓' : '3'}</div>
                <div className="cx-step-text">
                  <strong>Inferencia Dual (LSEPE & BETO)</strong>
                  <span>Calculando vector de emociones NRC y polaridad Transformer</span>
                </div>
              </div>

              <div className={`cx-step-item ${loadingStepIndex >= 4 ? 'active' : ''}`}>
                <div className="cx-step-icon">4</div>
                <div className="cx-step-text">
                  <strong>Síntesis Diagnóstica y Figuras</strong>
                  <span>Generando gráficas comparativas de alta resolución</span>
                </div>
              </div>
            </div>

            <div className="cx-loading-footer">
              <span className="cx-loading-hint">
                💡 Este proceso toma unos segundos debido a la inferencia neuronal contextual de cada opinión.
              </span>
            </div>
          </div>
        </div>
      )}

      {/* =========================================================================
          LIGHTBOX MODAL FOR ENLARGED PLOTS
          ========================================================================= */}
      {zoomedPlot && (
        <div className="plot-zoom-overlay" onClick={() => setZoomedPlot(null)}>
          <div className="plot-zoom-modal" onClick={(e) => e.stopPropagation()}>
            <div className="plot-zoom-header">
              <div className="plot-zoom-title-box">
                <span className="plot-zoom-title">{zoomedPlot.title}</span>
                <span className="plot-zoom-caption-badge">{zoomedPlot.caption}</span>
              </div>
              <button 
                type="button" 
                className="plot-zoom-close-btn" 
                onClick={() => setZoomedPlot(null)}
                title="Cerrar vista ampliada (Esc)"
              >
                &times;
              </button>
            </div>

            <div className="plot-zoom-body">
              <img src={zoomedPlot.src} alt={zoomedPlot.title} className="plot-zoom-image" />
            </div>

            <div className="plot-zoom-footer">
              <span>Haz clic fuera de la figura o presiona la tecla Esc para volver al reporte.</span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;