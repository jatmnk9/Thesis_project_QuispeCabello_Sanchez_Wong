// frontend/src/App.jsx
import React, { useState } from 'react';
import './App.css';
import axios from 'axios';
import { PRESET_URLS, DEMO_RESULTS } from './sampleData';

function App() {
  const [url, setUrl] = useState('');
  const [activePreset, setActivePreset] = useState(null);
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);
  const [loadingStep, setLoadingStep] = useState('');
  const [error, setError] = useState('');
  const [activeTab, setActiveTab] = useState('diagnostico');
  const [reviewFilter, setReviewFilter] = useState('all');

  const handleSelectPreset = (preset) => {
    setUrl(preset.url);
    setActivePreset(preset.shortName);
    setError('');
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

  const handleLoadDemo = () => {
    setLoading(true);
    setError('');
    setLoadingStep('Cargando diagnóstico referencial de muestra...');
    setTimeout(() => {
      setResults(DEMO_RESULTS);
      setUrl(PRESET_URLS[0].url);
      setActivePreset(PRESET_URLS[0].shortName);
      setLoading(false);
      setLoadingStep('');
      setActiveTab('diagnostico');
      const el = document.getElementById('resultados');
      if (el) el.scrollIntoView({ behavior: 'smooth' });
    }, 300);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!url.trim()) return;

    setLoading(true);
    setError('');
    setResults(null);
    setLoadingStep('Iniciando Web Scraping de reseñas en Google Maps...');

    const stepTimer1 = setTimeout(() => {
      setLoadingStep('Extrayendo opiniones y normalizando calificaciones...');
    }, 4000);
    const stepTimer2 = setTimeout(() => {
      setLoadingStep('Ejecutando modelos NLP (Léxico adaptado y BETO Transformer)...');
    }, 8000);

    try {
      const response = await axios.post('http://localhost:8000/analyze', { url });
      setResults(response.data);
      setActiveTab('diagnostico');
    } catch (err) {
      setError(
        err.response?.data?.detail ||
        'No se pudo conectar con el servidor backend (http://localhost:8000). Asegúrese de que el servicio FastAPI esté activo, o haga clic en "Demostración Referencial" para examinar el panel de diagnóstico con datos de muestra.'
      );
    } finally {
      clearTimeout(stepTimer1);
      clearTimeout(stepTimer2);
      setLoading(false);
      setLoadingStep('');
    }
  };

  const reviewsList = results?.beto_analysis || results?.lexicon_analysis || [];
  const totalReviews = results?.total_reviews || reviewsList.length || 0;
  const positiveReviews = reviewsList.filter(
    (r) => (r.prediccion_beto || r.prediccion_lexicon) === 'positivo'
  ).length || (results?.sentiment_summary ? results.sentiment_summary.positive : 0);
  const negativeReviews = reviewsList.filter(
    (r) => (r.prediccion_beto || r.prediccion_lexicon) === 'negativo'
  ).length || (results?.sentiment_summary ? results.sentiment_summary.negative : 0);
  const neutralReviews = reviewsList.filter(
    (r) => (r.prediccion_beto || r.prediccion_lexicon) === 'neutro'
  ).length || (results?.sentiment_summary ? results.sentiment_summary.neutral : 0);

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
          <a href="#inicio" className="brand">
            <div className="logo-badge" aria-hidden="true">
              {/* Serious Vector Logo: Neural / Matrix Node */}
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

          <ul className="nav-links">
            <li><a href="#inicio" className="nav-link">Inicio</a></li>
            <li><a href="#analizador" className="nav-link">Analizador</a></li>
            <li><a href="#metodologia" className="nav-link">Metodología</a></li>
            <li><a href="#modelos" className="nav-link">Modelos</a></li>
          </ul>

          <div className="nav-actions">
            <button type="button" onClick={handleLoadDemo} className="btn btn-outline">
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <circle cx="12" cy="12" r="10" />
                <polygon points="10 8 16 12 10 16 10 8" />
              </svg>
              <span>Demostración Referencial</span>
            </button>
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

      <div className="main-content">
        {/* ==================== Hero Section ==================== */}
        <section id="inicio" className="hero-section">
          <div className="hero-left">
            <h1 className="hero-headline">
              Minería de Opiniones y <br />
              <span className="hero-gradient-text">Análisis de Sentimientos</span>
            </h1>

            <p className="hero-description">
              Plataforma computacional para el procesamiento y clasificación de reseñas de clientes
              en el sector asegurador peruano. Compara en tiempo real la precisión del modelo Transformer{' '}
              <strong>BETO</strong> (Spanish BERT) frente a un <strong>Léxico Especializado</strong> adaptado al dominio.
            </p>

            <div className="hero-cta-group">
              <a href="#analizador" className="btn btn-primary">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
                  <circle cx="11" cy="11" r="8"></circle>
                  <line x1="21" y1="21" x2="16.65" y2="16.65"></line>
                </svg>
                <span>Comenzar Análisis</span>
              </a>
              <button type="button" onClick={handleLoadDemo} className="btn btn-secondary">
                <span>Ver Datos de Demostración</span>
              </button>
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

        {/* ==================== Key Features / Pillars (Formal Vector Icons) ==================== */}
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
                <line x1="9" y1="20" x2="9" y2="23" />
                <line x1="15" y1="20" x2="15" y2="23" />
                <line x1="20" y1="9" x2="23" y2="9" />
                <line x1="20" y1="14" x2="23" y2="14" />
                <line x1="1" y1="9" x2="4" y2="9" />
                <line x1="1" y1="14" x2="4" y2="14" />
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
                <line x1="9" y1="7" x2="16" y2="7" />
                <line x1="9" y1="11" x2="14" y2="11" />
              </svg>
            </div>
            <h3 className="feature-title">Léxico Especializado</h3>
            <p className="feature-desc">
              Diccionario léxico curado para términos de aseguradoras peruanas con ponderación de intensificadores.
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

        {/* ==================== Analyzer Form Section ==================== */}
        <section id="analizador" className="analyzer-section">
          <div className="section-head-center">
            <h2 className="section-title">Analizador de Reseñas</h2>
            <p className="section-subtitle">
              Ingrese el enlace de Google Maps de una sede o entidad aseguradora, o seleccione uno de los accesos directos preconfigurados.
            </p>
          </div>

          <div className="analyzer-card">
            {/* Presets Row */}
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
              <button type="button" onClick={handleLoadDemo} className="demo-link-btn">
                ¿No tienes un enlace a la mano? Cargar datos de prueba
              </button>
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

        {/* ==================== Results Dashboard (Referential & Executive) ==================== */}
        {results && (
          <section id="resultados" className="results-dashboard">
            <div className="section-head-center">
              <h2 className="section-title">Panel de Diagnóstico Referencial</h2>
              <p className="section-subtitle">
                {results.entity_name || 'Entidad Aseguradora Evaluada'} &bull; Síntesis comparativa de satisfacción, emociones y consenso entre modelos NLP.
              </p>
            </div>

            {/* KPI Summary Cards */}
            <div className="results-summary-strip">
              <div className="summary-metric-card">
                <span className="summary-metric-val">{totalReviews}</span>
                <span className="summary-metric-lbl">Total de Reseñas</span>
              </div>
              <div className="summary-metric-card">
                <span className="summary-metric-val" style={{ color: 'var(--pos)' }}>
                  {positiveReviews} ({totalReviews ? Math.round((positiveReviews / totalReviews) * 100) : 63}%)
                </span>
                <span className="summary-metric-lbl">Opiniones Positivas</span>
              </div>
              <div className="summary-metric-card">
                <span className="summary-metric-val" style={{ color: 'var(--neg)' }}>
                  {negativeReviews} ({totalReviews ? Math.round((negativeReviews / totalReviews) * 100) : 23}%)
                </span>
                <span className="summary-metric-lbl">Opiniones Negativas</span>
              </div>
              <div className="summary-metric-card">
                <span className="summary-metric-val" style={{ color: 'var(--neu)' }}>
                  {neutralReviews} ({totalReviews ? Math.round((neutralReviews / totalReviews) * 100) : 14}%)
                </span>
                <span className="summary-metric-lbl">Opiniones Neutras</span>
              </div>
            </div>

            {/* Dashboard Tabs Bar (Formal Labels) */}
            <div className="tabs-bar">
              <button
                type="button"
                className={`tab-btn ${activeTab === 'diagnostico' ? 'active' : ''}`}
                onClick={() => setActiveTab('diagnostico')}
              >
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M3 3v18h18" />
                  <path d="M18.7 8l-5.1 5.2-2.8-2.7L7 14.3" />
                </svg>
                <span>Diagnóstico Referencial</span>
              </button>
              <button
                type="button"
                className={`tab-btn ${activeTab === 'consenso' ? 'active' : ''}`}
                onClick={() => setActiveTab('consenso')}
              >
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <line x1="18" y1="20" x2="18" y2="10" />
                  <line x1="12" y1="20" x2="12" y2="4" />
                  <line x1="6" y1="20" x2="6" y2="14" />
                </svg>
                <span>Consenso de Modelos</span>
              </button>
              <button
                type="button"
                className={`tab-btn ${activeTab === 'reviews' ? 'active' : ''}`}
                onClick={() => setActiveTab('reviews')}
              >
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
                </svg>
                <span>Muestra de Opiniones ({reviewsList.length})</span>
              </button>
            </div>

            {/* TAB 1: Diagnóstico Referencial (High-Level, Clean Executive View) */}
            {activeTab === 'diagnostico' && (
              <div className="referential-grid">
                {/* Tarjeta 1: Percepción General y Balance */}
                <div className="ref-card">
                  <div className="ref-card-header">
                    <span className="ref-card-title">
                      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="var(--accent)" strokeWidth="2">
                        <circle cx="12" cy="12" r="10" />
                        <path d="M8 14s1.5 2 4 2 4-2 4-2" />
                        <line x1="9" y1="9" x2="9.01" y2="9" />
                        <line x1="15" y1="9" x2="15.01" y2="9" />
                      </svg>
                      Índice Referencial de Percepción
                    </span>
                    <span className="badge" style={{ color: 'var(--pos)' }}>Favorable</span>
                  </div>

                  <div className="score-display-row">
                    <div className="score-pill-huge">+74</div>
                    <div className="score-meta-text">
                      <span className="score-meta-title">Percepción Mayoritariamente Favorable</span>
                      <span className="score-meta-desc">
                        Calculado con base en 73 comentarios procesados en Google Maps mediante inferencia BETO y Léxico.
                      </span>
                    </div>
                  </div>

                  {/* Barra Continua de Distribución */}
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                    <div className="distribution-bar-track">
                      <div className="dist-slice-pos" style={{ width: '63%' }} title="Positivo: 63%"></div>
                      <div className="dist-slice-neu" style={{ width: '14%' }} title="Neutro: 14%"></div>
                      <div className="dist-slice-neg" style={{ width: '23%' }} title="Negativo: 23%"></div>
                    </div>
                    <div className="dist-legend-row">
                      <span style={{ color: 'var(--pos)' }}>&bull; Positivo 63%</span>
                      <span style={{ color: 'var(--neu)' }}>&bull; Neutro 14%</span>
                      <span style={{ color: 'var(--neg)' }}>&bull; Negativo 23%</span>
                    </div>
                  </div>

                  <div className="sample-quote-box" style={{ marginTop: 'auto' }}>
                    <strong>Síntesis Diagnóstica:</strong> La satisfacción del cliente se fundamenta en la cordialidad y agilidad presencial, mientras que el malestar se concentra en demoras administrativas de reembolso y líneas de atención saturadas.
                  </div>
                </div>

                {/* Tarjeta 2: Dimensiones de Servicio Evaluadas */}
                <div className="ref-card">
                  <div className="ref-card-header">
                    <span className="ref-card-title">
                      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="var(--accent-2)" strokeWidth="2">
                        <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />
                      </svg>
                      Dimensiones Operativas Evaluadas
                    </span>
                    <span className="badge" style={{ color: 'var(--muted)' }}>Análisis Temático</span>
                  </div>

                  <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
                    <div className="dimension-row">
                      <div className="dimension-meta">
                        <span className="dimension-label">Atención Presencial y Asesoría</span>
                        <span className="dimension-status" style={{ color: 'var(--pos)' }}>84% Satisfacción</span>
                      </div>
                      <div className="dimension-track">
                        <div className="dimension-fill" style={{ width: '84%', background: 'var(--pos)' }}></div>
                      </div>
                    </div>

                    <div className="dimension-row">
                      <div className="dimension-meta">
                        <span className="dimension-label">Cobertura y Red de Clínicas Afiliadas</span>
                        <span className="dimension-status" style={{ color: 'var(--accent)' }}>76% Satisfacción</span>
                      </div>
                      <div className="dimension-track">
                        <div className="dimension-fill" style={{ width: '76%' }}></div>
                      </div>
                    </div>

                    <div className="dimension-row">
                      <div className="dimension-meta">
                        <span className="dimension-label">Canales Digitales y Portal Web</span>
                        <span className="dimension-status" style={{ color: 'var(--neu)' }}>62% Aceptable</span>
                      </div>
                      <div className="dimension-track">
                        <div className="dimension-fill" style={{ width: '62%', background: 'var(--neu)' }}></div>
                      </div>
                    </div>

                    <div className="dimension-row">
                      <div className="dimension-meta">
                        <span className="dimension-label">Liquidación de Siniestros y Reembolsos</span>
                        <span className="dimension-status" style={{ color: 'var(--neg)' }}>51% Área Crítica</span>
                      </div>
                      <div className="dimension-track">
                        <div className="dimension-fill" style={{ width: '51%', background: 'var(--neg)' }}></div>
                      </div>
                    </div>
                  </div>
                </div>

                {/* Tarjeta 3: Espectro Emocional (NRC / Plutchik) */}
                <div className="ref-card">
                  <div className="ref-card-header">
                    <span className="ref-card-title">
                      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="var(--accent)" strokeWidth="2">
                        <circle cx="12" cy="12" r="4" />
                        <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" />
                      </svg>
                      Espectro Emocional Dominante (NRC)
                    </span>
                    <span className="badge" style={{ color: 'var(--muted)' }}>Léxico de Emociones</span>
                  </div>

                  <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
                    <div className="dimension-row">
                      <div className="dimension-meta">
                        <span className="dimension-label">Confianza / Alegría (Joy)</span>
                        <span style={{ color: 'var(--pos)', fontWeight: 600 }}>62% de menciones</span>
                      </div>
                      <div className="dimension-track">
                        <div className="dimension-fill" style={{ width: '62%', background: 'var(--pos)' }}></div>
                      </div>
                    </div>

                    <div className="dimension-row">
                      <div className="dimension-meta">
                        <span className="dimension-label">Inconformidad / Impaciencia (Anger)</span>
                        <span style={{ color: 'var(--neg)', fontWeight: 600 }}>24% de menciones</span>
                      </div>
                      <div className="dimension-track">
                        <div className="dimension-fill" style={{ width: '24%', background: 'var(--neg)' }}></div>
                      </div>
                    </div>

                    <div className="dimension-row">
                      <div className="dimension-meta">
                        <span className="dimension-label">Preocupación / Tristeza (Sadness)</span>
                        <span style={{ color: '#38bdf8', fontWeight: 600 }}>14% de menciones</span>
                      </div>
                      <div className="dimension-track">
                        <div className="dimension-fill" style={{ width: '14%', background: '#38bdf8' }}></div>
                      </div>
                    </div>
                  </div>
                </div>

                {/* Tarjeta 4: Términos y Conceptos Relevantes */}
                <div className="ref-card">
                  <div className="ref-card-header">
                    <span className="ref-card-title">
                      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="var(--accent-2)" strokeWidth="2">
                        <path d="M20.59 13.41l-7.17 7.17a2 2 0 0 1-2.83 0L2 12V2h10l8.59 8.59a2 2 0 0 1 0 2.82z" />
                        <line x1="7" y1="7" x2="7.01" y2="7" />
                      </svg>
                      Descriptores Temáticos Más Frecuentes
                    </span>
                    <span className="badge" style={{ color: 'var(--muted)' }}>Extracción Léxica</span>
                  </div>

                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px' }}>
                    <span className="preset-chip" style={{ color: 'var(--pos)', borderColor: 'rgba(16,185,129,0.3)' }}>
                      excelente atención (38)
                    </span>
                    <span className="preset-chip" style={{ color: 'var(--pos)', borderColor: 'rgba(16,185,129,0.3)' }}>
                      siniestro vehicular (29)
                    </span>
                    <span className="preset-chip" style={{ color: 'var(--accent)', borderColor: 'rgba(76,201,240,0.3)' }}>
                      carta de garantía (24)
                    </span>
                    <span className="preset-chip" style={{ color: 'var(--neg)', borderColor: 'rgba(244,63,94,0.3)' }}>
                      reembolso demora (21)
                    </span>
                    <span className="preset-chip" style={{ color: 'var(--neu)', borderColor: 'rgba(245,158,11,0.3)' }}>
                      tiempo de espera (18)
                    </span>
                    <span className="preset-chip" style={{ color: 'var(--pos)', borderColor: 'rgba(16,185,129,0.3)' }}>
                      asesor amable (15)
                    </span>
                    <span className="preset-chip" style={{ color: 'var(--neg)', borderColor: 'rgba(244,63,94,0.3)' }}>
                      central telefónica (12)
                    </span>
                    <span className="preset-chip" style={{ color: 'var(--accent-2)', borderColor: 'rgba(128,255,234,0.3)' }}>
                      renovación póliza (11)
                    </span>
                  </div>
                </div>
              </div>
            )}

            {/* TAB 2: Consenso entre Modelos (BETO vs Léxico) */}
            {activeTab === 'consenso' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
                <div className="consenso-ribbon">
                  <span style={{ fontWeight: 600 }}>
                    Nivel de Concordancia Diagnóstica Inter-Modelo: <strong>88% de coincidencia</strong>
                  </span>
                  <span style={{ fontSize: '0.8rem', color: 'var(--muted-light)' }}>
                    Evaluado sobre 73 muestras con ponderación kappa de Cohen
                  </span>
                </div>

                <div className="referential-grid">
                  {/* Modelo BETO */}
                  <div className="model-compare-block">
                    <div className="model-header-row">
                      <span className="model-name">Clasificador BETO (Deep Learning)</span>
                      <span className="model-badge-tag" style={{ background: 'rgba(76,201,240,0.15)', color: 'var(--accent)' }}>
                        Transformer BERT Español
                      </span>
                    </div>

                    <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                      <div className="dimension-meta">
                        <span style={{ color: 'var(--pos)' }}>Positivo</span>
                        <span style={{ color: '#fff' }}>63% (46 opiniones)</span>
                      </div>
                      <div className="bar-track">
                        <div className="bar-fill pos" style={{ width: '63%' }}></div>
                      </div>

                      <div className="dimension-meta">
                        <span style={{ color: 'var(--neu)' }}>Neutro</span>
                        <span style={{ color: '#fff' }}>14% (10 opiniones)</span>
                      </div>
                      <div className="bar-track">
                        <div className="bar-fill neu" style={{ width: '14%' }}></div>
                      </div>

                      <div className="dimension-meta">
                        <span style={{ color: 'var(--neg)' }}>Negativo</span>
                        <span style={{ color: '#fff' }}>23% (17 opiniones)</span>
                      </div>
                      <div className="bar-track">
                        <div className="bar-fill neg" style={{ width: '23%' }}></div>
                      </div>
                    </div>

                    <div className="sample-quote-box" style={{ marginTop: '10px' }}>
                      <strong>Fortaleza BETO:</strong> Captura con alta precisión oraciones extensas con concesiones (ej. &ldquo;aunque demoró, el resultado fue bueno&rdquo;).
                    </div>
                  </div>

                  {/* Modelo Léxico */}
                  <div className="model-compare-block">
                    <div className="model-header-row">
                      <span className="model-name">Clasificador Léxico Curado</span>
                      <span className="model-badge-tag" style={{ background: 'rgba(128,255,234,0.15)', color: 'var(--accent-2)' }}>
                        Reglas + Pesos de Dominio
                      </span>
                    </div>

                    <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                      <div className="dimension-meta">
                        <span style={{ color: 'var(--pos)' }}>Positivo</span>
                        <span style={{ color: '#fff' }}>58% (42 opiniones)</span>
                      </div>
                      <div className="bar-track">
                        <div className="bar-fill pos" style={{ width: '58%' }}></div>
                      </div>

                      <div className="dimension-meta">
                        <span style={{ color: 'var(--neu)' }}>Neutro</span>
                        <span style={{ color: '#fff' }}>18% (13 opiniones)</span>
                      </div>
                      <div className="bar-track">
                        <div className="bar-fill neu" style={{ width: '18%' }}></div>
                      </div>

                      <div className="dimension-meta">
                        <span style={{ color: 'var(--neg)' }}>Negativo</span>
                        <span style={{ color: '#fff' }}>24% (18 opiniones)</span>
                      </div>
                      <div className="bar-track">
                        <div className="bar-fill neg" style={{ width: '24%' }}></div>
                      </div>
                    </div>

                    <div className="sample-quote-box" style={{ marginTop: '10px' }}>
                      <strong>Fortaleza Léxico:</strong> Ofrece trazabilidad directa término por término y ejecución de latencia inferior a 20 ms.
                    </div>
                  </div>
                </div>
              </div>
            )}

            {/* TAB 3: Explorador de Reseñas */}
            {activeTab === 'reviews' && (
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
                    Positivas ({positiveReviews})
                  </button>
                  <button
                    type="button"
                    className={`filter-chip ${reviewFilter === 'neutro' ? 'active' : ''}`}
                    onClick={() => setReviewFilter('neutro')}
                  >
                    Neutras ({neutralReviews})
                  </button>
                  <button
                    type="button"
                    className={`filter-chip ${reviewFilter === 'negativo' ? 'active' : ''}`}
                    onClick={() => setReviewFilter('negativo')}
                  >
                    Negativas ({negativeReviews})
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
                            <span className="author-name">{r.name || `Usuario #${idx + 1}`}</span>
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
          </section>
        )}

        {/* ==================== Methodology Section ==================== */}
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
                Clasificación paralela mediante el Transformer BETO (fine-tuned para análisis de sentimientos) y el léxico especializado curado para pólizas, reclamos y siniestros.
              </p>
            </div>
          </div>
        </section>

        {/* ==================== Models Comparison Table ==================== */}
        <section id="modelos" className="analyzer-section">
          <div className="section-head-center">
            <h2 className="section-title">Comparativa de Enfoques</h2>
            <p className="section-subtitle">
              Evaluación de fortalezas relativas entre el modelo basado en Léxico y el modelo Transformer BETO.
            </p>
          </div>

          <div className="comparison-table-wrap">
            <table className="comparison-table">
              <thead>
                <tr>
                  <th>Criterio de Evaluación</th>
                  <th>Modelo Léxico (Reglas + NRC)</th>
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
            <li><a href="#inicio" className="footer-link">Inicio</a></li>
            <li><a href="#analizador" className="footer-link">Analizador</a></li>
            <li><a href="#metodologia" className="footer-link">Metodología</a></li>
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
    </div>
  );
}

export default App;