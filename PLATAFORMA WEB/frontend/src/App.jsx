// frontend/src/App.jsx
import React, { useState } from 'react';
import './App.css';
import axios from 'axios';

function App() {
  const [url, setUrl] = useState('');
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleUrlChange = (e) => {
    setUrl(e.target.value);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError('');
    setResults(null);

    try {
      const response = await axios.post('http://localhost:8000/analyze', { url });
      setResults(response.data);
    } catch (err) {
      setError(err.response?.data?.detail || 'Ocurrió un error al procesar la solicitud.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container">
      <header className="site-header minimal">
        <div className="brand">
          <div className="logo" aria-hidden>🧠</div>
          <h1 className="title">Sentiment Studio</h1>
        </div>
      </header>

      {/* Landing / Hero */}
      <section className="hero">
        <div className="hero-content">
          <h2 className="hero-title">Entiende lo que sienten tus usuarios</h2>
          <p className="hero-text">Procesa opiniones desde Google Maps y obtén una visión clara y accionable del sentimiento. Preciso, rápido y listo para producción.</p>
          <div className="hero-actions">
            <a href="#analizar" className="button cta">Comenzar análisis</a>
          </div>
        </div>
        <div className="hero-image">
          <img src="/hero-analytics.svg" alt="Análisis de sentimientos" />
        </div>
      </section>

      <main className="content">
        <form onSubmit={handleSubmit} className="card input-card">
          <label id="analizar" htmlFor="url" className="label">Enlace de Google Maps</label>
          <div className="input-row">
            <input
              id="url"
              type="url"
              value={url}
              onChange={handleUrlChange}
              placeholder="https://maps.google.com/..."
              required
              className="input"
            />
            <button type="submit" disabled={loading} className="button">
              {loading ? 'Analizando…' : 'Analizar'}
            </button>
          </div>
          <p className="hint">Pega el enlace de la ficha de la empresa desde Google Maps.</p>
        </form>

        {error && <div className="alert error">{error}</div>}

        {results && (
          <div className="grid">
            <section className="card">
              <div className="section-header">
                <h2>Lexicón</h2>
                <span className="badge">{results.lexicon_analysis?.length || 0} reseñas</span>
              </div>
              <div className="plots">
                {Object.keys(results.lexicon_plots).map((key) => (
                  <figure className="plot" key={key}>
                    <img
                      src={`data:image/png;base64,${results.lexicon_plots[key]}`}
                      alt={`Gráfico de ${key}`}
                    />
                    <figcaption>{key.replace(/_/g, ' ')}</figcaption>
                  </figure>
                ))}
              </div>
            </section>

            <section className="card">
              <div className="section-header">
                <h2>BETO</h2>
                <span className="badge">{results.beto_analysis?.length || 0} reseñas</span>
              </div>
              <div className="plots">
                {Object.keys(results.beto_plots).map((key) => (
                  <figure className="plot" key={key}>
                    <img
                      src={`data:image/png;base64,${results.beto_plots[key]}`}
                      alt={`Gráfico de ${key}`}
                    />
                    <figcaption>{key.replace(/_/g, ' ')}</figcaption>
                  </figure>
                ))}
              </div>
            </section>
          </div>
        )}
      </main>
      {/* Footer removed per request */}
    </div>
  );
}

export default App;