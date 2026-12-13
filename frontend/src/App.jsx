import { useState } from "react";
import {
  Search,
  ShieldCheck,
  ShieldAlert,
  Loader2,
  FileText,
  Info,
  RotateCcw,
} from "lucide-react";

import AlgorithmComparison from "./components/AlgorithmComparison";
import "./App.css";
const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:5000";

function App() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const analyzeNews = async () => {
    setError("");
    setResult(null);

    if (!text.trim()) {
      setError("Please enter a news article before analyzing.");
      return;
    }

    if (text.trim().length < 20) {
      setError("Please enter at least 20 characters.");
      return;
    }

    setLoading(true);

    try {
      const response = await fetch(
        "  `${API_URL}/api/predict`,",
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            text: text,
          }),
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.error || "Unable to analyze the article."
        );
      }

      setResult(data);
    } catch (err) {
      setError(
        "Unable to connect to the backend. Make sure Flask is running on port 5000."
      );
    } finally {
      setLoading(false);
    }
  };

  const clearAll = () => {
    setText("");
    setResult(null);
    setError("");
  };

  const getWeightClass = (weight) => {
    return weight >= 0 ? "positive" : "negative";
  };

  return (
    <div className="app">

      {/* NAVBAR */}

      <header className="navbar">

        <div className="brand">

          <div className="brand-icon">
            <ShieldCheck size={24} />
          </div>

          <div>
            <h1>TruthLens</h1>
            <span>
              AI-Powered Fake News Detection
            </span>
          </div>

        </div>

        <div className="status">
          <span className="status-dot"></span>
          System Online
        </div>

      </header>


      <main className="container">

        {/* HERO */}

        <section className="hero">

          <div className="hero-badge">
            <ShieldCheck size={16} />
            NLP + Machine Learning
          </div>

          <h2>
            Detect misinformation
            <span> with confidence.</span>
          </h2>

          <p>
            Analyze a news article using Natural Language
            Processing, TF-IDF, Logistic Regression,
            and explainable AI.
          </p>

        </section>


        {/* NEWS INPUT */}

        <section className="detector-card">

          <div className="section-header">

            <div>
              <h3>
                <FileText size={20} />
                News Article
              </h3>

              <p>
                Paste the complete article text below.
              </p>
            </div>

            {text && (
              <button
                className="clear-button"
                onClick={clearAll}
              >
                <RotateCcw size={16} />
                Clear
              </button>
            )}

          </div>


          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Paste a news article here..."
            disabled={loading}
          />


          <div className="input-footer">

            <span>
              {text.length} characters
            </span>

            <button
              className="analyze-button"
              onClick={analyzeNews}
              disabled={loading}
            >

              {loading ? (
                <>
                  <Loader2
                    size={18}
                    className="spin"
                  />
                  Analyzing...
                </>
              ) : (
                <>
                  <Search size={18} />
                  Analyze Article
                </>
              )}

            </button>

          </div>

        </section>


        {/* ERROR */}

        {error && (
          <div className="error-box">

            <ShieldAlert size={20} />

            <span>
              {error}
            </span>

          </div>
        )}


        {/* PREDICTION RESULTS */}

        {result && (

          <section className="results">

            <div className="result-header">

              <div>

                <span className="result-label">
                  ANALYSIS RESULT
                </span>

                <h2>
                  {result.prediction === "FAKE"
                    ? "Potentially Fake News"
                    : "Likely Real News"}
                </h2>

              </div>


              <div
                className={`result-icon ${
                  result.prediction === "FAKE"
                    ? "fake"
                    : "real"
                }`}
              >

                {result.prediction === "FAKE" ? (
                  <ShieldAlert size={34} />
                ) : (
                  <ShieldCheck size={34} />
                )}

              </div>

            </div>


            {/* CONFIDENCE + PROBABILITY */}

            <div className="result-grid">

              <div className="confidence-card">

                <span className="card-title">
                  Model Confidence
                </span>

                <div className="confidence-value">
                  {(result.confidence * 100).toFixed(2)}%
                </div>

                <div className="confidence-bar">

                  <div
                    className="confidence-fill"
                    style={{
                      width: `${result.confidence * 100}%`,
                    }}
                  ></div>

                </div>

                <p>
                  Based on the TF-IDF Logistic Regression
                  classifier.
                </p>

              </div>


              <div className="probability-card">

                <span className="card-title">
                  Prediction Probability
                </span>


                <div className="probability-row">

                  <div className="probability-label">

                    <span>
                      Fake
                    </span>

                    <strong>
                      {(result.fake_probability * 100).toFixed(2)}%
                    </strong>

                  </div>


                  <div className="probability-track">

                    <div
                      className="fake-fill"
                      style={{
                        width: `${
                          result.fake_probability * 100
                        }%`,
                      }}
                    ></div>

                  </div>

                </div>


                <div className="probability-row">

                  <div className="probability-label">

                    <span>
                      Real
                    </span>

                    <strong>
                      {(result.real_probability * 100).toFixed(2)}%
                    </strong>

                  </div>


                  <div className="probability-track">

                    <div
                      className="real-fill"
                      style={{
                        width: `${
                          result.real_probability * 100
                        }%`,
                      }}
                    ></div>

                  </div>

                </div>

              </div>

            </div>


            {/* LIME EXPLANATION */}

            <div className="explanation-card">

              <div className="explanation-header">

                <div>

                  <h3>
                    <Info size={20} />
                    Explainable AI
                  </h3>

                  <p>
                    Words that influenced the model's
                    prediction.
                  </p>

                </div>

                <span className="lime-badge">
                  LIME
                </span>

              </div>


              <div className="word-list">

                {result.explanation.map(
                  (item, index) => (

                    <div
                      className="word-item"
                      key={index}
                    >

                      <span className="word">
                        {item.word}
                      </span>


                      <div className="weight-container">

                        <div className="weight-bar">

                          <div
                            className={`weight-fill ${getWeightClass(
                              item.weight
                            )}`}
                            style={{
                              width: `${Math.min(
                                Math.abs(item.weight) * 500,
                                100
                              )}%`,
                            }}
                          ></div>

                        </div>


                        <span
                          className={`weight-value ${getWeightClass(
                            item.weight
                          )}`}
                        >

                          {item.weight >= 0
                            ? "+"
                            : ""}

                          {item.weight.toFixed(4)}

                        </span>

                      </div>

                    </div>

                  )
                )}

              </div>


              <div className="explanation-note">

                Positive and negative weights indicate the
                direction of influence on the model's
                decision.

              </div>

            </div>

          </section>

        )}


        {/* =================================================
            ALGORITHM COMPARISON
            ================================================= */}

        <AlgorithmComparison />


      </main>


      {/* FOOTER */}

      <footer>

        <p>
          Fake News Detection System • NLP • Machine Learning
          • Explainable AI
        </p>

      </footer>

    </div>
  );
}

export default App;