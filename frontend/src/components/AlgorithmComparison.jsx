import { useEffect, useState } from "react";
const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:5000";

function AlgorithmComparison() {
  const [models, setModels] = useState([]);
  const [bestModel, setBestModel] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    fetch(`${API_URL}/api/models`)
      .then((response) => {
        if (!response.ok) {
          throw new Error("Failed to load model results");
        }

        return response.json();
      })
      .then((data) => {
        setModels(data.models || []);
        setBestModel(data.best_model || null);
      })
      .catch((err) => {
        setError(err.message);
      })
      .finally(() => {
        setLoading(false);
      });
  }, []);

  if (loading) {
    return (
      <section className="comparison-section">
        <div className="comparison-card comparison-loading">
          <div className="comparison-header">
            <div>
              <span className="comparison-label">
                MODEL EVALUATION
              </span>

              <h2>Algorithm Comparison</h2>

              <p>
                Comparing the machine learning and deep learning
                models used for fake news detection.
              </p>
            </div>
          </div>

          <div className="comparison-loading-text">
            Loading model evaluation results...
          </div>
        </div>
      </section>
    );
  }

  if (error) {
    return (
      <section className="comparison-section">
        <div className="comparison-card comparison-error">
          <span className="comparison-label">
            MODEL EVALUATION
          </span>

          <h2>Algorithm Comparison</h2>

          <p>
            Unable to load model evaluation results.
          </p>

          <small>{error}</small>
        </div>
      </section>
    );
  }

  return (
    <section className="comparison-section">

      <div className="comparison-card">

        <div className="comparison-header">

          <div>
            <span className="comparison-label">
              MODEL EVALUATION
            </span>

            <h2>Algorithm Comparison</h2>

            <p>
              Performance comparison of machine learning and
              deep learning algorithms.
            </p>
          </div>

          <div className="model-count">
            {models.length} Models
          </div>

        </div>


        {bestModel && (
          <div className="best-model">

            <div className="best-model-icon">
              🏆
            </div>

            <div className="best-model-info">

              <span>
                BEST PERFORMING MODEL
              </span>

              <h3>
                {bestModel.name}
              </h3>

              <p>
                {bestModel.type} • {bestModel.feature_extraction}
              </p>

            </div>

            <div className="best-model-score">

              <strong>
                {bestModel.accuracy.toFixed(2)}%
              </strong>

              <span>
                Accuracy
              </span>

            </div>

          </div>
        )}


        <div className="model-table">

          <div className="model-table-header">
            <span>Algorithm</span>
            <span>Type</span>
            <span>Accuracy</span>
            <span>F1 Score</span>
          </div>


          {models.map((model, index) => (

            <div
              className={`model-row ${
                model.best ? "best-row" : ""
              }`}
              key={index}
            >

              <div className="algorithm-name">

                <div className="algorithm-number">
                  {index + 1}
                </div>

                <div>
                  <strong>
                    {model.name}
                  </strong>

                  <small>
                    {model.feature_extraction}
                  </small>
                </div>

                {model.best && (
                  <span className="best-badge">
                    BEST
                  </span>
                )}

              </div>


              <div className="model-type">
                {model.type}
              </div>


              <div className="metric-cell">

                <div className="metric-value">
                  {model.accuracy.toFixed(2)}%
                </div>

                <div className="metric-bar">
                  <div
                    className="metric-fill accuracy-fill"
                    style={{
                      width: `${model.accuracy}%`,
                    }}
                  />
                </div>

              </div>


              <div className="metric-cell">

                <div className="metric-value">
                  {model.f1_score !== null
                    ? `${model.f1_score.toFixed(2)}%`
                    : "N/A"}
                </div>

                {model.f1_score !== null && (
                  <div className="metric-bar">
                    <div
                      className="metric-fill f1-fill"
                      style={{
                        width: `${model.f1_score}%`,
                      }}
                    />
                  </div>
                )}

              </div>

            </div>

          ))}

        </div>


        <div className="metrics-grid">

          {models.map((model, index) => (

            <div
              className="metric-summary"
              key={index}
            >

              <div className="metric-summary-title">
                {model.short_name}
              </div>

              <div className="metric-summary-value">
                {model.accuracy.toFixed(2)}%
              </div>

              <div className="metric-summary-label">
                Test Accuracy
              </div>

              <div className="summary-details">

                <span>
                  Precision:
                  {" "}
                  {model.precision !== null
                    ? `${model.precision.toFixed(2)}%`
                    : "N/A"}
                </span>

                <span>
                  Recall:
                  {" "}
                  {model.recall !== null
                    ? `${model.recall.toFixed(2)}%`
                    : "N/A"}
                </span>

                <span>
                  F1:
                  {" "}
                  {model.f1_score !== null
                    ? `${model.f1_score.toFixed(2)}%`
                    : "N/A"}
                </span>

              </div>

            </div>

          ))}

        </div>


        <div className="comparison-note">

          <strong>Evaluation Summary:</strong>

          {" "}
          TF-IDF with Logistic Regression currently provides
          the strongest performance on the available test
          dataset, achieving 81.25% accuracy.

        </div>

      </div>

    </section>
  );
}

export default AlgorithmComparison;