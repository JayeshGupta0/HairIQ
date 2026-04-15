import { useState } from "react";

const API = "http://localhost:8000";

const OPTIONS = {
  face_shape  : ["Heart", "Diamond", "Oval", "Round", "Square"],
  hair_type   : ["Curly", "Wavy", "Straight"],
  hair_length : ["Short", "Medium", "Long"],
  age_group   : ["Teen", "Adult", "Senior"],
  hair_volume : ["Low", "Medium", "High"],
};

const LABELS = {
  face_shape  : "Face Shape",
  hair_type   : "Hair Type",
  hair_length : "Hair Length",
  age_group   : "Age Group",
  hair_volume : "Hair Volume",
};

const ICONS = {
  face_shape  : "💎",
  hair_type   : "🌀",
  hair_length : "📏",
  age_group   : "🧬",
  hair_volume : "🌊",
};

const AVAILABLE_HAIRCUTS = [
  "Layered Cut",
  "Bob Cut",
  "Curtain Bangs",
  "Curly Layers",
  "Shag Cut",
  "Feather Cut",
  "Long Waves",
  "Side Bangs",
  "Blunt Cut",
  "Pixie Cut",
  "Step Cut",
  "Wolf Cut"
];

const CONFIDENCE_COLOR = (c) => {
  if (c >= 0.85) return "#10b981"; // Emerald
  if (c >= 0.65) return "#f59e0b"; // Amber
  return "#ef4444"; // Red
};

export default function App() {
  const [page, setPage] = useState("home"); // "home" | "app"

  const [form, setForm] = useState({
    face_shape  : "",
    hair_type   : "",
    hair_length : "",
    age_group   : "",
    hair_volume : "",
  });

  const [result,  setResult]  = useState(null);
  const [loading, setLoading] = useState(false);
  const [error,   setError]   = useState(null);

  const isComplete = Object.values(form).every(Boolean);

  const handleChange = (field, val) => {
    setForm((f) => ({ ...f, [field]: val }));
    setResult(null);
    setError(null);
  };

  const handleBack = () => {
    setPage("home");
    setResult(null);
  };

  const handleSubmit = async () => {
    if (!isComplete) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const res = await fetch(`${API}/predict`, {
        method : "POST",
        headers: { "Content-Type": "application/json" },
        body   : JSON.stringify(form),
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Server error");
      }
      setResult(await res.json());
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app">
      {/* ── BG elements ── */}
      <div className="bg-gradient bg-gradient-1" />
      <div className="bg-gradient bg-gradient-2" />

      {page === "home" ? (
        <div className="container landing-container">
          <header className="header" style={{ marginBottom: 0 }}>
            <div className="logo" style={{ transform: "scale(1.2)", marginBottom: "32px" }}>
              ✦ HairIQ
            </div>
            <h1 className="headline" style={{ fontSize: "clamp(48px, 6vw, 64px)" }}>
              Discover Your Perfect Style
            </h1>
            <p className="subline" style={{ maxWidth: "600px", margin: "24px auto 48px", fontSize: "18px", lineHeight: "1.6" }}>
              HairIQ is an intelligent haircut recommendation engine. By analyzing your unique profile—including face shape, hair texture, and volume—our machine learning model maps you to the most flattering foundational hairstyles.
            </p>
            <button className="btn-predict btn-launch" onClick={() => setPage("app")}>
              Launch AI Recommender →
            </button>
          </header>

          <div className="card features-card">
            <h2 className="ref-title" style={{ fontSize: "24px", marginBottom: "32px", textAlign: "center" }}>
              Styles We Predict & Recommend
            </h2>
            <div className="styles-grid">
              {AVAILABLE_HAIRCUTS.map((cut) => (
                <div className="style-pill" key={cut}>
                  {cut}
                </div>
              ))}
            </div>
            <p className="ref-caption" style={{ textAlign: "center", marginTop: "32px", maxWidth: "800px", margin: "32px auto 0" }}>
              Our models evaluate thousands of real-world permutations to find exactly which of these 12 premium hairstyles will statistically compliment your structural characteristics best.
            </p>
          </div>
          
          <footer className="footer" style={{ marginTop: "80px" }}>
            Clean UI · HairIQ Base System · {new Date().getFullYear()}
          </footer>
        </div>
      ) : (
        <div className="container">
          <button className="btn-back" onClick={handleBack}>
            ← Back to Home
          </button>

          <header className="header">
            <div className="logo">✦ HairIQ Engine</div>
            <h1 className="headline">Refined Hair Recommendations</h1>
            <p className="subline">
              Powered by advanced machine learning models
            </p>
          </header>

          <div className="content-split">
            {/* ── Left Side: Reference Image ── */}
            <div className="left-col">
              <div className="card reference-card">
                <div className="guides-grid">
                  
                  {/* Face Shape Guide */}
                  <div className="guide-box">
                    <h3 className="ref-title">Face Shape Guide</h3>
                    <div className="ref-image-wrapper">
                      <img 
                        src="/face_shapes.png" 
                        alt="Face shape reference diagram" 
                        className="ref-image"
                        onError={(e) => {
                          e.target.onerror = null;
                          e.target.src = "https://via.placeholder.com/600x600.png?text=Please+Add+face_shapes.png";
                        }}
                      />
                    </div>
                    <p className="ref-caption">Identify your face shape profile.</p>
                  </div>

                  {/* Hair Type Guide */}
                  <div className="guide-box">
                    <h3 className="ref-title">Hair Type Guide</h3>
                    <div className="ref-image-wrapper">
                      <img 
                        src="/HAIR TYPES.png" 
                        alt="Hair type reference diagram" 
                        className="ref-image"
                        onError={(e) => {
                          e.target.onerror = null;
                          e.target.src = "https://via.placeholder.com/600x600.png?text=Please+Add+HAIR+TYPES.png";
                        }}
                      />
                    </div>
                    <p className="ref-caption">Identify your natural hair texture.</p>
                  </div>

                </div>
              </div>
            </div>

            {/* ── Right Side: Form ── */}
            <div className="right-col">
              <div className="card form-card">
                <div className="form-grid">
                  {Object.keys(OPTIONS).map((field) => (
                    <div className="field" key={field}>
                      <label className="field-label">
                        {LABELS[field]}
                      </label>
                      <div className="select-wrap">
                        <span className="field-icon">{ICONS[field]}</span>
                        <select
                          id={`sel-${field}`}
                          className={`select ${form[field] ? "selected" : ""}`}
                          value={form[field]}
                          onChange={(e) => handleChange(field, e.target.value)}
                        >
                          <option value="" disabled>
                            Select {LABELS[field]}
                          </option>
                          {OPTIONS[field].map((opt) => (
                            <option key={opt} value={opt}>{opt}</option>
                          ))}
                        </select>
                        <span className="select-arrow">▾</span>
                      </div>
                    </div>
                  ))}
                </div>

                <button
                  id="btn-predict"
                  className={`btn-predict ${loading ? "btn-loading" : ""} ${!isComplete ? "btn-disabled" : ""}`}
                  onClick={handleSubmit}
                  disabled={!isComplete || loading}
                >
                  {loading ? (
                    <>
                      <span className="spinner" /> Analyzing...
                    </>
                  ) : (
                    "Get Recommendation"
                  )}
                </button>

                {error && (
                  <div className="error-box">
                    ⚠️ {error}
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* ── Results ── */}
          {result && (
            <div className="results-container">
              <div className="card result-primary">
                
                <div className="result-main-area">
                  <div className="result-badge">
                    <span
                      className="confidence-dot"
                      style={{ background: CONFIDENCE_COLOR(result.confidence) }}
                    />
                    Primary Recommendation
                  </div>
                  <h2 className="hairstyle-name">{result.ml_prediction}</h2>

                  <div
                    className="confidence-pill"
                    style={{
                      background: `${CONFIDENCE_COLOR(result.confidence)}1A`,
                      borderColor: `${CONFIDENCE_COLOR(result.confidence)}4D`,
                      color: CONFIDENCE_COLOR(result.confidence),
                    }}
                  >
                    {(result.confidence * 100).toFixed(1)}% Match Confidence
                  </div>
                </div>

                {/* Top 3 List */}
                <div className="top3-section">
                  <p className="top3-label">Alternative Options</p>
                  <div className="top3-list">
                    {result.top_3_predictions.map((name, i) => (
                      <div className="top3-item" key={name}>
                        <span className="rank-name">{name}</span>
                        <span className="rank-num">Rank #{i + 1}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          )}

          <footer className="footer">
            Clean UI · HairIQ Base System · {new Date().getFullYear()}
          </footer>
        </div>
      )}
    </div>
  );
}
