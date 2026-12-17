
import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import {
  BookOpen,
  BrainCircuit,
  Search,
  Sparkles,
  FileText,
  RefreshCw,
  ArrowRight,
  Microscope,
  Layers3,
  MessageSquareText,
  Clock3,
  ExternalLink,
} from "lucide-react";
import "./App.css";

// Uses the deployed backend URL when available.
// Otherwise, uses your local backend.
const API_URL = (
  import.meta.env.VITE_API_URL || "http://127.0.0.1:8000"
).replace(/\/$/, "");

const exampleTopics = [
  "Artificial Intelligence",
  "Large Language Models",
  "Robotics",
  "Natural Language Processing",
  "Medical Imaging",
  "Computer Vision",
];

function App() {
  const [topic, setTopic] = useState("");
  const [question, setQuestion] = useState("");
  const [topics, setTopics] = useState([]);
  const [answer, setAnswer] = useState("");
  const [sources, setSources] = useState([]);
  const [discoveryResult, setDiscoveryResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [discovering, setDiscovering] = useState(false);
  const [error, setError] = useState("");
  const [activeTab, setActiveTab] = useState("answer");
  const [selectedTopic, setSelectedTopic] = useState("");

  useEffect(() => {
    fetchTopics();
  }, []);

  async function fetchTopics() {
    try {
      const response = await fetch(`${API_URL}/api/topics`);

      if (!response.ok) {
        throw new Error("Could not load collections.");
      }

      const data = await response.json();
      setTopics(data.topics || []);
    } catch (err) {
      console.error("Topic loading error:", err);
    }
  }

  function selectTopic(value) {
    setTopic(value);
    setSelectedTopic(value);
    setAnswer("");
    setSources([]);
    setDiscoveryResult(null);
    setError("");
  }

  async function handleDiscover(event) {
    if (event) event.preventDefault();

    const cleanTopic = topic.trim();

    if (!cleanTopic) {
      setError("Please enter a research topic first.");
      return;
    }

    setDiscovering(true);
    setError("");
    setAnswer("");
    setSources([]);
    setDiscoveryResult(null);
    setSelectedTopic(cleanTopic);

    try {
      const response = await fetch(`${API_URL}/api/discover`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          topic: cleanTopic,
          max_papers: 80,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Paper discovery failed.");
      }

      setDiscoveryResult(data);
      setSelectedTopic(cleanTopic);

      await fetchTopics();
    } catch (err) {
      setError(
        err.message || "Unable to discover papers. Please try again."
      );
    } finally {
      setDiscovering(false);
    }
  }

  async function handleAsk(event) {
    if (event) event.preventDefault();

    if (!selectedTopic) {
      setError(
        "Please search for a research topic and select a collection first."
      );
      return;
    }

    if (!question.trim()) {
      setError("Please enter your research question.");
      return;
    }

    setLoading(true);
    setError("");
    setAnswer("");
    setSources([]);
    setActiveTab("answer");

    try {
      const response = await fetch(`${API_URL}/api/ask`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          topic: selectedTopic,
          question: question.trim(),
          top_k: 5,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Could not generate an answer.");
      }

      setAnswer(data.answer || "");
      setSources(data.sources || []);
    } catch (err) {
      setError(
        err.message || "Something went wrong. Please try again."
      );
    } finally {
      setLoading(false);
    }
  }

  function handleTopicKeyDown(event) {
    if (event.key === "Enter") {
      event.preventDefault();
      handleDiscover(event);
    }
  }

  return (
    <div className="app">
      {/* Navigation */}
      <nav className="navbar">
        <a className="brand" href="/">
          <span className="brand-icon">
            <BrainCircuit size={25} />
          </span>

          <span>
            Research<span className="brand-highlight">GPT</span>
          </span>
        </a>

        <div className="nav-links">
          <a href="#topic-search">Explore</a>
          <a href="#collections">Collections</a>
          <a href="#research-assistant">Research Assistant</a>
        </div>

        <div className="nav-status">
          <span className="status-dot"></span>
          AI Research Workspace
        </div>
      </nav>

      {/* Hero */}
      <header className="hero" id="topic-search">
        <div className="hero-glow hero-glow-one"></div>
        <div className="hero-glow hero-glow-two"></div>

        <div className="hero-content">
          <div className="eyebrow">
            <Sparkles size={15} />
            YOUR AI-POWERED RESEARCH PARTNER
          </div>

          <h1>
            Research smarter.
            <br />
            <span>Discover what matters.</span>
          </h1>

          <p className="hero-description">
            Explore academic research, discover scientific papers, and get
            evidence-based answers to your research questions.
          </p>

          <form className="topic-search-form" onSubmit={handleDiscover}>
            <div className="topic-search-box">
              <Search size={22} className="topic-search-icon" />

              <input
                type="text"
                value={topic}
                onChange={(event) => setTopic(event.target.value)}
                onKeyDown={handleTopicKeyDown}
                placeholder="What do you want to research today?"
                aria-label="Research topic"
              />

              <button
                type="submit"
                className="topic-search-button"
                disabled={discovering}
              >
                {discovering ? (
                  <>
                    <RefreshCw size={17} className="spin" />
                    Searching
                  </>
                ) : (
                  <>
                    Search Topic
                    <ArrowRight size={17} />
                  </>
                )}
              </button>
            </div>
          </form>

          <div className="topic-suggestions">
            <span>Popular topics:</span>

            {exampleTopics.map((item) => (
              <button
                type="button"
                key={item}
                onClick={() => selectTopic(item)}
                className={
                  topic === item ? "suggestion active" : "suggestion"
                }
              >
                {item}
              </button>
            ))}
          </div>

          {discovering && (
            <div className="discovery-progress">
              <RefreshCw size={17} className="spin" />
              Discovering papers and building your research collection.
              This may take a few minutes.
            </div>
          )}
        </div>
      </header>

      {/* Error */}
      {error && (
        <div className="error-message">
          <span>{error}</span>

          <button
            onClick={() => setError("")}
            aria-label="Dismiss error"
          >
            ×
          </button>
        </div>
      )}

      {/* Discovery result */}
      {discoveryResult && (
        <section className="discovery-success">
          <div className="success-icon">
            <BookOpen size={23} />
          </div>

          <div>
            <h3>Research collection created!</h3>

            <p>
              {discoveryResult.topic || selectedTopic} is ready.
              {discoveryResult.total_papers != null &&
                ` ${discoveryResult.total_papers} papers discovered.`}
            </p>
          </div>
        </section>
      )}

      {/* Collections */}
      <section className="content-section" id="collections">
        <div className="section-heading">
          <div>
            <div className="section-eyebrow">
              YOUR RESEARCH LIBRARY
            </div>

            <h2>Research Collections</h2>

            <p>
              Continue exploring your previously indexed research topics.
            </p>
          </div>

          <button
            className="icon-button"
            onClick={fetchTopics}
            title="Refresh collections"
          >
            <RefreshCw size={18} />
          </button>
        </div>

        {topics.length > 0 ? (
          <div className="collection-grid">
            {topics.map((item, index) => {
              const collectionTopic =
                typeof item === "string"
                  ? item
                  : item.topic || item.name;

              const paperCount =
                typeof item === "object"
                  ? item.total_papers
                  : null;

              return (
                <button
                  className={`collection-card ${
                    selectedTopic.toLowerCase() ===
                    collectionTopic?.toLowerCase()
                      ? "selected"
                      : ""
                  }`}
                  key={collectionTopic || index}
                  onClick={() => selectTopic(collectionTopic)}
                >
                  <div className="collection-icon">
                    <Layers3 size={21} />
                  </div>

                  <div className="collection-info">
                    <h3>{collectionTopic}</h3>

                    <p>
                      {paperCount != null
                        ? `${paperCount} research papers`
                        : "Research collection"}
                    </p>
                  </div>

                  <ArrowRight
                    size={18}
                    className="collection-arrow"
                  />
                </button>
              );
            })}
          </div>
        ) : (
          <div className="empty-collections">
            <BookOpen size={28} />

            <h3>No research collections yet</h3>

            <p>
              Search for a topic above to create your first collection.
            </p>
          </div>
        )}
      </section>

      {/* Research assistant */}
      <section className="assistant-section" id="research-assistant">
        <div className="assistant-heading">
          <div className="assistant-symbol">
            <Microscope size={25} />
          </div>

          <div>
            <div className="section-eyebrow">
              ASK YOUR RESEARCH LIBRARY
            </div>

            <h2>Research Assistant</h2>

            <p>
              Ask questions and get answers grounded in academic papers.
            </p>
          </div>
        </div>

        <div className="research-panel">
          <div className="selected-topic-bar">
            <span className="selected-topic-label">
              SELECTED COLLECTION
            </span>

            {selectedTopic ? (
              <span className="selected-topic-value">
                <span className="status-dot"></span>
                {selectedTopic}
              </span>
            ) : (
              <span className="no-topic">
                Choose a collection to begin
              </span>
            )}
          </div>

          <form className="question-form" onSubmit={handleAsk}>
            <label htmlFor="research-question">
              Your research question
            </label>

            <textarea
              id="research-question"
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              placeholder="For example: What are the latest approaches for detecting small objects?"
              rows={3}
            />

            <div className="question-actions">
              <span className="question-hint">
                <Sparkles size={14} />
                Answers are generated using your indexed papers.
              </span>

              <button
                type="submit"
                className="ask-button"
                disabled={loading || !selectedTopic}
              >
                {loading ? (
                  <>
                    <RefreshCw size={17} className="spin" />
                    Generating...
                  </>
                ) : (
                  <>
                    <Sparkles size={17} />
                    Ask ResearchGPT
                  </>
                )}
              </button>
            </div>
          </form>
        </div>
      </section>

      {/* Results */}
      {(answer || sources.length > 0) && (
        <section className="results-section">
          <div className="section-heading results-title">
            <div>
              <div className="section-eyebrow">
                YOUR RESEARCH OUTPUT
              </div>

              <h2>Research Results</h2>

              <p>
                AI-generated insights grounded in academic papers.
              </p>
            </div>
          </div>

          <div className="result-tabs">
            <button
              className={
                activeTab === "answer"
                  ? "result-tab active"
                  : "result-tab"
              }
              onClick={() => setActiveTab("answer")}
            >
              <MessageSquareText size={17} />
              AI Answer
            </button>

            <button
              className={
                activeTab === "sources"
                  ? "result-tab active"
                  : "result-tab"
              }
              onClick={() => setActiveTab("sources")}
            >
              <FileText size={17} />
              Sources ({sources.length})
            </button>
          </div>

          {activeTab === "answer" && (
            <div className="answer-card">
              <div className="answer-card-heading">
                <div className="answer-icon">
                  <Sparkles size={20} />
                </div>

                <div>
                  <h3>ResearchGPT Answer</h3>
                  <p>
                    Generated from your research collection
                  </p>
                </div>
              </div>

              <div className="markdown-answer">
                <ReactMarkdown>{answer}</ReactMarkdown>
              </div>
            </div>
          )}

          {activeTab === "sources" && (
            <div className="sources-list">
              {sources.length > 0 ? (
                sources.map((source, index) => {
                  const paperUrl = source.url || source.paper_url;

                  return (
                    <article
                      className="source-card"
                      key={source.paper_id || paperUrl || index}
                    >
                      <div className="source-number">
                        {index + 1}
                      </div>

                      <div className="source-details">
                        <h3>
                          {source.title || "Untitled research paper"}
                        </h3>

                        <div className="source-meta">
                          {source.published && (
                            <span>
                              <Clock3 size={14} />
                              {source.published}
                            </span>
                          )}

                          {source.section && (
                            <span>{source.section}</span>
                          )}
                        </div>

                        {source.text && (
                          <p>{source.text.slice(0, 450)}...</p>
                        )}

                        {paperUrl && (
                          <a
                            href={paperUrl}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="paper-link"
                          >
                            View research paper
                            <ExternalLink size={14} />
                          </a>
                        )}
                      </div>
                    </article>
                  );
                })
              ) : (
                <p className="no-sources">
                  No sources were returned.
                </p>
              )}
            </div>
          )}
        </section>
      )}

      {/* Footer */}
      <footer className="footer">
        <div className="footer-brand">
          <BrainCircuit size={20} />
          ResearchGPT
        </div>

        <p>
          Making academic research easier to explore and understand.
        </p>
      </footer>
    </div>
  );
}

export default App;
