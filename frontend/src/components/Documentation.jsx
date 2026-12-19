import { useState } from 'react';
import { BookOpen, Cpu, Target, ChevronRight, ArrowLeft, Terminal, ShieldCheck, Zap } from 'lucide-react';

const DOCS_PAGES = [
  {
    id: 'overview',
    title: 'System Overview',
    icon: <BookOpen size={20} />,
    content: (
      <div className="doc-page">
        <h1>System Overview</h1>
        <p className="lead">TenderAudit extracts and analyzes public procurement notices, government tenders, and general RFPs.</p>
        
        <div className="doc-section">
          <h3>Choosing a review mode</h3>
          <p>Quick review reads supported PDF labels and financial tables locally. Select a requirement to see its page. Full AI analysis also retrieves clauses, extracts specifications and scope, and evaluates configured bidder profiles. Check OCR transcriptions and any conflicting amounts before relying on them.</p>
          <ul className="doc-list">
            <li><strong>Ingestion:</strong> Native PDF text, adaptive OCR, and table recovery.</li>
            <li><strong>Retrieval:</strong> Section-aware chunks indexed for keyword and semantic search.</li>
            <li><strong>Extraction:</strong> Schema-guided output with source citations.</li>
            <li><strong>Evaluation:</strong> Eligibility gates followed by strategic match scoring.</li>
          </ul>
        </div>

        <div className="doc-grid">
          <div className="doc-card-small">
            <ShieldCheck size={24} color="var(--success)" />
            <h4>Source Traceability</h4>
            <p>Extracted values can include citations to the source page and text.</p>
          </div>
          <div className="doc-card-small">
            <Zap size={24} color="#d97706" />
            <h4>Resource-Aware Processing</h4>
            <p>Jobs run through a queue to manage CPU and model memory usage.</p>
          </div>
        </div>
      </div>
    )
  },
  {
    id: 'extraction',
    title: 'Extraction Engine',
    icon: <Cpu size={20} />,
    content: (
      <div className="doc-page">
        <h1>The Extraction Engine</h1>
        <p className="lead">At the core of the platform is a hybrid RAG (Retrieval-Augmented Generation) engine optimized for technical precision.</p>

        <div className="doc-section">
          <h3>Document Ingestion</h3>
          <p>PDF text is read with PyMuPDF. Scanned and hybrid pages are routed through OCR and layout extraction; PP-StructureV3 is the default backend, with Tesseract as a CPU fallback and an optional GPU OCR backend.</p>
        </div>

        <div className="doc-section">
          <h3>Stage 2: Hybrid Retrieval</h3>
          <p>Keyword and embedding retrieval are combined to find both exact terms and semantically related clauses:</p>
          <div className="code-block" style={{ background: '#0c0a09', color: '#22d3ee' }}>
            <Terminal size={14} />
            <span>Score = (0.65 * embedding) + (0.35 * BM25)</span>
          </div>
          <p>Structured table and list chunks receive an additional relevance boost for document questions.</p>
        </div>

        <div className="doc-section">
          <h3>Structured Extraction</h3>
          <p>A locally configured GGUF model extracts technical specifications, scope, tender metadata, EMD terms, eligibility criteria, BOQ items, delivery locations, and compliance flags. Output is validated against Pydantic schemas and grounded in retrieved source text.</p>
        </div>
      </div>
    )
  },
  {
    id: 'pipeline',
    title: 'Pipeline Logic',
    icon: <Terminal size={20} />,
    content: (
      <div className="doc-page">
        <h1>Pipeline Orchestration</h1>
        <p className="lead">Understand the lifecycle of a document from upload to final ranking.</p>

        <div className="doc-section">
          <h3>The Queuing System</h3>
          <p>To ensure system stability, all uploads are handled by a <strong>Sequential Job Worker</strong>. This prevents CPU and VRAM spikes by processing one document at a time while keeping others in a 'Queued' state.</p>
        </div>

        <div className="doc-section">
          <h3>Validation</h3>
          <p>Before results are returned, extracted data is checked against the output schemas and source chunks. JSON repair handles common formatting errors before validation.</p>
        </div>

        <div className="doc-section">
          <h3>Schema Integrity</h3>
          <p>The output retains the original technical-specification and scope fields and adds structured procurement data:</p>
          <ul className="doc-list">
            <li><strong>Technical specifications and scope:</strong> Components, requirements, deliverables, and exclusions.</li>
            <li><strong>Procurement terms:</strong> Tender metadata, EMD exemptions, eligibility, and BOQ.</li>
            <li><strong>Evidence:</strong> Page, clause, quoted text, and optional PDF coordinates.</li>
          </ul>
        </div>
      </div>
    )
  },
  {
    id: 'ranking',
    title: 'Strategic Ranking',
    icon: <Target size={20} />,
    content: (
      <div className="doc-page">
        <h1>Strategic Ranking</h1>
        <p className="lead">The ranking system evaluates extracted tender requirements against a configurable bidder profile.</p>

        <div className="doc-section">
          <h3>Alignment Logic</h3>
          <p>Deterministic gates check turnover, experience, EMD capacity, operating jurisdictions, certifications, and exclusions. Strategic scoring then considers capabilities and overall fit; a disqualified result caps the match score.</p>
        </div>

        <div className="doc-section">
          <h3>Profile Grounding</h3>
          <p>Gate results include pass, fail, or conditional reasons so bidders can review constraints alongside the strategic score.</p>
        </div>
      </div>
    )
  }
];

export default function Documentation({ onBack }) {
  const [activePageId, setActivePageId] = useState('overview');
  
  const activePage = DOCS_PAGES.find(p => p.id === activePageId);

  return (
    <div className="docs-container animate-fade">
      <aside className="docs-sidebar">
        <button className="docs-back" onClick={onBack}>
          <ArrowLeft size={18} />
          Back to Platform
        </button>
        
        <div className="docs-nav">
          <div className="docs-nav-label">Documentation</div>
          {DOCS_PAGES.map(page => (
            <button 
              key={page.id}
              className={`docs-nav-item ${activePageId === page.id ? 'active' : ''}`}
              onClick={() => setActivePageId(page.id)}
            >
              {page.icon}
              {page.title}
              <ChevronRight size={14} className="chevron" />
            </button>
          ))}
        </div>

        <div className="docs-footer">
          <div className="version-tag">Project documentation</div>
        </div>
      </aside>

      <main className="docs-content">
        <div className="docs-inner animate-fade" key={activePageId}>
          {activePage.content}
        </div>
      </main>
    </div>
  );
}
