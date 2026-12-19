import { ArrowRight, FileText, Moon, Sun } from 'lucide-react';
import BrandMark from './BrandMark';

export default function HomePage({ theme, toggleTheme, onAnalyzeClick, repository, children }) {
  return (
    <div className="ta-home">
      <header className="ta-home-header">
        <a className="ta-home-brand" href="#home" aria-label="TenderAudit home">
          <BrandMark />
        </a>
        <div className="ta-home-actions">
          <button
            type="button"
            className="icon-btn"
            onClick={toggleTheme}
            title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
            aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
          >
            {theme === 'dark' ? <Sun size={18} /> : <Moon size={18} />}
          </button>
          <a className="ta-home-ws-link" href={repository || '#workspace'}>
            {repository ? 'GitHub ↗' : 'Workspace'}
          </a>
        </div>
      </header>

      <main className="ta-home-main">
        <div className="ta-home-hero">
          <div className="ta-doc-stack" aria-hidden="true">
            <div className="ta-doc-sheet ta-doc-sheet-back" />
            <div className="ta-doc-sheet ta-doc-sheet-front">
              <div className="ta-doc-line ta-doc-line-title" />
              <div className="ta-doc-line" />
              <div className="ta-doc-highlight">
                <FileText size={13} />
                <span className="ta-doc-line ta-doc-line-short" />
              </div>
              <div className="ta-doc-line ta-doc-line-mid" />
            </div>
          </div>

          {children ?? (<>
            <h1 className="ta-home-title">Review your tender documents</h1>
            <p className="ta-home-subtitle">
              Extract requirements, verify source clauses and understand changes across documents.
            </p>

            <div className="ta-home-cta">
              <button
                type="button"
                className="ta-btn-home-primary"
                onClick={onAnalyzeClick}
                data-testid="home-analyze-btn"
              >
                Analyze tender
                <ArrowRight size={16} />
              </button>
              <a
                className="ta-btn-home-secondary"
                href="#sample"
                data-testid="home-sample-btn"
              >
                View sample
              </a>
            </div>

            <p className="ta-home-formats">
              PDF · Word · Excel · Images · ZIP
            </p>
          </>)}
        </div>
      </main>
    </div>
  );
}
