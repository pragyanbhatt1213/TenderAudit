import { Search, FileText, Award, ChevronRight } from 'lucide-react';
import { useState } from 'react';

export default function Dashboard({ jobs, packages = [], onSelectJob, onSelectPackage, onAnalyzeClick, sortBy, onSortChange }) {
  const [query, setQuery] = useState('');
  const visibleJobs = jobs.filter(job =>
    job.filename?.toLowerCase().includes(query.trim().toLowerCase())
  );
  const visiblePackages = packages.filter(p =>
    (p.title || p.bid_reference || 'Tender Package').toLowerCase().includes(query.trim().toLowerCase())
  );
  return (
    <div className="dashboard-container">
      <div className="dashboard-header">
        <div>
          <h1>Workspace</h1>
          <a href="#sample" style={{ color: 'var(--brand-accent)' }}>View sample analysis</a>
        </div>
        
        <div className="dashboard-controls">
          <div className="dashboard-search">
            <Search size={18} />
            <input type="search" aria-label="Filter by filename" placeholder="Filter by filename" value={query} onChange={event => setQuery(event.target.value)} />
          </div>
          
          <div className="dashboard-filters">
            <span className="filter-label">Sort by</span>
            <div className="filter-toggle">
              <button 
                className={sortBy === 'recency' ? 'active' : ''}
                onClick={() => onSortChange('recency')}
              >
                Date
              </button>
              <button 
                className={sortBy === 'score' ? 'active' : ''}
                onClick={() => onSortChange('score')}
              >
                Match
              </button>
            </div>
          </div>
        </div>
      </div>

      <div className="jobs-grid">
        {visiblePackages.map((pkg, idx) => {
          const pkgDate = pkg.updated_at || pkg.created_at;
          const dateLabel = pkgDate ? new Date(pkgDate).toLocaleDateString() : '';
          const statusLabel = pkg.latest_run_status || (pkg.run_count > 0 ? 'done' : 'draft');
          return (
            <div
              key={pkg.id}
              className={`dashboard-card ${statusLabel === 'failed' ? 'failed' : 'done'} animate-fade`}
              style={{ animationDelay: `${idx * 0.04}s` }}
              onClick={() => onSelectPackage && onSelectPackage(pkg)}
            >
              <div className="card-header">
                <div className="card-type-icon">
                  <FileText size={20} />
                </div>
                <div className={`status-badge ${statusLabel === 'running' ? 'running' : 'done'}`}>
                  {statusLabel}
                </div>
              </div>
              <div className="card-body">
                <h3 className="card-title">{pkg.title || 'Tender Package'}</h3>
                <p className="card-msg">
                  {pkg.bid_reference ? `${pkg.bid_reference} · ` : ''}{pkg.document_count} doc{pkg.document_count === 1 ? '' : 's'} · {pkg.language.toUpperCase()}
                </p>
              </div>
              <div className="card-footer">
                <div className="card-date">{dateLabel || `${pkg.run_count} run${pkg.run_count === 1 ? '' : 's'}`}</div>
                <div className="card-action">
                  <span>Open</span>
                  <ChevronRight size={14} />
                </div>
              </div>
            </div>
          );
        })}
        {jobs.length === 0 && packages.length === 0 ? (
          <div className="empty-grid-state">
            <div className="empty-icon">
              <FileText size={36} />
            </div>
            <h3>No tenders analyzed yet</h3>
            <p>Upload a tender PDF, Word, Excel, image, or ZIP package to begin.</p>
            {onAnalyzeClick && (
              <button type="button" className="ta-btn-home-primary" style={{ marginTop: 12 }} onClick={onAnalyzeClick}>
                Analyze tender
              </button>
            )}
          </div>
        ) : (
          visibleJobs.length === 0 ? <p>No filenames match your search.</p> : visibleJobs.map((job, idx) => (
            <div 
              key={job.job_id} 
              className={`dashboard-card ${job.status} animate-fade`}
              style={{ animationDelay: `${idx * 0.05}s` }}
              onClick={() => onSelectJob(job)}
            >
              <div className="card-header">
                <div className="card-type-icon">
                  <FileText size={20} />
                </div>
                <div className={`status-badge ${job.status}`}>
                  {job.status}
                </div>
              </div>
              
              <div className="card-body">
                <h3 className="card-title">{job.filename}</h3>
                <p className="card-msg">{job.message}</p>
                
                {job.status === 'running' && (
                  <div className="card-progress">
                    <div className="progress-bar">
                      <div className="progress-fill" style={{ width: `${job.progress}%` }}></div>
                    </div>
                    <span className="progress-text">{job.progress}%</span>
                  </div>
                )}
              </div>

              <div className="card-footer">
                {job.match_data?.eligibility_status === 'CONDITIONAL' ? (
                  <span>Needs review</span>
                ) : Number.isFinite(job.match_score) && job.status === 'done' ? (
                  <div className="card-score">
                    <Award size={14} />
                    <span>{job.match_score}% Match</span>
                  </div>
                ) : (
                  <div className="card-date">
                     {new Date(job.created_at * 1000).toLocaleDateString()}
                  </div>
                )}
                <div className="card-action">
                  <span>View Details</span>
                  <ChevronRight size={14} />
                </div>
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
