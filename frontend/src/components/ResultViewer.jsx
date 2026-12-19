import { useEffect, useMemo, useState } from 'react';
import axios from 'axios';
import { XCircle, ArrowLeft, Download, Printer } from 'lucide-react';
import SpecsTable from './SpecsTable';
import ScopePanel from './ScopePanel';
import ChatPanel from './ChatPanel';
import ScorePanel from './ScorePanel';
import CorrigendumDiffPanel from './CorrigendumDiffPanel';
import EvidenceReview from './EvidenceReview';
import ProcurementOverview from './ProcurementOverview';

const api = axios.create({ baseURL: '/api' });

function downloadResult(result, filename) {
  const file = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' });
  const link = document.createElement('a');
  link.href = URL.createObjectURL(file);
  link.download = filename.replace(/\.[^.]+$/, '') + '.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

function confidenceToNumber(raw) {
  if (typeof raw === 'number') {
    return Math.max(0, Math.min(1, raw));
  }
  const normalized = String(raw || '').toUpperCase();
  if (normalized === 'HIGH') return 0.9;
  if (normalized === 'MEDIUM') return 0.65;
  if (normalized === 'LOW') return 0.35;
  return 0.0;
}

function normalizeSpecs(items) {
  return (Array.isArray(items) ? items : []).map((spec, index) => {
    const component = spec.component || spec.item_name || `Spec ${index + 1}`;

    let specsMap = {};
    if (spec.specs && typeof spec.specs === 'object' && !Array.isArray(spec.specs)) {
      specsMap = spec.specs;
    } else {
      const legacy = {
        specification_text: spec.specification_text,
        unit: spec.unit,
        numeric_value: spec.numeric_value,
        tolerance: spec.tolerance,
        standard_reference: spec.standard_reference,
        material: spec.material,
      };
      Object.entries(legacy).forEach(([key, value]) => {
        if (value && value !== 'NOT_FOUND') {
          specsMap[key] = String(value);
        }
      });
    }

    return {
      component,
      specs: specsMap,
      confidence: confidenceToNumber(spec.confidence),
      source: {
        chunk_id: spec?.source?.chunk_id || 'NOT_FOUND',
        page: spec?.source?.page || 0,
        clause: spec?.source?.clause || 'NOT_FOUND',
        exact_text: spec?.source?.exact_text || 'NOT_FOUND',
        bbox: spec?.source?.bbox,
      },
    };
  });
}

function normalizeScope(scope) {
  const base = scope || {};

  const legacyTasks = Array.isArray(base.tasks) ? base.tasks : [];
  const inferredDeliverables = legacyTasks
    .map((task) => task?.task_description)
    .filter(Boolean);

  return {
    summary: base.summary || 'NOT_FOUND',
    deliverables: Array.isArray(base.deliverables) && base.deliverables.length > 0
      ? base.deliverables
      : inferredDeliverables,
    exclusions: Array.isArray(base.exclusions)
      ? base.exclusions.map((entry) => (typeof entry === 'string' ? entry : entry?.item)).filter(Boolean)
      : [],
    locations: Array.isArray(base.locations) ? base.locations : [],
    references: Array.isArray(base.references) ? base.references : [],
  };
}

export default function ResultViewer({ job, profile, onProfileUpdated, onBack }) {
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [activeTab, setActiveTab] = useState('overview');
  const [error, setError] = useState(null);
  const [chatMessages, setChatMessages] = useState([]);
  const jobId = job?.job_id || null;
  const jobStatus = job?.status || null;

  useEffect(() => {
    let cancelled = false;

    const loadResult = async () => {
      if (!jobId || jobStatus !== 'done') {
        setResult(null);
        setError(null);
        return;
      }

      setLoading(true);
      setError(null);
      try {
        const res = await api.get(`/jobs/${jobId}/result`);
        if (!cancelled) {
          setResult(res.data);
        }
      } catch (err) {
        if (!cancelled) {
          console.error(err);
          setError('Failed to load extracted result JSON.');
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    };

    loadResult();
    return () => {
      cancelled = true;
    };
  }, [jobId, jobStatus]);

  const specs = useMemo(
    () => normalizeSpecs(result?.technical_specifications || []),
    [result],
  );

  const scope = useMemo(
    () => normalizeScope(result?.scope_of_work || {}),
    [result],
  );

  if (!job) return null;

  const progress = Number(job.progress || 0);

  if (job.status !== 'done') {
    return (
      <div className="empty-state">
        <div style={{ textAlign: 'center' }}>
          {job.status === 'error' ? (
            <>
              <XCircle size={48} className="upload-icon mx-auto mb-4" color="var(--status-red)" />
              <h3>Extraction failed</h3>
              <p className="job-message" style={{ marginTop: '10px' }}>{job.message}</p>
              <button className="outline-pill" onClick={onBack} style={{ marginTop: '24px' }}>Back to Workspace</button>
            </>
          ) : (
            <>
              <div style={{ marginBottom: '20px' }}>
                <span className={`badge ${job.status}`}>{job.status}</span>
              </div>
              <h3>Processing document</h3>
              <p className="job-message" style={{ marginTop: '10px', maxWidth: '640px' }}>{job.message}</p>
              <div className="progress-track" style={{ marginTop: '20px', width: '420px', height: '8px' }}>
                <div className="progress-fill" style={{ width: `${progress}%`, transition: 'width 0.5s ease' }} />
              </div>
              <button className="outline-pill" onClick={onBack} style={{ marginTop: '32px' }}>Minimize Analysis</button>
            </>
          )}
        </div>
      </div>
    );
  }

  if (loading) return <div className="empty-state">Loading results...</div>;
  if (error) return <div className="empty-state" style={{ color: 'var(--status-red)' }}>{error}</div>;
  if (!result) return <div className="empty-state">No result payload found.</div>;

  const tabs = job.quick ? [['overview', 'Bid review']] : [
    ['overview', 'Bid review'], ['specs', 'Specifications'], ['scope', 'Scope of work'],
    ['qa', 'Ask document'], ['match', 'Match score'], ['corrigendum', 'Amendments'],
  ];
  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%', overflow: 'hidden' }}>
      <div className="result-header" style={{ padding: '32px 40px', background: 'var(--surface-card)', borderBottom: '1px solid var(--hairline)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '24px' }}>
           <button className="icon-btn" onClick={onBack} title="Back to Workspace">
             <ArrowLeft size={20} />
           </button>
           <div className="result-title">
             <h2 style={{ fontSize: '28px', fontWeight: 300, marginBottom: '4px', letterSpacing: '-0.02em' }}>{job.filename}</h2>
             <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <span className="badge done">{job.quick ? 'Quick review' : 'Analysis complete'}</span>
                <span style={{ fontSize: '12px', color: 'var(--text-muted-soft)' }}>
                  Analyzed {new Date(job.created_at * 1000).toLocaleDateString()}
                </span>
             </div>
           </div>
        </div>
        
        <div style={{ display: 'flex', alignItems: 'center', gap: '32px' }}>
          {!job.quick && <div className="result-stats">
            <div className="result-stats-item">
              <span>Specifications</span>
              <strong>{specs.length}</strong>
            </div>
            <div className="result-stats-item">
              <span>Deliverables</span>
              <strong>{scope.deliverables.length}</strong>
            </div>
          </div>}
          <div className="v-divider"></div>
          <div style={{ display: 'flex', gap: '8px' }}>
             <button className="icon-btn" title="Download JSON" onClick={() => downloadResult(result, job.filename)}><Download size={18} /></button>
             <button className="icon-btn" title="Print bid brief" onClick={() => window.print()}><Printer size={18} /></button>
          </div>
        </div>
      </div>

      {!job.quick && <div className="tabs">
        {tabs.map(([id, title]) => <button key={id} className={activeTab === id ? 'tab active' : 'tab'}
          aria-pressed={activeTab === id} onClick={() => setActiveTab(id)}>{title}</button>)}
      </div>}

      <div style={{ flex: 1, overflow: 'hidden', background: 'var(--canvas)', position: 'relative' }}>
        <div style={{ display: activeTab === 'overview' ? 'block' : 'none', height: '100%', overflow: 'auto' }}>
          {result.evidence?.length > 0 && <EvidenceReview key={jobId} job={job} result={result} />}
          {!job.quick && <ProcurementOverview result={result} scope={scope} jobId={jobId} profile={profile}
            filename={job.filename} evaluation={profile?.profile_hash && job.match_data?.profile_hash === profile.profile_hash ? job.match_data : null} />}
        </div>
        {!job.quick && <>
        <div style={{ display: activeTab === 'specs' ? 'block' : 'none', height: '100%', overflow: 'auto' }}>
          <SpecsTable specs={specs} jobId={jobId} />
        </div>
        <div style={{ display: activeTab === 'scope' ? 'block' : 'none', height: '100%', overflow: 'auto' }}>
          <ScopePanel scope={scope} />
        </div>
        <div style={{ display: activeTab === 'qa' ? 'flex' : 'none', flexDirection: 'column', height: '100%' }}>
          <ChatPanel
            job={job}
            messages={chatMessages}
            setMessages={setChatMessages}
          />
        </div>
        <div style={{ display: activeTab === 'match' ? 'block' : 'none', height: '100%', overflow: 'auto' }}>
          <ScorePanel
            jobId={job.job_id}
            initialData={job.match_data}
            profile={profile}
            onProfileUpdated={onProfileUpdated}
          />
        </div>
        <div style={{ display: activeTab === 'corrigendum' ? 'block' : 'none', height: '100%', overflow: 'auto' }}>
          <CorrigendumDiffPanel jobId={jobId} />
        </div>
        </>}
      </div>
    </div>
  );
}
