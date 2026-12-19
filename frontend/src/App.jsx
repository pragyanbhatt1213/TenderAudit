import { useEffect, useMemo, useState } from 'react';
import axios from 'axios';
import { X } from 'lucide-react';

import Header from './components/Header';
import Dashboard from './components/Dashboard';
import ResultViewer from './components/ResultViewer';
import PackageWorkspace from './components/PackageWorkspace';
import ProfilePanel from './components/ProfilePanel';
import UploadZone from './components/UploadZone';
import Documentation from './components/Documentation';
import SampleTender from './components/SampleTender';
import HomePage from './components/HomePage';

const api = axios.create({ baseURL: '/api' });

function parseHashRoute() {
  const raw = window.location.hash || '';
  if (!raw || raw === '#' || raw === '#/' || raw.startsWith('#home')) {
    return { view: 'home', packageId: null, runId: null, defaultMode: null };
  }
  if (raw.startsWith('#sample')) {
    return { view: 'sample', packageId: null, runId: null, defaultMode: null };
  }
  if (raw.startsWith('#workspace')) {
    const [pathPart, queryPart] = raw.split('?');
    const params = new URLSearchParams(queryPart || '');
    const m = pathPart.match(/^#workspace\/pkg\/([^/]+)(?:\/run\/([^/]+))?/);
    const modeParam = params.get('mode');
    return {
      view: 'workspace',
      packageId: m ? m[1] : null,
      runId: m && m[2] ? m[2] : null,
      defaultMode: modeParam === 'quick' || modeParam === 'full' ? modeParam : null,
    };
  }
  return { view: 'home', packageId: null, runId: null, defaultMode: null };
}

export default function App() {
  const [route, setRoute] = useState(() => parseHashRoute());
  const [showUploadModal, setShowUploadModal] = useState(false);
  const [theme, setTheme] = useState(() => localStorage.getItem('theme') ||
    (window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'));
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem('theme', theme);
  }, [theme]);
  useEffect(() => {
    const syncRoute = () => setRoute(parseHashRoute());
    window.addEventListener('hashchange', syncRoute);
    return () => window.removeEventListener('hashchange', syncRoute);
  }, []);

  const toggleTheme = () => setTheme(prev => prev === 'light' ? 'dark' : 'light');

  const handleGlobalUploadComplete = (newPkgOrJob) => {
    setShowUploadModal(false);
    if (newPkgOrJob?.package_id) {
      const m = newPkgOrJob.quick === false ? 'full' : 'quick';
      const base = newPkgOrJob.run_id
        ? `#workspace/pkg/${newPkgOrJob.package_id}/run/${newPkgOrJob.run_id}`
        : `#workspace/pkg/${newPkgOrJob.package_id}`;
      window.location.hash = `${base}?mode=${m}`;
    } else if (newPkgOrJob?.job_id) {
      window.location.hash = '#workspace';
    }
  };

  return (
    <>
      {route.view === 'home' ? (
        <HomePage
          theme={theme}
          toggleTheme={toggleTheme}
          onAnalyzeClick={() => setShowUploadModal(true)}
        />
      ) : route.view === 'sample' ? (
        <SampleTender
          theme={theme}
          toggleTheme={toggleTheme}
          onAnalyzeClick={() => setShowUploadModal(true)}
        />
      ) : (
        <Workspace
          route={route}
          theme={theme}
          toggleTheme={toggleTheme}
          onOpenUpload={() => setShowUploadModal(true)}
        />
      )}

      {showUploadModal && (
        <div className="modal-overlay" onClick={() => setShowUploadModal(false)}>
          <div className="modal-content" onClick={e => e.stopPropagation()} role="dialog" aria-modal="true" aria-label="Analyze tender">
            <button aria-label="Close upload" className="modal-close" onClick={() => setShowUploadModal(false)}>
              <X size={20} />
            </button>
            <div style={{ textAlign: 'center', marginBottom: '24px' }}>
              <h2 style={{ fontSize: '22px', fontWeight: 700, marginBottom: '6px', letterSpacing: '-0.02em', color: 'var(--text-ink)' }}>Analyze tender</h2>
              <p style={{ color: 'var(--text-muted)', fontSize: '14px' }}>Upload tender PDFs, Word, Excel, images, or ZIP archives</p>
            </div>
            <UploadZone onUploadComplete={handleGlobalUploadComplete} />
          </div>
        </div>
      )}
    </>
  );
}

function Workspace({ route, theme, toggleTheme, onOpenUpload }) {
  const [jobs, setJobs] = useState([]);
  const [packages, setPackages] = useState([]);
  const [selectedJobId, setSelectedJobId] = useState(null);
  const [backendOnline, setBackendOnline] = useState(true);
  const [showProfile, setShowProfile] = useState(false);
  const [showDocs, setShowDocs] = useState(false);
  const [profile, setProfile] = useState(null);
  const [sortBy, setSortBy] = useState('recency');

  useEffect(() => {
    document.title = 'TenderAudit';
  }, []);


  const processedJobs = useMemo(() => {
    if (!Array.isArray(jobs)) return [];
    let sorted = [...jobs];
    if (sortBy === 'recency') {
      sorted.sort((a, b) => (b.created_at || 0) - (a.created_at || 0));
    } else if (sortBy === 'score') {
      sorted.sort((a, b) => (b.match_score ?? -1) - (a.match_score ?? -1));
    }
    return sorted;
  }, [jobs, sortBy]);

  const selectedJob = useMemo(
    () => jobs.find((j) => j.job_id === selectedJobId) || null,
    [jobs, selectedJobId]
  );

  useEffect(() => {
    const loadWorkspace = async () => {
      try {
        const [jobsRes, pkgsRes] = await Promise.all([
          api.get('/jobs'),
          api.get('/tenders'),
        ]);
        setBackendOnline(true);
        setJobs(Array.isArray(jobsRes.data) ? jobsRes.data : []);
        setPackages(Array.isArray(pkgsRes.data) ? pkgsRes.data : []);
      } catch {
        setBackendOnline(false);
      }
    };
    loadWorkspace();
    const timer = setInterval(loadWorkspace, 4000);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    let cancelled = false;
    api.get('/profile')
      .then((response) => {
        if (!cancelled) setProfile(response.data || { is_configured: false });
      })
      .catch(() => {
        if (!cancelled) setProfile({ is_configured: false });
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const handleGoHome = () => {
    setSelectedJobId(null);
    setShowProfile(false);
    setShowDocs(false);
    window.location.hash = '#home';
  };

  const handleGoWorkspace = () => {
    setSelectedJobId(null);
    setShowProfile(false);
    setShowDocs(false);
    window.location.hash = '#workspace';
  };


  return (
    <div className="app-container">
      {!backendOnline && (
        <div style={{
          position: 'fixed', bottom: 12, right: 12, zIndex: 9999,
          background: 'var(--error)', color: 'white', padding: '10px 16px',
          borderRadius: '9999px', fontSize: '0.85rem', fontWeight: 600,
          boxShadow: '0 4px 12px rgba(0,0,0,0.1)'
        }}>
          API Offline
        </div>
      )}

        <Header 
          onShowProfile={() => { setShowProfile(true); setSelectedJobId(null); setShowDocs(false); }}
          onUploadClick={onOpenUpload}
          onLogoClick={handleGoHome}
          onWorkspaceClick={handleGoWorkspace}
          showProfile={showProfile}
          hasSelectedJob={!!selectedJobId}
          theme={theme}
          onToggleTheme={toggleTheme}
          onShowDocs={() => { setShowDocs(true); setSelectedJobId(null); setShowProfile(false); }}
          showDocs={showDocs}
        />
      <main className="main-content">
        {showDocs ? (
          <Documentation onBack={() => setShowDocs(false)} />
        ) : showProfile ? (
          <ProfilePanel onSaved={setProfile} />
        ) : route.packageId ? (
          <PackageWorkspace
            key={route.packageId}
            packageId={route.packageId}
            initialRunId={route.runId}
            initialMode={route.defaultMode}
            onBack={handleGoWorkspace}
            onSelectRun={(rid) => {
              const target = `#workspace/pkg/${route.packageId}/run/${rid}`;
              if (window.location.hash !== target) {
                window.location.hash = target;
              }
            }}
          />
        ) : (!selectedJobId || (selectedJobId && !selectedJob)) ? (
          <Dashboard 
            jobs={processedJobs}
            packages={packages}
            onSelectJob={(job) => setSelectedJobId(job.job_id)}
            onSelectPackage={(pkg) => { window.location.hash = `#workspace/pkg/${pkg.id}`; }}
            onAnalyzeClick={onOpenUpload}
            sortBy={sortBy}
            onSortChange={setSortBy}
          />
        ) : (
          <ResultViewer key={selectedJobId}
            job={selectedJob}
            profile={profile}
            onProfileUpdated={setProfile}
            onBack={handleGoWorkspace}
          />
        )}
      </main>
    </div>
  );
}
