import { useEffect, useState } from 'react';
import axios from 'axios';
import { AlertCircle, UploadCloud } from 'lucide-react';

const api = axios.create({ baseURL: '/api' });

const severityColors = {
  HIGH: 'var(--status-red)',
  MEDIUM: '#d97706',
  LOW: 'var(--status-green)',
};

function formatValue(value) {
  if (value === null || value === undefined) return 'Not specified';
  return typeof value === 'string' ? value : JSON.stringify(value, null, 2);
}

export default function CorrigendumDiffPanel({ jobId }) {
  const [report, setReport] = useState(null);
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    let active = true;
    api.get(`/jobs/${jobId}/corrigendum`)
      .then(({ data }) => {
        if (active) setReport(data);
      })
      .catch((requestError) => {
        if (active && requestError.response?.status !== 404) {
          setError(requestError.response?.data?.detail || 'Could not load the saved comparison.');
        }
      });
    return () => {
      active = false;
    };
  }, [jobId]);

  const upload = async () => {
    if (!file || loading) return;
    setLoading(true);
    setError('');
    const payload = new FormData();
    payload.append('file', file);
    try {
      const { data } = await api.post(`/jobs/${jobId}/corrigendum`, payload);
      setReport(data);
      setFile(null);
    } catch (requestError) {
      setError(requestError.response?.data?.detail || 'Corrigendum comparison failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <section style={{ maxWidth: 1100, margin: '0 auto', padding: '28px 32px' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', gap: 20, flexWrap: 'wrap', alignItems: 'center' }}>
        <div>
          <h2 style={{ margin: 0 }}>Corrigendum comparison</h2>
          <p style={{ color: 'var(--text-muted)', marginBottom: 0 }}>
            Compare an amendment with the completed tender extraction.
          </p>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
          <input
            type="file"
            accept="application/pdf,.pdf"
            aria-label="Select corrigendum PDF"
            onChange={(event) => setFile(event.target.files?.[0] || null)}
          />
          <button className="outline-pill" onClick={upload} disabled={!file || loading}>
            <UploadCloud size={16} style={{ verticalAlign: 'middle', marginRight: 6 }} />
            {loading ? 'Comparing…' : 'Compare PDF'}
          </button>
        </div>
      </div>

      {error && (
        <p role="alert" style={{ color: 'var(--status-red)', display: 'flex', gap: 8, alignItems: 'center' }}>
          <AlertCircle size={16} /> {error}
        </p>
      )}

      {!report && !error && (
        <div className="empty-state" style={{ minHeight: 180 }}>
          Upload a corrigendum PDF to see changes to deadlines, eligibility, BOQ items, and specifications.
        </div>
      )}

      {report && (
        <div style={{ marginTop: 24 }}>
          <p style={{ color: 'var(--text-body)' }}>{report.summary}</p>
          {report.deltas?.length ? (
            <div style={{ display: 'grid', gap: 14 }}>
              {report.deltas.map((delta, index) => (
                <article
                  key={`${delta.field_path}-${index}`}
                  style={{ border: '1px solid var(--hairline)', borderRadius: 12, padding: 16, background: 'var(--surface-card)' }}
                >
                  <header style={{ display: 'flex', gap: 10, justifyContent: 'space-between', flexWrap: 'wrap' }}>
                    <strong>{delta.field_path}</strong>
                    <span style={{ display: 'flex', gap: 8, alignItems: 'center', fontSize: 12 }}>
                      <span>{delta.change_type}</span>
                      <b style={{ color: severityColors[delta.impact_severity] || 'var(--text-muted)' }}>
                        {delta.impact_severity}
                      </b>
                    </span>
                  </header>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 12, marginTop: 14 }}>
                    <div>
                      <small style={{ color: 'var(--text-muted)' }}>Old</small>
                      <pre style={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere', fontFamily: 'inherit' }}>
                        {formatValue(delta.old_value)}
                      </pre>
                    </div>
                    <div>
                      <small style={{ color: 'var(--text-muted)' }}>New</small>
                      <pre style={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere', fontFamily: 'inherit' }}>
                        {formatValue(delta.new_value)}
                      </pre>
                    </div>
                  </div>
                  {delta.citation && (
                    <small style={{ color: 'var(--text-muted)' }}>
                      Amendment evidence · Page {delta.citation.page || '-'}: {delta.citation.exact_text}
                    </small>
                  )}
                </article>
              ))}
            </div>
          ) : (
            <div className="empty-state" style={{ minHeight: 140 }}>No compared fields changed.</div>
          )}
        </div>
      )}
    </section>
  );
}
