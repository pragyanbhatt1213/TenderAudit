import { useEffect, useState } from 'react';
import axios from 'axios';
import {
  AlertTriangle,
  Building2,
  CheckCircle,
  Edit3,
  Info,
  RefreshCw,
  Shield,
  ShieldAlert,
  ShieldCheck,
  ShieldX,
  Target,
  XCircle,
} from 'lucide-react';
import CompanyProfileModal from './CompanyProfileModal';

const api = axios.create({ baseURL: '/api' });

function GateBadge({ gate }) {
  const passed = gate.status === 'PASS';
  const conditional = gate.status === 'CONDITIONAL';
  const Icon = passed ? ShieldCheck : conditional ? ShieldAlert : ShieldX;
  const color = passed ? '#16a34a' : conditional ? '#d97706' : '#dc2626';
  const bgColor = passed
    ? 'rgba(22,163,74,0.08)'
    : conditional ? 'rgba(217,119,6,0.08)' : 'rgba(220,38,38,0.08)';

  return (
    <div style={{
      display: 'flex', alignItems: 'flex-start', gap: '12px',
      padding: '14px 16px', borderRadius: '14px',
      background: bgColor, border: `1px solid ${color}22`,
      transition: 'all 0.2s ease',
    }}>
      <Icon size={18} color={color} style={{ flexShrink: 0, marginTop: '2px' }} />
      <div style={{ flex: 1 }}>
        <div style={{ fontSize: '13px', fontWeight: 700, color, marginBottom: '4px' }}>
          {gate.gate} — {conditional ? 'Needs review' : gate.status}
        </div>
        <div style={{ fontSize: '12px', color: 'var(--text-muted)', lineHeight: 1.5 }}>
          {gate.reason}
        </div>
      </div>
    </div>
  );
}

function EligibilityBanner({ status }) {
  const configs = {
    ELIGIBLE: { color: '#16a34a', bg: 'rgba(22,163,74,0.08)', icon: ShieldCheck, label: 'Eligible' },
    CONDITIONAL: { color: '#d97706', bg: 'rgba(217,119,6,0.08)', icon: ShieldAlert, label: 'Needs review' },
    DISQUALIFIED: { color: '#dc2626', bg: 'rgba(220,38,38,0.08)', icon: ShieldX, label: 'Disqualified' },
  };
  const cfg = configs[status] || configs.CONDITIONAL;
  const Icon = cfg.icon;

  return (
    <div style={{
      display: 'flex', alignItems: 'center', gap: '12px',
      padding: '16px 24px', borderRadius: '16px',
      background: cfg.bg, border: `1px solid ${cfg.color}22`,
      marginBottom: '24px',
    }}>
      <Icon size={28} color={cfg.color} />
      <div>
        <div style={{ fontSize: '11px', textTransform: 'uppercase', letterSpacing: '0.1em', fontWeight: 700, color: 'var(--text-muted)', marginBottom: '2px' }}>
          Eligibility Status
        </div>
        <div style={{ fontSize: '1.25rem', fontWeight: 600, color: cfg.color }}>
          {cfg.label}
        </div>
      </div>
    </div>
  );
}

export default function ScorePanel({ jobId, initialData, profile, onProfileUpdated }) {
  const [scoreData, setScoreData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [showProfileModal, setShowProfileModal] = useState(false);
  const profileHash = profile?.profile_hash;

  useEffect(() => {
    setScoreData(
      profileHash && initialData?.profile_hash === profileHash
        ? initialData
        : null,
    );
    setError(null);
  }, [jobId, profileHash, initialData]);

  const evaluateFit = async () => {
    setLoading(true);
    setError(null);
    try {
      const response = await api.post(`/jobs/${jobId}/score`);
      setScoreData(response.data);
    } catch (requestError) {
      setError(
        requestError.response?.data?.detail ||
        'Could not evaluate this tender against the bidder profile.',
      );
    } finally {
      setLoading(false);
    }
  };

  if (!profile?.is_configured) {
    return (
      <>
        <div className="profile-onboarding-card">
          <div className="profile-onboarding-icon"><Building2 size={28} /></div>
          <div className="profile-onboarding-copy">
            <h2>Create Your Bidder Profile to Evaluate Fit</h2>
            <p>
              Eligibility checks compare the tender&apos;s turnover, MSE/Udyam exemptions,
              EMD capacity, experience, and state jurisdiction requirements with your
              company profile. Save your profile before running an evaluation.
            </p>
            <button
              className="primary-pill"
              onClick={() => setShowProfileModal(true)}
            >
              Set Up Bidder Profile
            </button>
          </div>
        </div>
        <CompanyProfileModal
          isOpen={showProfileModal}
          onClose={() => setShowProfileModal(false)}
          onSaved={onProfileUpdated}
        />
      </>
    );
  }

  const getFeasibilityColor = (level) => {
    if (level === 'High') return '#16a34a';
    if (level === 'Medium') return '#d97706';
    return '#dc2626';
  };

  const score = scoreData?.match_score;
  const scoreColor = score > 70 ? '#16a34a' : score > 40 ? '#d97706' : '#dc2626';
  const gateResults = scoreData?.gate_results || [];
  const eligibilityStatus = scoreData?.eligibility_status || 'CONDITIONAL';

  return (
    <div className="panel score-panel" style={{ padding: '32px', maxWidth: '1100px', margin: '0 auto', animation: 'fadeIn 0.4s ease-out' }}>
      <div className="active-bidder-bar">
        <div className="active-bidder-details">
          <div className="active-bidder-heading">
            <Building2 size={18} />
            <strong>{profile.company_name}</strong>
            <span className={`profile-status-badge ${profile.is_mse_registered ? 'enabled' : 'neutral'}`}>
              {profile.is_mse_registered ? 'MSE / Udyam' : 'MSE not registered'}
            </span>
          </div>
          <div className="active-bidder-facts">
            <span>Turnover: {profile.currency || 'INR'} {Number(profile.avg_annual_turnover_3yr || 0).toLocaleString()}</span>
            <span>Max EMD: {profile.max_emd_capacity == null ? 'Not supplied' : `${profile.currency || 'INR'} ${Number(profile.max_emd_capacity).toLocaleString()}`}</span>
            <span>Experience: {Number(profile.years_of_experience || 0)} years</span>
            <span>States: {Array.isArray(profile.operating_states) ? profile.operating_states.join(', ') || 'Not specified' : 'Not specified'}</span>
          </div>
        </div>
        <div className="active-bidder-actions">
          <button className="outline-pill" onClick={() => setShowProfileModal(true)}>
            <Edit3 size={16} /> Edit Profile
          </button>
          <button className="primary-pill" onClick={evaluateFit} disabled={loading}>
            <RefreshCw size={16} className={loading ? 'spin' : ''} />
            {loading ? 'Evaluating…' : 'Evaluate & Compare Fit'}
          </button>
        </div>
      </div>

      <CompanyProfileModal
        isOpen={showProfileModal}
        onClose={() => setShowProfileModal(false)}
        onSaved={onProfileUpdated}
      />

      {error && <div className="score-error" role="alert">{error}</div>}
      {loading && <div className="score-pending">Evaluating eligibility and strategic fit…</div>}
      {!loading && !scoreData && (
        <div className="score-pending">
          Save or confirm the active bidder profile, then evaluate to view eligibility and fit.
        </div>
      )}
      {scoreData && (
        <>
      <div style={{ display: 'flex', alignItems: 'center', gap: '16px', marginBottom: '40px' }}>
        <div style={{ background: 'var(--surface-strong)', padding: '12px', borderRadius: '12px' }}>
          <Target size={32} color="var(--primary-ink)" />
        </div>
        <div>
          <h2 style={{ margin: 0, fontSize: '2rem', fontWeight: 300, color: 'var(--text-ink)', letterSpacing: '-0.02em' }}>
            Tender Match Analysis
          </h2>
          <p style={{ color: 'var(--text-muted)', fontSize: '14px', marginTop: '4px' }}>
            Hard-gate eligibility + AI-powered strategic scoring
          </p>
        </div>
      </div>

      <EligibilityBanner status={eligibilityStatus} />

      {Number.isFinite(score) && <div style={{ display: 'grid', gridTemplateColumns: '1.2fr 1fr', gap: '32px', marginBottom: '40px' }}>
        <div style={{ background: 'var(--surface-card)', padding: '32px', borderRadius: '24px', border: '1px solid var(--hairline)', boxShadow: '0 4px 20px rgba(0,0,0,0.03)' }}>
          <div style={{ fontSize: '11px', color: 'var(--text-muted)', marginBottom: '16px', textTransform: 'uppercase', letterSpacing: '0.1em', fontWeight: 700 }}>
            Overall Match Score
          </div>
          <div style={{ display: 'flex', alignItems: 'baseline', gap: '8px' }}>
            <span style={{ fontSize: '4.5rem', fontWeight: 300, color: 'var(--text-ink)', lineHeight: 1 }}>
              {score}
            </span>
            <span style={{ fontSize: '1.5rem', color: 'var(--text-muted-soft)', fontWeight: 300 }}>/ 100</span>
          </div>
          <div className="progress-track" style={{ marginTop: '32px', height: '8px', background: 'var(--surface-strong)', borderRadius: '4px' }}>
            <div 
              className="progress-fill" 
              style={{ 
                width: `${Math.max(2, score)}%`,
                background: scoreColor,
                boxShadow: `0 0 12px ${scoreColor}44`
              }} 
            />
          </div>
          <div style={{ marginTop: '16px', fontSize: '13px', color: 'var(--text-muted)', display: 'flex', alignItems: 'center', gap: '6px' }}>
             {score > 70 ? 'Strong strategic alignment detected.' : score > 40 ? 'Moderate alignment. Review specifics.' : 'Weak alignment. Proceed with caution.'}
          </div>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
          <div style={{ background: 'var(--surface-card)', padding: '24px', borderRadius: '20px', border: '1px solid var(--hairline)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <div>
              <div style={{ fontSize: '10px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.1em', fontWeight: 700, marginBottom: '4px' }}>
                Cost Feasibility
              </div>
              <div style={{ fontSize: '1.5rem', fontWeight: 500, color: getFeasibilityColor(scoreData.cost_feasibility) }}>
                {scoreData.cost_feasibility}
              </div>
            </div>
            <div style={{ color: getFeasibilityColor(scoreData.cost_feasibility), opacity: 0.8 }}>
              {scoreData.cost_feasibility === 'High' && <CheckCircle size={32} />}
              {scoreData.cost_feasibility === 'Medium' && <AlertTriangle size={32} />}
              {scoreData.cost_feasibility === 'Low' && <XCircle size={32} />}
            </div>
          </div>

          <div style={{ background: 'var(--primary-ink)', color: 'var(--canvas)', padding: '24px', borderRadius: '20px', position: 'relative', overflow: 'hidden' }}>
            <div style={{ position: 'relative', zIndex: 1 }}>
              <div style={{ fontSize: '10px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.1em', fontWeight: 700, marginBottom: '4px' }}>
                Strategic Priority
              </div>
              <div style={{ fontSize: '1.5rem', fontWeight: 500 }}>
                {score > 80 ? 'P0 - Direct Match' : score > 60 ? 'P1 - Target' : 'P2 - Opportunistic'}
              </div>
            </div>
            <div style={{ position: 'absolute', right: '-10px', bottom: '-10px', opacity: 0.1 }}>
              <Target size={100} />
            </div>
          </div>
        </div>
      </div>}

      {gateResults.length > 0 && (
        <div style={{ marginBottom: '40px' }}>
          <h3 style={{ margin: '0 0 20px 0', fontSize: '1.1rem', fontWeight: 600, color: 'var(--text-ink)', display: 'flex', alignItems: 'center', gap: '10px' }}>
            <Shield size={20} color="var(--text-muted)" />
            Hard-Gate Eligibility Checks
          </h3>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '12px' }}>
            {gateResults.map((gate, idx) => (
              <GateBadge key={idx} gate={gate} />
            ))}
          </div>
        </div>
      )}

      <div style={{ background: 'var(--surface-card)', padding: '32px', borderRadius: '24px', border: '1px solid var(--hairline)' }}>
        <h3 style={{ margin: '0 0 20px 0', fontSize: '1.25rem', fontWeight: 400, color: 'var(--text-ink)', display: 'flex', alignItems: 'center', gap: '10px' }}>
          <Info size={20} color="var(--text-muted)" />
          {Number.isFinite(score) ? 'Strategic Reasoning' : 'Review required'}
        </h3>
        <p style={{ margin: 0, color: 'var(--text-body)', lineHeight: '1.8', fontSize: '16px' }}>
          {scoreData.reasoning}
        </p>
      </div>
        </>
      )}
    </div>
  );
}
