import { useEffect, useState } from 'react';
import axios from 'axios';
import { Save, X, Plus } from 'lucide-react';

const api = axios.create({ baseURL: '/api' });

const SECTOR_TEMPLATES = {
  'IT & Software': {
    capabilities: ['Software Development', 'IT Consulting', 'Cloud Migration', 'Technical Support'],
    certifications: ['ISO 27001', 'ISO 9001:2015', 'CMMI Level 3'],
  },
  'Transport & Logistics': {
    capabilities: ['Vehicle Rental Services', 'Fleet Management', 'Logistics Support', 'Warehousing'],
    certifications: ['ISO 9001:2015', 'GST Registered'],
  },
  'Civil & Infrastructure': {
    capabilities: ['Civil Construction', 'Road Works', 'Bridge Construction', 'Structural Engineering'],
    certifications: ['ISO 9001:2015', 'CPWD Registered', 'PWD Approved'],
  },
  'Equipment & Supply': {
    capabilities: ['Equipment Supply', 'Machinery Rental', 'Maintenance Services', 'Spare Parts Supply'],
    certifications: ['ISO 9001:2015', 'BIS Certified', 'GST Registered'],
  },
};

function TagInput({ tags, setTags, placeholder }) {
  const [input, setInput] = useState('');

  const handleKeyDown = (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      const val = input.trim();
      if (val && !tags.includes(val)) {
        setTags([...tags, val]);
        setInput('');
      }
    }
  };

  const removeTag = (tagToRemove) => {
    setTags(tags.filter(t => t !== tagToRemove));
  };

  return (
    <div style={{ marginBottom: '16px' }}>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px', marginBottom: '12px' }}>
        {tags.map((tag, idx) => (
          <div key={idx} style={{ 
            background: 'var(--canvas-soft)', 
            padding: '6px 12px', 
            borderRadius: '999px', 
            fontSize: '13px',
            fontWeight: 600,
            display: 'flex',
            alignItems: 'center',
            gap: '8px',
            border: '1px solid var(--hairline)',
            color: 'var(--text-body)',
            animation: 'fadeIn 0.3s ease'
          }}>
            {tag}
            <button 
              type="button" 
              onClick={() => removeTag(tag)}
              style={{ background: 'transparent', border: 'none', color: 'var(--text-muted)', cursor: 'pointer', padding: 0, display: 'flex' }}
            >
              <X size={14} />
            </button>
          </div>
        ))}
      </div>
      <div style={{ display: 'flex', gap: '10px' }}>
        <input 
          type="text" 
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={placeholder}
          style={{
            flex: 1, background: 'var(--surface-card)', border: '1px solid var(--hairline)', borderRadius: '12px',
            color: 'var(--text-ink)', padding: '12px 16px', fontSize: '14px', outline: 'none'
          }}
        />
        <button 
          type="button"
          onClick={() => handleKeyDown({ key: 'Enter', preventDefault: () => {} })}
          className="icon-btn"
          style={{ width: '44px', height: '44px' }}
        >
          <Plus size={18} />
        </button>
      </div>
    </div>
  );
}

function ToggleSwitch({ checked, onChange, label }) {
  return (
    <label style={{ display: 'flex', alignItems: 'center', gap: '12px', cursor: 'pointer', marginBottom: '12px' }}>
      <div
        onClick={() => onChange(!checked)}
        style={{
          width: '44px', height: '24px', borderRadius: '12px',
          background: checked ? 'var(--primary-ink)' : 'var(--surface-strong)',
          position: 'relative', transition: 'background 0.2s ease', cursor: 'pointer',
        }}
      >
        <div style={{
          width: '18px', height: '18px', borderRadius: '50%',
          background: 'white', position: 'absolute', top: '3px',
          left: checked ? '23px' : '3px', transition: 'left 0.2s ease',
          boxShadow: '0 1px 3px rgba(0,0,0,0.2)',
        }} />
      </div>
      <span style={{ fontSize: '14px', fontWeight: 600, color: 'var(--text-body)' }}>{label}</span>
    </label>
  );
}

export default function ProfilePanel({ onSaved, compact = false }) {
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [message, setMessage] = useState("");

  const [companyName, setCompanyName] = useState("");
  const [sector, setSector] = useState("");
  const [currency, setCurrency] = useState("INR");
  const [turnover, setTurnover] = useState(0);
  const [experience, setExperience] = useState(0);
  const [isMse, setIsMse] = useState(false);
  const [isStartup, setIsStartup] = useState(false);
  const [maxEmd, setMaxEmd] = useState(0);
  const [capabilities, setCapabilities] = useState([]);
  const [certifications, setCertifications] = useState([]);
  const [operatingStates, setOperatingStates] = useState([]);
  const [exclusions, setExclusions] = useState([]);

  useEffect(() => {
    const fetchProfile = async () => {
      try {
        const res = await api.get('/profile');
        const data = res.data || {};
        setCompanyName(data.company_name || "");
        setSector(data.sector || "");
        setCurrency(data.currency || "INR");
        setTurnover(data.avg_annual_turnover_3yr || 0);
        setExperience(data.years_of_experience || 0);
        setIsMse(data.is_mse_registered || false);
        setIsStartup(data.is_startup_registered || false);
        setMaxEmd(data.max_emd_capacity || 0);
        setCapabilities(data.capabilities || data.core_capabilities || []);
        setCertifications(data.certifications || []);
        setOperatingStates(data.operating_states || data.preferred_locations || []);
        setExclusions(data.exclusions || []);
      } catch (err) {
        console.error(err);
      } finally {
        setLoading(false);
      }
    };
    fetchProfile();
  }, []);

  const applySectorTemplate = (sectorName) => {
    setSector(sectorName);
    const tpl = SECTOR_TEMPLATES[sectorName];
    if (tpl) {
      setCapabilities(tpl.capabilities);
      setCertifications(tpl.certifications);
    }
  };

  const handleSave = async () => {
    try {
      setSaving(true);
      setMessage("");
      const optionalNumber = (value) => (
        String(value).trim() === '' ? null : Number(value)
      );
      const payload = {
        company_name: companyName,
        sector: sector,
        currency: currency,
        avg_annual_turnover_3yr: optionalNumber(turnover),
        years_of_experience: optionalNumber(experience),
        is_mse_registered: isMse,
        is_startup_registered: isStartup,
        max_emd_capacity: Number(maxEmd),
        capabilities: capabilities,
        certifications: certifications,
        operating_states: operatingStates,
        exclusions: exclusions,
      };
      const response = await api.post('/profile', payload);
      if (response.data?.profile) {
        onSaved?.(response.data.profile);
      }
      setMessage(response.data?.is_configured
        ? "Profile saved successfully."
        : "Profile saved. Add your company name, turnover, and experience to enable fit evaluation.");
    } catch {
      setMessage("Failed to save profile.");
    } finally {
      setSaving(false);
    }
  };

  if (loading) return <div className="empty-state animate-fade">Loading company profile...</div>;

  return (
    <div className="panel animate-fade" style={{
      padding: compact ? '32px 28px' : '80px 40px',
      maxWidth: compact ? 'none' : '1100px',
      margin: '0 auto',
      height: compact ? 'auto' : '100%',
      maxHeight: compact ? '82vh' : undefined,
      overflowY: 'auto',
    }}>
      <div style={{ marginBottom: compact ? '32px' : '64px' }}>
        <div className="hero-tag" style={{ display: 'inline-block', marginBottom: '16px' }}>Intelligence Core</div>
        <h2 style={{ fontFamily: 'var(--font-display)', fontWeight: 800, fontSize: compact ? '32px' : '48px', color: 'var(--text-ink)', marginBottom: '16px', letterSpacing: '-0.04em' }}>
          {compact ? 'Set Up Bidder Profile' : 'Bidder Profile'}
        </h2>
        <p style={{ color: 'var(--text-muted)', fontSize: compact ? '15px' : '20px', lineHeight: 1.6, maxWidth: '700px' }}>
          Define your operational parameters. This data grounds our hard-gate eligibility checks
          and strategic scoring engine for evaluating tenders against your capabilities.
        </p>
      </div>

      <div style={{ marginBottom: '48px' }}>
        <label style={{ display: 'block', fontSize: '11px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.1em', fontWeight: 700, marginBottom: '16px' }}>
          Industry Sector Template
        </label>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '10px' }}>
          {Object.keys(SECTOR_TEMPLATES).map((name) => (
            <button
              key={name}
              type="button"
              onClick={() => applySectorTemplate(name)}
              style={{
                padding: '10px 20px', borderRadius: '999px', fontSize: '13px', fontWeight: 600,
                border: sector === name ? '2px solid var(--primary-ink)' : '1px solid var(--hairline)',
                background: sector === name ? 'var(--surface-strong)' : 'var(--surface-card)',
                color: 'var(--text-body)', cursor: 'pointer', transition: 'all 0.2s ease',
              }}
            >
              {name}
            </button>
          ))}
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '48px', marginBottom: '48px' }}>
        <div style={{ gridColumn: 'span 2' }}>
           <label style={{ display: 'block', fontSize: '11px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.1em', fontWeight: 700, marginBottom: '16px' }}>
            Official Entity Name
          </label>
          <input 
            type="text" 
            value={companyName} 
            onChange={(e) => setCompanyName(e.target.value)}
            style={{ width: '100%', background: 'var(--surface-card)', border: '1px solid var(--hairline)', borderRadius: '16px', color: 'var(--text-ink)', padding: '18px 24px', fontSize: '18px', outline: 'none', fontWeight: 500 }}
          />
        </div>

        <div>
          <label style={{ display: 'block', fontSize: '11px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.1em', fontWeight: 700, marginBottom: '16px' }}>
            Avg Annual Turnover (3-Year, {currency})
          </label>
          <input 
            type="number" 
            value={turnover} 
            onChange={(e) => setTurnover(e.target.value)}
            style={{ width: '100%', background: 'var(--surface-card)', border: '1px solid var(--hairline)', borderRadius: '16px', color: 'var(--text-ink)', padding: '14px 20px', fontSize: '16px', outline: 'none', fontWeight: 500 }}
          />
        </div>

        <div>
          <label style={{ display: 'block', fontSize: '11px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.1em', fontWeight: 700, marginBottom: '16px' }}>
            Years of Experience
          </label>
          <input 
            type="number" 
            value={experience} 
            onChange={(e) => setExperience(e.target.value)}
            style={{ width: '100%', background: 'var(--surface-card)', border: '1px solid var(--hairline)', borderRadius: '16px', color: 'var(--text-ink)', padding: '14px 20px', fontSize: '16px', outline: 'none', fontWeight: 500 }}
          />
        </div>

        <div>
          <label style={{ display: 'block', fontSize: '11px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.1em', fontWeight: 700, marginBottom: '16px' }}>
            Max EMD / BG Capacity ({currency})
          </label>
          <input 
            type="number" 
            value={maxEmd} 
            onChange={(e) => setMaxEmd(e.target.value)}
            style={{ width: '100%', background: 'var(--surface-card)', border: '1px solid var(--hairline)', borderRadius: '16px', color: 'var(--text-ink)', padding: '14px 20px', fontSize: '16px', outline: 'none', fontWeight: 500 }}
          />
        </div>

        <div>
          <label style={{ display: 'block', fontSize: '11px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.1em', fontWeight: 700, marginBottom: '16px' }}>
            Currency (ISO 4217)
          </label>
          <input
            type="text"
            value={currency}
            maxLength={3}
            onChange={(e) => setCurrency(e.target.value.toUpperCase())}
            placeholder="INR"
            style={{ width: '100%', background: 'var(--surface-card)', border: '1px solid var(--hairline)', borderRadius: '16px', color: 'var(--text-ink)', padding: '14px 20px', fontSize: '16px', outline: 'none', fontWeight: 500, appearance: 'none' }}
          />
        </div>
      </div>

      <div style={{ marginBottom: '48px', display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '32px' }}>
        <div>
          <label style={{ display: 'block', fontSize: '11px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.1em', fontWeight: 700, marginBottom: '16px' }}>
            Exemption Status
          </label>
          <ToggleSwitch checked={isMse} onChange={setIsMse} label="MSE / Udyam Registered" />
          <ToggleSwitch checked={isStartup} onChange={setIsStartup} label="DPIIT Recognized Startup" />
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '48px', marginBottom: '80px' }}>
        <div>
          <label style={{ display: 'block', fontSize: '11px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.1em', fontWeight: 700, marginBottom: '16px' }}>
            Core Capabilities
          </label>
          <TagInput tags={capabilities} setTags={setCapabilities} placeholder="e.g. Fleet Management" />
        </div>

        <div>
          <label style={{ display: 'block', fontSize: '11px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.1em', fontWeight: 700, marginBottom: '16px' }}>
            Strategic Certifications
          </label>
          <TagInput tags={certifications} setTags={setCertifications} placeholder="e.g. ISO 9001:2015" />
        </div>

        <div>
          <label style={{ display: 'block', fontSize: '11px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.1em', fontWeight: 700, marginBottom: '16px' }}>
            Operating States / Jurisdictions
          </label>
          <TagInput tags={operatingStates} setTags={setOperatingStates} placeholder="e.g. Maharashtra" />
        </div>

        <div>
          <label style={{ display: 'block', fontSize: '11px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.1em', fontWeight: 700, marginBottom: '16px' }}>
            Exclusions (Will Not Bid)
          </label>
          <TagInput tags={exclusions} setTags={setExclusions} placeholder="e.g. Marine Transport" />
        </div>
      </div>

      <div style={{ display: 'flex', alignItems: 'center', gap: '24px', paddingBottom: compact ? '12px' : '120px' }}>
        <button 
          onClick={handleSave} 
          disabled={saving}
          className="primary-pill"
          style={{ padding: '14px 32px' }}
        >
          <Save size={18} />
          {saving ? 'Synchronizing...' : 'Save Profile'}
        </button>
        {message && (
          <span className="animate-fade" style={{ fontSize: '15px', fontWeight: 600, color: message.includes("success") ? 'var(--success)' : 'var(--error)' }}>
            {message}
          </span>
        )}
      </div>
    </div>
  );
}
