import { useEffect, useState } from 'react';
import axios from 'axios';
import { ChevronDown, Cpu, Cloud, X } from 'lucide-react';

const api = axios.create({ baseURL: '/api' });

function getBadgeLabel(runtime) {
  if (!runtime) return 'Inference Runtime';
  if (runtime.mode === 'gemini' || runtime.mode === 'openai') {
    return `Cloud API • ${runtime.mode === 'gemini' ? 'Gemini' : 'OpenAI'}`;
  }
  if (runtime.mode === 'local_cpu') return 'Local CPU';
  if (runtime.mode === 'local_gpu') {
    return `Local GPU • ${runtime.gpu_name || 'GPU'}`;
  }
  if (runtime.resolved_backend === 'gemini' || runtime.resolved_backend === 'openai') {
    const provider = runtime.resolved_backend === 'gemini' ? 'Gemini' : 'OpenAI';
    return `Auto • ${provider}`;
  }
  if (runtime.resolved_backend === 'local_gpu') {
    return `Auto • ${runtime.gpu_name || 'GPU'}`;
  }
  return runtime.mode === 'local' ? 'Local Runtime' : 'Auto • Local CPU';
}

export default function RuntimeSelector() {
  const [runtime, setRuntime] = useState(null);
  const [open, setOpen] = useState(false);
  const [mode, setMode] = useState('auto');
  const [provider, setProvider] = useState('gemini');
  const [apiKey, setApiKey] = useState('');
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    let active = true;
    api.get('/runtime')
      .then(({ data }) => {
        if (!active) return;
        setRuntime(data);
        setMode(
          data.mode === 'gemini' || data.mode === 'openai'
            ? 'cloud_api'
            : data.mode
        );
        if (data.mode === 'gemini' || data.mode === 'openai') {
          setProvider(data.mode);
        }
      })
      .catch(() => {
        if (active) setError('Runtime status is unavailable.');
      });
    return () => {
      active = false;
    };
  }, []);

  const hasProviderKey = provider === 'gemini'
    ? runtime?.has_gemini_key
    : runtime?.has_openai_key;

  const saveRuntime = async (event) => {
    event.preventDefault();
    setSaving(true);
    setError('');
    const selectedMode = mode === 'cloud_api' ? provider : mode;
    const payload = { mode: selectedMode };
    if (mode === 'cloud_api') {
      payload.cloud_provider = provider;
      if (apiKey.trim()) payload.api_key = apiKey.trim();
    }

    try {
      const { data } = await api.post('/runtime', payload);
      setRuntime(data);
      setApiKey('');
      setMode(
        data.mode === 'gemini' || data.mode === 'openai'
          ? 'cloud_api'
          : data.mode
      );
      if (data.mode === 'gemini' || data.mode === 'openai') {
        setProvider(data.mode);
      }
      setOpen(false);
    } catch (requestError) {
      setError(
        requestError.response?.data?.detail
          || 'Could not update the inference runtime.'
      );
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="runtime-selector">
      <button
        className="runtime-trigger"
        type="button"
        aria-expanded={open}
        aria-haspopup="dialog"
        onClick={() => {
          setError('');
          setOpen((current) => !current);
        }}
      >
        {runtime?.resolved_backend === 'gemini' || runtime?.resolved_backend === 'openai'
          ? <Cloud size={16} />
          : <Cpu size={16} />}
        <span>{getBadgeLabel(runtime)}</span>
        <ChevronDown size={15} className={open ? 'runtime-chevron open' : 'runtime-chevron'} />
      </button>

      {open && (
        <section className="runtime-popover" role="dialog" aria-label="Inference Runtime">
          <div className="runtime-popover-header">
            <div>
              <span className="runtime-eyebrow">PROCESSING PREFERENCE</span>
              <h2>Inference Runtime</h2>
            </div>
            <button
              className="runtime-close"
              type="button"
              aria-label="Close runtime selector"
              onClick={() => setOpen(false)}
            >
              <X size={17} />
            </button>
          </div>

          <form onSubmit={saveRuntime}>
            <label className="runtime-field">
              <span>Runtime mode</span>
              <select value={mode} onChange={(event) => setMode(event.target.value)}>
                <option value="auto">Auto (Recommended)</option>
                <option value="cloud_api">Cloud API (No GPU Needed)</option>
                <option value="local_gpu">Local GPU</option>
                <option value="local_cpu">Local CPU</option>
              </select>
            </label>

            {mode === 'cloud_api' && (
              <>
                <label className="runtime-field">
                  <span>Cloud provider</span>
                  <select
                    value={provider}
                    onChange={(event) => setProvider(event.target.value)}
                  >
                    <option value="gemini">Gemini</option>
                    <option value="openai">OpenAI</option>
                  </select>
                </label>
                <label className="runtime-field">
                  <span>API key</span>
                  <input
                    type="password"
                    autoComplete="new-password"
                    value={apiKey}
                    onChange={(event) => setApiKey(event.target.value)}
                    placeholder={hasProviderKey ? 'Configured; leave blank to keep' : 'Paste API key'}
                  />
                </label>
                <p className="runtime-security-note">
                  Stored in server RAM for this session only. It is not saved to disk or browser storage.
                </p>
              </>
            )}

            {runtime && (
              <div className="runtime-hardware">
                <span>
                  {runtime.gpu_available
                    ? `${runtime.gpu_name || 'GPU'}${runtime.vram_gb ? ` · ${runtime.vram_gb} GB` : ''}`
                    : 'No supported GPU detected'}
                </span>
                <span>
                  {runtime.local_models?.filter((model) => model.available).length || 0} local models available
                </span>
              </div>
            )}

            {error && <p className="runtime-error" role="alert">{error}</p>}
            <button className="runtime-save" type="submit" disabled={saving}>
              {saving ? 'Applying…' : 'Save & Apply'}
            </button>
          </form>
        </section>
      )}
    </div>
  );
}
