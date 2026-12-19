import { useEffect, useRef, useState } from 'react';
import axios from 'axios';
import { FileText, FolderOpen, Upload, X } from 'lucide-react';

// Supported formats (matches server SUPPORTED_SUFFIXES)
const ACCEPT = '.pdf,.docx,.xlsx,.xls,.csv,.jpg,.jpeg,.png,.zip';
const ACCEPT_LABEL = 'PDF, Word, Excel, CSV, images or ZIP';
const ROLE_OPTIONS = [
    { value: 'unknown', label: 'Auto-detect role' },
    { value: 'main_bid', label: 'Main bid' },
    { value: 'amendment', label: 'Amendment / Corrigendum' },
    { value: 'terms', label: 'Terms & ATC' },
    { value: 'financial_boq', label: 'Financial / BOQ' },
    { value: 'eligibility', label: 'Eligibility' },
    { value: 'technical_spec', label: 'Technical specs' },
];

function formatBytes(bytes) {
    if (!bytes) return '0 B';
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export default function UploadZone({ onUploadComplete }) {
    const [isDragging, setIsDragging] = useState(false);
    const [quick, setQuick] = useState(true);
    const [language, setLanguage] = useState(() => localStorage.getItem('ta_lang') || 'en');
    const [stagedFiles, setStagedFiles] = useState([]);
    const [aiConfigured, setAiConfigured] = useState(null);
    const [error, setError] = useState('');
    const [busy, setBusy] = useState(false);
    const fileInputRef = useRef(null);
    const folderInputRef = useRef(null);

    useEffect(() => {
        let cancelled = false;
        axios.get('/api/runtime')
            .then((res) => {
                if (cancelled) return;
                const d = res.data || {};
                const configured = Boolean(
                    d.openai_configured ||
                    d.gemini_configured ||
                    d.local_ready ||
                    (d.provider && d.provider !== 'none' && d.ready)
                );
                setAiConfigured(configured);
            })
            .catch(() => {
                if (!cancelled) setAiConfigured(false);
            });
        return () => { cancelled = true; };
    }, []);

    const stageFiles = (files) => {
        if (!files || files.length === 0 || busy) return;
        setError('');
        const incoming = Array.from(files).map((file) => ({
            id: `${file.name}:${file.size}:${file.lastModified}:${Math.random()}`,
            file,
            role: 'unknown',
        }));
        setStagedFiles((prev) => [...prev, ...incoming]);
    };

    const removeStaged = (id) => {
        setStagedFiles((prev) => prev.filter((entry) => entry.id !== id));
    };

    const updateRole = (id, role) => {
        setStagedFiles((prev) => prev.map((entry) => (entry.id === id ? { ...entry, role } : entry)));
    };

    const handleAnalyze = async () => {
        if (stagedFiles.length === 0 || busy) return;
        setBusy(true);
        setError('');
        localStorage.setItem('ta_lang', language);

        try {
            const pkg = await axios.post('/api/tenders', {
                title: stagedFiles[0].file.name.replace(/\.[^.]+$/, ''),
                language,
                default_mode: quick ? 'quick' : 'full',
            });
            const packageId = pkg.data.id;

            for (const entry of stagedFiles) {
                const fd = new FormData();
                fd.append('file', entry.file);
                if (entry.role && entry.role !== 'unknown') {
                    fd.append('role', entry.role);
                }
                if (entry.file.webkitRelativePath) {
                    fd.append('relative_path', entry.file.webkitRelativePath);
                }
                await axios.post(`/api/tenders/${packageId}/documents`, fd, {
                    headers: { 'Content-Type': 'multipart/form-data' },
                });
            }

            const idemKey = (typeof crypto !== 'undefined' && crypto.randomUUID)
                ? crypto.randomUUID()
                : `${Date.now()}-${Math.random()}`;
            const runRes = await axios.post(`/api/tenders/${packageId}/runs`, {
                mode: quick ? 'quick' : 'full',
                language,
                idempotency_key: idemKey,
            });

            onUploadComplete({
                package_id: packageId,
                run_id: runRes.data?.run_id,
                quick,
                language,
            });
        } catch (err) {
            setError(err.response?.data?.detail || 'Package upload failed. Check the API connection and try again.');
        } finally {
            setBusy(false);
        }
    };

    const onDrop = (e) => {
        e.preventDefault();
        setIsDragging(false);
        if (e.dataTransfer.files?.length > 0) {
            stageFiles(e.dataTransfer.files);
        }
    };

    return (
        <div className="upload-form">
            <div className="mode-select">
                <button type="button" aria-pressed={quick} disabled={busy} onClick={() => setQuick(true)}>
                    Quick review
                </button>
                <button type="button" aria-pressed={!quick} disabled={busy} onClick={() => setQuick(false)}>
                    Full AI
                </button>
            </div>
            <p className="ta-upload-mode-desc">
                {quick
                    ? 'Offline document extraction and rule-based analysis.'
                    : 'Additional model-assisted analysis when configured.'}
            </p>
            {!quick && aiConfigured === false && (
                <p className="ta-upload-mode-warn" role="note">
                    No AI model provider is currently active. Configure a runtime provider or use Quick review offline.
                </p>
            )}

            <input
                type="file"
                accept={ACCEPT}
                ref={fileInputRef}
                multiple
                style={{ display: 'none' }}
                onChange={(e) => {
                    if (e.target.files.length > 0) stageFiles(e.target.files);
                    e.target.value = '';
                }}
            />
            <input
                type="file"
                ref={folderInputRef}
                webkitdirectory=""
                directory=""
                style={{ display: 'none' }}
                onChange={(e) => {
                    if (e.target.files.length > 0) stageFiles(e.target.files);
                    e.target.value = '';
                }}
            />

            <button
                type="button"
                disabled={busy}
                className={`upload-zone ${isDragging ? 'drag-active' : ''}`}
                onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
                onDragLeave={(e) => { e.preventDefault(); setIsDragging(false); }}
                onDrop={onDrop}
                onClick={() => fileInputRef.current.click()}
                aria-label="Choose files or drop them here"
            >
                <Upload size={20} />
                <strong>{busy ? 'Uploading…' : 'Drop files or ZIP here, or browse'}</strong>
                <span className="ta-upload-accept">{ACCEPT_LABEL}</span>
            </button>

            {stagedFiles.length > 0 && (
                <ul className="ta-staged-list" aria-label="Selected files">
                    {stagedFiles.map((entry) => (
                        <li key={entry.id} className="ta-staged-item">
                            <div className="ta-staged-meta">
                                <FileText size={14} />
                                <span className="ta-staged-name" title={entry.file.name}>{entry.file.name}</span>
                                <span className="ta-staged-size">{formatBytes(entry.file.size)}</span>
                            </div>
                            <div className="ta-staged-actions">
                                <select
                                    aria-label={`Role for ${entry.file.name}`}
                                    value={entry.role}
                                    disabled={busy}
                                    onChange={(e) => updateRole(entry.id, e.target.value)}
                                    className="ta-staged-role"
                                >
                                    {ROLE_OPTIONS.map((opt) => (
                                        <option key={opt.value} value={opt.value}>{opt.label}</option>
                                    ))}
                                </select>
                                <button
                                    type="button"
                                    className="ta-staged-remove"
                                    aria-label={`Remove ${entry.file.name}`}
                                    disabled={busy}
                                    onClick={() => removeStaged(entry.id)}
                                >
                                    <X size={14} />
                                </button>
                            </div>
                        </li>
                    ))}
                </ul>
            )}

            <div className="ta-upload-secondary-row">
                <button
                    type="button"
                    className="btn-secondary ta-upload-folder-btn"
                    disabled={busy}
                    onClick={() => folderInputRef.current?.click()}
                >
                    <FolderOpen size={14} /> Select folder
                </button>
                <div className="ta-upload-lang">
                    <span>Language</span>
                    <div className="mode-select" style={{ flex: 'none', padding: 2 }}>
                        <button
                            type="button"
                            aria-pressed={language === 'en'}
                            disabled={busy}
                            onClick={() => { setLanguage('en'); localStorage.setItem('ta_lang', 'en'); }}
                            style={{ padding: '4px 10px', fontSize: 12 }}
                        >
                            English
                        </button>
                        <button
                            type="button"
                            aria-pressed={language === 'hi'}
                            disabled={busy}
                            onClick={() => { setLanguage('hi'); localStorage.setItem('ta_lang', 'hi'); }}
                            style={{ padding: '4px 10px', fontSize: 12 }}
                        >
                            हिन्दी
                        </button>
                    </div>
                </div>
            </div>

            {stagedFiles.length > 0 && (
                <button
                    type="button"
                    className="ta-btn-home-primary ta-upload-submit"
                    disabled={busy}
                    onClick={handleAnalyze}
                    data-testid="upload-submit-btn"
                >
                    {busy ? 'Uploading package…' : `Analyze tender (${stagedFiles.length} file${stagedFiles.length === 1 ? '' : 's'})`}
                </button>
            )}

            {error && <p role="alert" style={{ color: 'var(--error)', fontSize: 13 }}>{error}</p>}
        </div>
    );
}
