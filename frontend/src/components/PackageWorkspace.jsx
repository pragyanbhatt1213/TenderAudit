import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import axios from 'axios';
import {
  ArrowLeft, ChevronDown, ChevronRight, Files, CheckSquare, Download, FileSpreadsheet, FileText,
  FolderOpen, Image as ImageIcon, Printer, RefreshCw, Trash2, Upload, X, XCircle,
} from 'lucide-react';
import './PackageWorkspace.css';
import PageViewer from './PageViewer';
import ChangesPanel from './ChangesPanel';
import ConflictsPanel from './ConflictsPanel';

const api = axios.create({ baseURL: '/api' });

const ROLES = [
  'main_bid', 'terms', 'technical_spec', 'financial_boq',
  'eligibility', 'amendment', 'submission_form', 'supporting', 'unknown',
];

const roleNames = {
  en: ['Main bid', 'Terms & ATC', 'Technical specs', 'Financial / BOQ', 'Eligibility', 'Amendment', 'Submission form', 'Supporting', 'Unclassified'],
  hi: ['मुख्य निविदा', 'शर्तें', 'तकनीकी विवरण', 'वित्तीय / BOQ', 'पात्रता', 'संशोधन', 'आवेदन पत्र', 'सहायक', 'अवर्गीकृत'],
};
function sourceFor(row) {
  return { ...row.source, document_id: row.document_id, document_name: row.document_name,
    top: row.top, height: row.height };
}

const termNames = {
  turnover: ['Turnover', 'कारोबार'], experience: ['Experience', 'अनुभव'],
  tender_fee: ['Tender fee', 'निविदा शुल्क'], emd: ['EMD', 'धरोहर राशि'],
  purchase_preference: ['Purchase preference', 'क्रय वरीयता'],
  performance_security: ['Performance security', 'कार्यपूर्ति प्रतिभूति'],
  ambiguous: ['Verify in source', 'स्रोत जाँचें'], allowed: ['Listed in tender', 'निविदा में उल्लेख'], not_allowed: ['Not allowed', 'अनुमति नहीं'],
  conditional: ['Conditional', 'सशर्त'], optional: ['Optional', 'वैकल्पिक'],
  mse: ['MSE', 'एमएसई'], startup: ['Startup', 'स्टार्टअप'], unspecified: ['General', 'सामान्य'],
  each_year: ['Each year', 'प्रत्येक वर्ष'], annual: ['Annual', 'वार्षिक'],
  aggregate: ['Aggregate', 'कुल'], average_annual: ['Annual average', 'वार्षिक औसत'],
  any_one_year: ['Any one year', 'किसी एक वर्ष में'],
};

function EligibilityTerms({report, hi, onSource}) {
  const terms = [...(report.eligibility_requirements || []), ...(report.exemptions || [])];
  const name = key => termNames[key]?.[hi ? 1 : 0] || key.replaceAll('_', ' ');
  if (!terms.length) return null;
  return <section className="pkg-terms">
    <strong>{hi ? 'पात्रता की शर्तें' : 'Eligibility conditions'}</strong>
    {terms.map((t, i) => <article key={t.requirement_id || i}>
      {t.category === 'similar_work' ? <>
        <strong>{hi ? 'समान कार्य' : 'Similar work'} · {t.operator === 'OR'
          ? (hi ? 'कोई एक विकल्प' : 'Any one option') : (hi ? 'सभी शर्तें' : 'All conditions')}</strong>
        {t.alternatives.map((a, j) => <div key={j}>{a.minimum_contracts} {hi ? 'कार्य' : 'contract(s)'} · {
          a.minimum_value_pct != null ? a.minimum_value_pct + (hi ? '% अनुमानित लागत' : '% of estimated cost')
          : formatInrExact(a.minimum_total_inr ?? a.minimum_value_each_inr)
        } {name(a.aggregate ? 'aggregate' : hi ? 'प्रत्येक' : 'each')}</div>)}
      </> : t.category === 'turnover_basis' ? <strong>
        {t.subject === 'oem' ? 'OEM' : hi ? 'बोलीदाता' : 'Bidder'} · {name(t.turnover_basis)} · {formatInrExact(t.amount_exact)}
      </strong> : <>
        <strong>{name(t.beneficiary)} · {t.requirements.map(name).join(', ')} · {name(t.status)}</strong>
        {t.relaxation === 'partial' && <div>{hi ? 'आंशिक छूट के बाद कारोबार' : 'Turnover after partial relaxation'} · {t.reduced_turnover_inr != null ? formatInrExact(t.reduced_turnover_inr) : hi ? 'स्रोत जाँचें' : 'Verify in source'}</div>}
        {t.kind === 'table' && <div>{hi ? 'तालिका का संकेत, विस्तृत शर्तें जाँचें' : 'Table entry. Check the detailed conditions.'}</div>}
        {t.kind === 'clause' && !t.conditions?.length && <div>{t.source?.exact_text}</div>}
        {t.required_proof && <div>{t.required_proof}</div>}
        {t.conditions?.map((s,j) => <div key={j}>{s}</div>)}
        {t.exclusions?.includes('traders') && <div>{hi ? 'व्यापारी अपात्र' : 'Traders excluded'}</div>}
      </>}
      {t.financial_years?.length > 0 && <div>{t.financial_years.join(', ')}</div>}
      {t.includes_current_fy && <div>{hi ? 'चालू वित्तीय वर्ष और पिछले ' + t.lookback_years + ' वित्तीय वर्ष' : 'Current financial year plus the previous ' + t.lookback_years + ' financial years'}</div>}
      {!t.includes_current_fy && t.lookback_years && <div>{hi ? 'पिछले वर्ष' : 'Lookback in years'} · {t.lookback_years}</div>}
      {t.verification_status === 'review_required' && <div>{hi ? 'समीक्षा आवश्यक' : 'Review required'}</div>}
      {(t.sources || [t.source]).map((src,j) => <button key={j} onClick={() => onSource(sourceFor({...t, source: src}))}>
        {t.document_name} · {hi ? 'पृष्ठ' : 'Page'} {src.page}
      </button>)}
    </article>)}
  </section>;
}

const UI_TEXT = {
  en: {
    back: 'Workspace',
    draftTitle: 'Package files',
    addFiles: 'Add files',
    addFolder: 'Add folder',
    analyze: 'Analyze package',
    analyzing: 'Analyzing…',
    cancel: 'Cancel run',
    modeQuick: 'Quick review (offline, no LLM)',
    modeFull: 'Full AI analysis',
    langLabel: 'Output language / परिणाम की भाषा',
    coverage: 'Coverage',
    partialWarning: 'Partial coverage — review missing or unsupported sources. No final eligibility decision is inferred.',
    completeBanner: 'All included documents parsed. Document-level evidence only — verify before bidding.',
    tabs: { requirements: 'Requirements', changes: 'Changes', conflicts: 'Conflicts', documents: 'Documents', boq: 'BOQ', checklist: 'Checklist' },
    viewSource: 'View source',
    reviewBlocked: 'Blocked — unresolved conflicts or incomplete revision chains remain.',
    reviewReady: 'Review ready (evidence-only; final bid decision remains with human bidder).',
    lotFilterAll: 'All lots',
    exportJson: 'Export JSON',
    printBrief: 'Print brief',
    noEvidence: 'No recognized requirements extracted.',
    formulaUnavailable: 'Formula (no cached value)',
    subtotal: 'Subtotal',
    originalExcerpt: 'Original excerpt',
    previewUnavailable: 'Select a requirement, BOQ row, or checklist item to inspect its source.',
    included: 'Included',
    excluded: 'Excluded',
    remove: 'Remove',
  },
  hi: {
    back: 'कार्यक्षेत्र',
    draftTitle: 'पैकेज दस्तावेज़ सूची',
    addFiles: 'फ़ाइलें जोड़ें',
    addFolder: 'फ़ोल्डर जोड़ें',
    analyze: 'पैकेज का विश्लेषण करें',
    analyzing: 'विश्लेषण जारी है…',
    cancel: 'रद्द करें',
    modeQuick: 'त्वरित समीक्षा (ऑफ़लाइन, बिना LLM)',
    modeFull: 'पूर्ण AI विश्लेषण',
    langLabel: 'Output language / परिणाम की भाषा',
    coverage: 'कवरेज',
    partialWarning: 'आंशिक कवरेज — अनुपलब्ध या असमर्थित स्रोतों की जाँच करें। कोई अंतिम पात्रता निर्णय नहीं निकाला गया है।',
    completeBanner: 'सभी शामिल दस्तावेज़ पढ़े गए। केवल दस्तावेज़-स्तरीय साक्ष्य — बोली से पहले सत्यापित करें।',
    tabs: { requirements: 'आवश्यकताएँ', changes: 'संशोधन', conflicts: 'विवाद', documents: 'दस्तावेज़', boq: 'BOQ तालिका', checklist: 'चेकलिस्ट' },
    viewSource: 'स्रोत देखें',
    reviewBlocked: 'अवरुद्ध — अनसुलझे विवाद या अपूर्ण संशोधन श्रृंखलाएँ शेष हैं।',
    reviewReady: 'समीक्षा तैयार (केवल साक्ष्य-आधारित; अंतिम निर्णय बोलीदाता का है)।',
    lotFilterAll: 'सभी लॉट',
    exportJson: 'JSON निर्यात',
    printBrief: 'प्रिंट करें',
    noEvidence: 'कोई मान्यता प्राप्त आवश्यकता नहीं निकाली गई।',
    formulaUnavailable: 'फ़ॉर्मूला (कैश्ड मान उपलब्ध नहीं)',
    subtotal: 'उप-योग',
    originalExcerpt: 'मूल अंश',
    previewUnavailable: 'स्रोत देखने के लिए कोई आवश्यकता, BOQ पंक्ति या चेकलिस्ट आइटम चुनें।',
    included: 'शामिल',
    excluded: 'हटाया गया',
    remove: 'हटाएँ',
  },
};

const FIELD_LABELS = {
  en: {
    min_avg_annual_turnover: 'Average annual turnover',
    annual_turnover: 'Annual turnover (each year)',
    tender_fee: 'Tender fee including GST',
    experience_window_years: 'Experience window (years)',
    performance_security_pct: 'Performance security',
    physical_submission_deadline: 'Original documents due',
    pre_bid_meeting: 'Pre-bid meeting',
    corrigendum_number: 'Corrigendum number',
    min_experience_years: 'Minimum experience',
    years_in_business: 'Years in business',
    emd_amount: 'Earnest money deposit',
    emd_required: 'EMD required',
    epbg_percentage: 'Performance guarantee',
    epbg_months: 'ePBG duration',
    submission_deadline: 'Submission deadline',
    bid_opening_date: 'Bid opening',
    bid_validity_days: 'Bid validity',
    estimated_bid_value: 'Estimated bid value',
    contract_period: 'Contract period',
    tender_id: 'Bid number',
    local_office: 'Local office or branch',
    vehicle_registration: 'Vehicle registration',
    buyer: 'Buyer / Beneficiary',
    tender_description: 'Item / Service description',
    ministry: 'Ministry',
    department: 'Department',
    organization: 'Organization',
  },
  hi: {
    min_avg_annual_turnover: 'न्यूनतम औसत वार्षिक कारोबार',
    annual_turnover: 'वार्षिक कारोबार (प्रत्येक वर्ष)',
    tender_fee: 'जीएसटी सहित निविदा शुल्क',
    experience_window_years: 'अनुभव की अवधि (वर्ष)',
    performance_security_pct: 'कार्यपूर्ति प्रतिभूति',
    physical_submission_deadline: 'मूल दस्तावेज़ जमा करने की अंतिम तिथि',
    pre_bid_meeting: 'प्री-बिड बैठक',
    corrigendum_number: 'संशोधन पत्र संख्या',
    min_experience_years: 'प्रासंगिक अनुभव के वर्ष',
    years_in_business: 'व्यवसाय के वर्ष',
    emd_amount: 'बयाना राशि (EMD)',
    emd_required: 'EMD आवश्यक',
    epbg_percentage: 'निष्पादन गारंटी',
    epbg_months: 'ePBG अवधि',
    submission_deadline: 'बोली जमा करने की अंतिम तिथि',
    bid_opening_date: 'बोली खोलने की तिथि',
    bid_validity_days: 'बोली वैधता',
    estimated_bid_value: 'अनुमानित बोली मूल्य',
    contract_period: 'अनुबंध अवधि',
    tender_id: 'बोली संख्या',
    local_office: 'स्थानीय कार्यालय या शाखा',
    vehicle_registration: 'वाहन पंजीकरण',
    buyer: 'क्रेता / लाभार्थी',
    tender_description: 'वस्तु / सेवा विवरण',
    ministry: 'मंत्रालय',
    department: 'विभाग',
    organization: 'संगठन',
  },
};

function formatInrExact(val) {
  if (val === null || val === undefined) return '—';
  const s = String(val);
  const [intPart, frac] = s.split('.');
  const digits = intPart.replace(/[^0-9]/g, '');
  if (!digits) return s;
  let grouped = digits.length <= 3 ? digits : digits.slice(-3);
  let rest = digits.slice(0, -3);
  while (rest.length > 0) {
    grouped = rest.slice(-2) + ',' + grouped;
    rest = rest.slice(0, -2);
  }
  const sign = s.startsWith('-') ? '-' : '';
  return `${sign}₹${grouped}${frac ? '.' + frac : ''}`;
}

function formatEvidenceValue(row, lang) {
  const f = row.field;
  const v = row.value;
  if (v === null || v === undefined) return '—';
  if (['min_avg_annual_turnover', 'annual_turnover', 'estimated_bid_value', 'emd_amount', 'tender_fee'].includes(f)) {
    return formatInrExact(v);
  }
  if (f === 'emd_required') {
    return v ? (lang === 'hi' ? 'आवश्यक' : 'Required') : (lang === 'hi' ? 'आवश्यक नहीं' : 'Not required');
  }
  if (f === 'epbg_percentage' || f === 'performance_security_pct') return `${v}%`;
  return String(v);
}

export default function PackageWorkspace({ packageId, initialRunId, initialMode, onBack, onSelectRun }) {
  const [showFiles, setShowFiles] = useState(false);
  const openedRun = useRef(null);
  const [pkg, setPkg] = useState(null);
  const [manifest, setManifest] = useState([]);
  const [fallbackRunId, setActiveRunId] = useState(null);
  const activeRunId = initialRunId || fallbackRunId;
  const [runStatus, setRunStatus] = useState(null);
  const [report, setReport] = useState(null);
  const [changesData, setChangesData] = useState(null);
  const [conflictsData, setConflictsData] = useState(null);
  const [lotFilter, setLotFilter] = useState('');
  const [mode, setMode] = useState(initialMode || 'quick');
  const modeInitializedRef = useRef(Boolean(initialMode));
  const [lang, setLang] = useState(() => localStorage.getItem('ta_lang') || 'en');
  const [tab, setTab] = useState('requirements');
  const [selectedSource, setSelectedSource] = useState(null);
  const [asyncPreview, setAsyncPreview] = useState(null);
  const [uploadReport, setUploadReport] = useState(null);
  const [busy, setBusy] = useState(false);
  const [reviewBusy, setReviewBusy] = useState(false);
  const [error, setError] = useState('');
  const [reviewError, setReviewError] = useState('');

  const fileInputRef = useRef(null);
  const folderInputRef = useRef(null);

  const L = UI_TEXT[lang] || UI_TEXT.en;
  const FL = FIELD_LABELS[lang] || FIELD_LABELS.en;

  const loadPackage = useCallback(async () => {
    try {
      const [pRes, mRes, rRes] = await Promise.all([
        api.get(`/tenders/${packageId}`),
        api.get(`/tenders/${packageId}/documents`),
        api.get(`/tenders/${packageId}/runs`),
      ]);
      setPkg(pRes.data);
      setManifest(mRes.data);
      if (!modeInitializedRef.current && pRes.data?.default_mode) {
        modeInitializedRef.current = true;
        setMode(pRes.data.default_mode);
      }
      if (!activeRunId) {
        const target = initialRunId || pRes.data.latest_run_id || rRes.data[0]?.id || null;
        if (target) setActiveRunId(target);
      }
    } catch (err) {
      setError(err.response?.data?.detail || 'Could not load tender package.');
    }
  }, [packageId, activeRunId, initialRunId]);

  useEffect(() => {
    let cancelled = false;
    Promise.all([
      api.get(`/tenders/${packageId}`),
      api.get(`/tenders/${packageId}/documents`),
      api.get(`/tenders/${packageId}/runs`),
    ]).then(([pRes, mRes, rRes]) => {
      if (cancelled) return;
      setPkg(pRes.data);
      setManifest(mRes.data);
      if (!modeInitializedRef.current && pRes.data?.default_mode) {
        modeInitializedRef.current = true;
        setMode(pRes.data.default_mode);
      }
      if (!activeRunId) {
        const target = initialRunId || pRes.data.latest_run_id || rRes.data[0]?.id || null;
        if (target) setActiveRunId(target);
      }
    }).catch((err) => {
      if (!cancelled) setError(err.response?.data?.detail || 'Could not load tender package.');
    });
    return () => { cancelled = true; };
  }, [packageId, activeRunId, initialRunId]);

  const fetchRunOutputs = useCallback(async (runIdToFetch, currentLang, currentLot) => {
    const lotParams = currentLot ? { lot: currentLot } : {};
    const [repRes, chgRes, cnfRes] = await Promise.all([
      api.get(`/tenders/${packageId}/runs/${runIdToFetch}/report`, {
        params: { language: currentLang, ...lotParams },
      }),
      api.get(`/tenders/${packageId}/runs/${runIdToFetch}/changes`),
      api.get(`/tenders/${packageId}/runs/${runIdToFetch}/conflicts`, {
        params: { state: 'all', ...lotParams },
      }),
    ]);
    return { report: repRes.data, changes: chgRes.data, conflicts: cnfRes.data };
  }, [packageId]);

  // Poll active run ONLY while queued or running; stop when terminal or unmounted
  useEffect(() => {
    if (!activeRunId) return;
    let cancelled = false;
    let timer = null;

    const poll = async () => {
      try {
        const res = await api.get(`/tenders/${packageId}/runs/${activeRunId}`);
        if (cancelled) return;
        setRunStatus(res.data);
        if (res.data.status === 'done') {
          const bundle = await fetchRunOutputs(activeRunId, lang, lotFilter);
          if (!cancelled) {
            setReport(bundle.report);
            if (openedRun.current !== activeRunId) {
              openedRun.current = activeRunId;
              const first = bundle.report.evidence?.find(e => e.field !== 'document' && e.source);
              const item = bundle.report.boq_items?.[0];
              setTab(!first && item ? 'boq' : 'requirements');
              setSelectedSource(first || item ? sourceFor(first || item) : null);
              setShowFiles(false);
            }
            setChangesData(bundle.changes);
            setConflictsData(bundle.conflicts);
            loadPackage();
          }
          return;
        }
        if (res.data.status === 'failed' || res.data.status === 'cancelled') {
          loadPackage();
          return;
        }
        timer = setTimeout(poll, 700);
      } catch (err) {
        if (!cancelled) setError(err.response?.data?.detail || 'Failed to check run status.');
      }
    };

    poll();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [packageId, activeRunId, lang, lotFilter, loadPackage, fetchRunOutputs]);

  // Derive PDF/image preview synchronously; fetch async JSON only for DOCX/spreadsheet
  const imagePreview = useMemo(() => {
    if (!selectedSource || !activeRunId) return null;
    const { document_id, kind, page } = selectedSource;
    const docEntry = manifest.find((d) => d.document_id === document_id);
    const name = docEntry?.display_name || selectedSource.document_name || '';
    const suffix = name.split('.').pop()?.toLowerCase();
    if (suffix === 'pdf' || kind === 'pdf') {
      const p = page && page > 0 ? page : 1;
      return {
        type: 'image',
        url: `/api/tenders/${packageId}/runs/${activeRunId}/documents/${document_id}/preview?page=${p}`,
        docName: name,
        page: p,
        bbox: selectedSource.bbox,
      };
    }
    if (['jpg', 'jpeg', 'png'].includes(suffix) || kind === 'image') {
      return {
        type: 'image',
        url: `/api/tenders/${packageId}/runs/${activeRunId}/documents/${document_id}/preview`,
        docName: name,
      };
    }
    return null;
  }, [selectedSource, activeRunId, packageId, manifest]);

  useEffect(() => {
    if (!selectedSource || !activeRunId || imagePreview) return;
    let cancelled = false;
    const { document_id, kind, locator } = selectedSource;
    const docEntry = manifest.find((d) => d.document_id === document_id);
    const name = docEntry?.display_name || selectedSource.document_name || '';
    const suffix = name.split('.').pop()?.toLowerCase();

    if (suffix === 'docx' || kind === 'docx') {
      const pIdx = locator?.paragraph_index || 1;
      api.get(`/tenders/${packageId}/runs/${activeRunId}/documents/${document_id}/preview`, {
        params: { paragraph_index: pIdx },
      }).then((r) => {
        if (!cancelled) setAsyncPreview({ source: selectedSource, key: locator?.block_id || document_id, type: 'docx', ...r.data, highlightBlock: locator?.block_id });
      }).catch(() => { if (!cancelled) setAsyncPreview(null); });
    } else if (['xlsx', 'xls', 'csv'].includes(suffix) || kind === 'spreadsheet') {
      const startRow = Math.max(1, (locator?.row || 1) - 5);
      api.get(`/api/tenders/${packageId}/runs/${activeRunId}/documents/${document_id}/preview`, {
        baseURL: '',
        params: { sheet: locator?.sheet, start_row: startRow, max_rows: 20, max_cols: 12 },
      }).then((r) => {
        if (!cancelled) setAsyncPreview({ source: selectedSource, key: locator?.range || document_id, type: 'spreadsheet', ...r.data, highlightRange: locator?.range });
      }).catch(() => { if (!cancelled) setAsyncPreview(null); });
    }
    return () => { cancelled = true; };
  }, [selectedSource, activeRunId, packageId, manifest, imagePreview]);

  const previewData = imagePreview || (asyncPreview?.source === selectedSource ? asyncPreview : null);

  const handleLanguageChange = (nextLang) => {
    setLang(nextLang);
    localStorage.setItem('ta_lang', nextLang);
    // Report re-fetches automatically via activeRunId + lang effect without re-running analysis
  };

  const handleUploadFiles = async (fileList) => {
    if (!fileList || fileList.length === 0) return;
    setBusy(true);
    setError('');
    const summary = [];
    for (const f of Array.from(fileList)) {
      const fd = new FormData();
      fd.append('file', f);
      if (f.webkitRelativePath) fd.append('relative_path', f.webkitRelativePath);
      try {
        const res = await api.post(`/tenders/${packageId}/documents`, fd, {
          headers: { 'Content-Type': 'multipart/form-data' },
        });
        summary.push({ name: f.name, ...res.data });
      } catch (err) {
        summary.push({ name: f.name, status: 'error', reason: err.response?.data?.detail || 'Upload failed' });
      }
    }
    setUploadReport(summary);
    await loadPackage();
    setBusy(false);
  };

  const handleStartRun = async () => {
    setBusy(true);
    setError('');
    setReport(null);
    try {
      const res = await api.post(`/tenders/${packageId}/runs`, { mode, language: lang });
      const newRunId = res.data.run_id;
      setActiveRunId(newRunId);
      setRunStatus({ id: newRunId, status: res.data.status, progress: 0 });
      if (onSelectRun) onSelectRun(newRunId);
    } catch (err) {
      setError(err.response?.data?.detail || 'Could not start analysis.');
    }
    setBusy(false);
  };

  const handleCancelRun = async () => {
    if (!activeRunId) return;
    await api.post(`/tenders/${packageId}/runs/${activeRunId}/cancel`);
    const res = await api.get(`/tenders/${packageId}/runs/${activeRunId}`);
    setRunStatus(res.data);
  };

  const handleSubmitReview = async (payload) => {
    if (!activeRunId) return;
    setReviewBusy(true);
    setReviewError('');
    try {
      const expectedRev = report?.report_revision || conflictsData?.report_revision || 1;
      await api.post(`/tenders/${packageId}/runs/${activeRunId}/reviews`, {
        ...payload,
        expected_revision: expectedRev,
        idempotency_key: (typeof crypto !== 'undefined' && crypto.randomUUID)
          ? crypto.randomUUID()
          : `${Date.now()}-${Math.random()}`,
      });
      const bundle = await fetchRunOutputs(activeRunId, lang, lotFilter);
      setReport(bundle.report);
      setChangesData(bundle.changes);
      setConflictsData(bundle.conflicts);
    } catch (err) {
      if (err.response?.status === 409) {
        setReviewError(err.response?.data?.detail || 'Report was updated; refreshed latest revision.');
        const bundle = await fetchRunOutputs(activeRunId, lang, lotFilter);
        setReport(bundle.report);
        setChangesData(bundle.changes);
        setConflictsData(bundle.conflicts);
      } else {
        setReviewError(err.response?.data?.detail || 'Failed to save review decision.');
      }
    }
    setReviewBusy(false);
  };

  const handleToggleChecklist = async (item) => {
    if (!activeRunId) return;
    const nextVal = !item.completed;
    await api.patch(`/tenders/${packageId}/runs/${activeRunId}/checklist/${item.id}`, {
      completed: nextVal,
    });
    setReport((prev) => prev ? {
      ...prev,
      checklist: prev.checklist.map((c) => c.id === item.id ? { ...c, completed: nextVal } : c),
    } : prev);
  };

  const handleExportJson = () => {
    if (!activeRunId) return;
    const url = `/api/tenders/${packageId}/runs/${activeRunId}/export?language=${encodeURIComponent(lang)}&download=1`;
    const a = document.createElement('a');
    a.href = url;
    a.download = `tenderaudit-${packageId.slice(0, 8)}-${lang}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
  };

  const scalarRequirements = useMemo(
    () => (report?.evidence || []).filter((e) => e.field !== 'document'),
    [report],
  );

  const hi = lang === 'hi';
  const running = ['queued', 'running'].includes(runStatus?.status);
  const expanded = !report || showFiles;
  const coverage = report?.coverage;
  const blocked = report?.review_status === 'blocked';
  const partial = coverage?.status !== 'complete' || report?.review_status === 'review_required';
  const changes = (report?.effective_requirements || []).filter(r => r.disposition !== 'unchanged');
  const roleLabel = role => roleNames[lang]?.[ROLES.indexOf(role)] || role;
  return (
    <div className="pkg-workspace" lang={lang}>
      <button className="pkg-back" onClick={onBack}><ArrowLeft size={14} /> {L.back}</button>
      <div className="pkg-heading">
        <div className="pkg-identity">
          <h1>{pkg?.title || 'Tender Package'}</h1>
          <div className="pkg-meta">
            {pkg?.bid_reference && <span>{pkg.bid_reference}</span>}
            {report?.metadata?.buyer && <span>{report.metadata.buyer}</span>}
          </div>
          {report?.metadata?.tender_description && <p>{report.metadata.tender_description}</p>}
        </div>
        <div className="pkg-actions">
          <div className="filter-toggle" role="group" aria-label={L.langLabel}>
            <button className={lang === 'en' ? 'active' : ''} onClick={() => handleLanguageChange('en')}>English</button>
            <button className={lang === 'hi' ? 'active' : ''} onClick={() => handleLanguageChange('hi')}>हिन्दी</button>
          </div>
          {report && (
            <>
              <button className="btn-secondary" onClick={handleExportJson} style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <Download size={15} /> {L.exportJson}
              </button>
              <button className="btn-secondary" onClick={() => window.print()} style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <Printer size={15} /> {L.printBrief}
              </button>
            </>
          )}
        </div>
      </div>

      {error && (
        <div role="alert" style={{ padding: '10px 14px', borderRadius: 8, background: 'rgba(220,38,38,0.1)', color: 'var(--error)', marginBottom: 16 }}>
          {error}
        </div>
      )}

      {/* Draft Manifest & Controls */}
      <section className="pkg-files">
        <div className="pkg-toolbar">
          <button className="pkg-toggle" aria-expanded={expanded} disabled={!report}
            onClick={() => setShowFiles(v => !v)}>
            <Files size={17} /> {L.draftTitle}
            <span>{manifest.filter(d => d.included).length}/{manifest.length}</span>
            {report && (expanded ? <ChevronDown size={15}/> : <ChevronRight size={15}/>)}
          </button>
          <div className="pkg-actions">
            <input ref={fileInputRef} type="file" multiple hidden accept=".pdf,.docx,.xlsx,.xls,.csv,.jpg,.jpeg,.png,.zip" onChange={(e) => { setShowFiles(true); handleUploadFiles(e.target.files); }} />
            <input ref={folderInputRef} type="file" hidden webkitdirectory="" directory="" onChange={(e) => { setShowFiles(true); handleUploadFiles(e.target.files); }} />
            <button className="btn-secondary" disabled={busy || running} onClick={() => fileInputRef.current?.click()} style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
              <Upload size={15} /> {L.addFiles}
            </button>
            <button className="btn-secondary" disabled={busy || running} onClick={() => folderInputRef.current?.click()} style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
              <FolderOpen size={15} /> {L.addFolder}
            </button>
            <select disabled={running} value={mode} onChange={(e) => setMode(e.target.value)} aria-label="Review mode" style={{ padding: '6px 10px', borderRadius: 8, border: '1px solid var(--border)', background: 'var(--bg)', color: 'var(--text)' }}>
              <option value="quick">{L.modeQuick}</option>
              <option value="full">{L.modeFull}</option>
            </select>
            <button
            className="btn-primary"
            disabled={busy || manifest.filter((d) => d.included).length === 0 || (runStatus && ['queued', 'running'].includes(runStatus.status))}
            onClick={handleStartRun}
          >
              {runStatus && ['queued', 'running'].includes(runStatus.status) ? L.analyzing : L.analyze}
            </button>
          </div>
        </div>

        {uploadReport && (
          <div style={{ fontSize: '0.82rem', marginBottom: 10, padding: 8, borderRadius: 8, background: 'var(--bg)' }}>
            {uploadReport.map((u, i) => (
              <div key={i}>
                <b>{u.name}</b>: {u.status} {u.totals ? `(accepted: ${u.totals.accepted}, duplicate: ${u.totals.duplicate}, unsupported: ${u.totals.unsupported}, quarantined: ${u.totals.quarantined})` : ''} {u.reason || ''}
              </div>
            ))}
          </div>
        )}

        <fieldset hidden={!expanded} disabled={running || busy} className="pkg-list">
          {manifest.map((doc) => (
            <div key={doc.document_id} className="pkg-doc">
              <div className="pkg-filename">
                {/\.(xlsx?|csv)$/i.test(doc.display_name) ? <FileSpreadsheet size={17}/> : <FileText size={17}/>}
                <span>{doc.display_name}</span>
                {doc.archive_lineage && <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>({doc.archive_lineage.join(' › ')})</span>}
                {doc.identity_warnings?.length > 0 && (
                  <span style={{ fontSize: '0.75rem', color: 'var(--warning, #d97706)' }}>{doc.identity_warnings.join(', ')}</span>
                )}
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <select
                  value={doc.role}
                  aria-label={`Role for ${doc.display_name}`}
                  onChange={async (e) => {
                    await api.patch(`/tenders/${packageId}/documents/${doc.document_id}`, { role: e.target.value });
                    loadPackage();
                  }}
                  style={{ padding: '4px 8px', borderRadius: 6, border: '1px solid var(--border)', background: 'var(--surface)', color: 'var(--text)' }}
                >
                  {ROLES.map((r) => <option key={r} value={r}>{roleLabel(r)}</option>)}
                </select>
                <button
                  className="btn-secondary"
                  onClick={async () => {
                    await api.patch(`/tenders/${packageId}/documents/${doc.document_id}`, { included: !doc.included });
                    loadPackage();
                  }}
                >
                  {doc.included ? L.included : L.excluded}
                </button>
                <button
                  aria-label={`${L.remove} ${doc.display_name}`}
                  className="btn-secondary"
                  onClick={async () => {
                    await api.delete(`/tenders/${packageId}/documents/${doc.document_id}`);
                    loadPackage();
                  }}
                >
                  <Trash2 size={14} />
                </button>
              </div>
            </div>
          ))}
        </fieldset>
      </section>

      {/* Run Status */}
      {runStatus && ['queued', 'running', 'failed', 'cancelled'].includes(runStatus.status) && (
        <section className="pkg-progress" role="status">
          <div>
            <strong>{running ? (hi ? 'दस्तावेज़ों का विश्लेषण' : 'Analyzing documents') :
              runStatus.status === 'failed' ? (hi ? 'विश्लेषण विफल' : 'Analysis failed') : (hi ? 'विश्लेषण रद्द' : 'Analysis cancelled')}</strong>
            {running && <><span>{runStatus.progress}%</span><progress value={runStatus.progress} max="100" /></>}
            <div style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>
              {runStatus.error_detail || runStatus.progress_message || ''}
            </div>
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            {['queued', 'running'].includes(runStatus.status) && (
              <button className="btn-secondary" onClick={handleCancelRun} style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <XCircle size={15} /> {L.cancel}
              </button>
            )}
            {pkg?.latest_run_id && pkg.latest_run_id !== activeRunId && (
              <button className="btn-secondary" onClick={() => setActiveRunId(pkg.latest_run_id)} style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <RefreshCw size={15} /> Latest successful report
              </button>
            )}
          </div>
        </section>
      )}

      {/* Report & Split Source Viewer */}
      {report && (
        <>
          <div className="pkg-overview" data-testid="review-status-banner" data-status={blocked ? 'blocked' : partial ? 'partial' : 'ready'}>
            <strong>{blocked ? L.reviewBlocked : partial ? (hi ? 'समीक्षा आवश्यक' : 'Review required') : (hi ? 'समीक्षा के लिए तैयार' : 'Ready for review')}</strong>
            <span>{coverage?.analyzed_count}/{coverage?.included_count} {hi ? 'दस्तावेज़ पढ़े गए' : 'files processed'}</span>
            <span>{report.boq_items?.length || 0} {hi ? 'BOQ पंक्तियाँ' : 'BOQ rows'}</span>
            {report.amendment_coverage?.instructions_extracted > 0 && <span>{report.amendment_coverage.applied_count}/{report.amendment_coverage.instructions_extracted} {hi ? 'संशोधन लागू' : 'amendments applied'}</span>}
            {(coverage?.documents || []).filter(d => d.stage === 'quick_fallback' || d.status === 'failed').map(d =>
              <div key={d.document_id} role="status"><strong>{d.display_name}</strong> · {d.stage === 'quick_fallback'
                ? (hi ? 'AI उपलब्ध नहीं है। केवल त्वरित समीक्षा दिखाई गई है।' : 'Full AI unavailable. Showing Quick review only.')
                : (d.error || (hi ? 'दस्तावेज़ पढ़ा नहीं जा सका' : 'Document processing failed'))}</div>)}
            {partial && <div>{(coverage?.documents || []).filter(d => d.status === 'no_evidence').map(d =>
              <p key={d.document_id}>{d.display_name} · {L.noEvidence}</p>)}
              {hi ? 'बोली से पहले अधूरी जानकारी की जाँच करें।' : 'Check incomplete sources before bidding.'}</div>}
                {(report.blocking_reasons || []).length > 0 && (
                  <ul style={{ margin: '6px 0 0 18px', fontSize: '0.82rem' }}>
                    {report.blocking_reasons.map((br, idx) => (
                      <li key={idx}>
                        {typeof br === 'string'
                          ? br
                          : (br?.message || `${br?.field || br?.target_key || 'Conflict'}${br?.lot ? ` (${br.lot})` : ''}: ${br?.code || 'blocked'}`)}
                      </li>
                    ))}
                  </ul>
                )}
          </div>

            {(report.archive_outcomes || []).length > 0 && (
              <div className="ta-p43-archive-outcomes" data-testid="archive-outcomes-box">
                <strong>Archive omissions ({report.archive_outcomes.length}):</strong>{' '}
                {report.archive_outcomes.map((ao, idx) => (
                  <span key={idx} className="ta-badge">{ao.name || ao.filename}: {ao.status}</span>
                ))}
              </div>
            )}

          {report.review_notes?.length > 0 && (
            <details className="pkg-notes" open={partial || blocked}>
              <summary>{hi ? 'समीक्षा नोट्स' : 'Review notes'} ({report.review_notes.length})</summary>
              {report.review_notes.map((n, i) => <p key={i}>{n}</p>)}
            </details>
          )}
          <div className="bid-columns">
          <section className="bid-panel">
            {(() => {
              const lots = Array.from(new Set((report.effective_requirements || []).map((r) => r.lot).filter(Boolean)));
              if (lots.length === 0) return null;
              return (
                <div style={{ marginBottom: 10, display: 'flex', alignItems: 'center', gap: 8 }}>
                  <select
                    aria-label="Filter by lot"
                    value={lotFilter}
                    onChange={(e) => setLotFilter(e.target.value)}
                    style={{ padding: '4px 8px', borderRadius: 6, border: '1px solid var(--border)', background: 'var(--surface)', color: 'var(--text)', fontSize: '0.82rem' }}
                  >
                    <option value="">{L.lotFilterAll}</option>
                    {lots.map((lt) => <option key={lt} value={lt}>{lt}</option>)}
                  </select>
                </div>
              );
            })()}

            <div className="bid-tabs">
              {Object.entries(L.tabs).map(([k, label]) => {
                const openCount = k === 'conflicts'
                  ? (conflictsData?.conflicts || []).filter((c) => c.blocking || c.status === 'CONFLICT' || c.status === 'REVIEW_REQUIRED').length
                  : 0;
                return (
                  <button key={k} aria-pressed={tab === k} onClick={() => setTab(k)} data-testid={`tab-${k}`}>
                    {label}{openCount > 0 ? ` (${openCount})` : ''}
                  </button>
                );
              })}
            </div>

            {tab === 'requirements' && (
              <div className="pkg-results">
                <EligibilityTerms report={report} hi={hi} onSource={setSelectedSource} />
                {changes.length > 0 && (
                  <div className="ta-p43-eff-list" data-testid="effective-requirements-list">
                    {changes.map((er) => (
                      <div key={er.target_key} className="ta-p43-eff-row">
                        <div>
                          <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                            {FL[er.field] || er.field}{er.lot ? ` · ${er.lot}` : ''}{er.subject && er.subject !== 'bidder' ? ` · ${er.subject}` : ''}
                          </div>
                          <strong>{er.effective_value != null ? formatEvidenceValue({ field: er.field, value: er.effective_value }, lang) : (er.effective_raw_text || '—')}</strong>
                        </div>
                        <span className={`ta-badge ta-badge-${er.disposition || 'unchanged'}`}>{er.disposition || er.status}</span>
                      </div>
                    ))}
                  </div>
                )}
                {scalarRequirements.length === 0 ? <p>{L.noEvidence}</p> : scalarRequirements.map((row, i) => {
                  const isSel = Boolean(
                    selectedSource &&
                    selectedSource.document_id === row.document_id &&
                    selectedSource.exact_text === row.source?.exact_text
                  );
                  return (
                    <button
                      key={row.evidence_id || i}
                      className="finding"
                      aria-pressed={isSel}
                      onClick={() => setSelectedSource(sourceFor(row))}
                    >
                      <div>
                        <span>{FL[row.field] || row.field.replaceAll('_', ' ')}{row.lot && ' · ' + row.lot}</span>
                        <small>{row.document_name}{row.source?.page > 0 && ' · ' + (hi ? 'पृष्ठ ' : 'p. ') + row.source.page}{row.ocr && ' · OCR'}</small>
                      </div>
                      <strong>{row.conflict ? '⚠ ' : ''}{formatEvidenceValue(row, lang)}</strong>
                      <ChevronRight size={15}/>
                    </button>
                  );
                })}
              </div>
            )}

            {tab === 'changes' && (
              <ChangesPanel
                changesData={changesData}
                labels={report.labels || {}}
                language={lang}
                onViewSource={(src) => setSelectedSource(src)}
              />
            )}

            {tab === 'conflicts' && (
              <ConflictsPanel
                conflictsData={conflictsData}
                reviewEvents={report.review_events || []}
                labels={report.labels || {}}
                language={lang}
                busy={reviewBusy}
                error={reviewError}
                onSubmitReview={handleSubmitReview}
                onViewSource={(src) => setSelectedSource(src)}
              />
            )}

            {tab === 'documents' && (
              <div style={{ display: 'grid', gap: 8 }}>
                {(report.coverage?.documents || []).map((d) => (
                  <div key={d.document_id} style={{ padding: 10, borderRadius: 8, border: '1px solid var(--border)', background: 'var(--bg)' }}>
                    <strong>{d.display_name}</strong> · <span>{d.status}</span> · <span>{roleLabel(d.role)}</span>
                    {d.error && <div style={{ color: 'var(--error)', fontSize: '0.82rem' }}>{d.error}</div>}
                  </div>
                ))}
              </div>
            )}

            {tab === 'boq' && (
              <div className="pkg-boq" style={{ overflowX: 'auto' }}>
                {(report.boq_items || []).length === 0 ? <p>No BOQ rows extracted.</p> : (
                  <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.84rem' }}>
                    <thead>
                      <tr>
                        <th align="left">Item</th>
                        <th align="right">Qty</th>
                        <th align="right">{hi ? 'दर' : 'Rate'}</th>
                        <th align="right">Total</th>
                      </tr>
                    </thead>
                    <tbody>
                      {report.boq_items.map((b, idx) => (
                        <tr
                          aria-selected={selectedSource?.document_id === b.document_id && selectedSource?.locator?.range === b.source?.locator?.range && selectedSource?.locator?.sheet === b.sheet}
                          key={b.line_id || idx}
                          onClick={() => b.source && setSelectedSource({
                            document_id: b.document_id,
                            document_name: b.document_name,
                            kind: b.source.kind || 'spreadsheet',
                            locator: b.source.locator,
                            exact_text: b.source.exact_text,
                          })}
                          style={{ cursor: 'pointer', borderTop: '1px solid var(--border)' }}
                        >
                          <td>
                            {b.section && report.boq_items[idx - 1]?.section !== b.section && <div><strong>{b.section}</strong></div>}
                            {b.item_name}
                            {b.is_summary_total && <span style={{ marginLeft: 6, fontSize: '0.72rem', opacity: 0.7 }}>({L.subtotal})</span>}
                          </td>
                          <td align="right">{b.quantity_exact ?? b.quantity ?? '—'} {b.unit || ''}</td>
                          <td className="pkg-price" align="right">{b.price_status === 'unquoted' ? (hi ? 'दर नहीं भरी' : 'Unquoted')
                            : b.price_status === 'unavailable' ? L.formulaUnavailable
                            : (b.quoted_rate_exact ?? b.estimated_rate_exact) != null
                              ? formatInrExact(b.quoted_rate_exact ?? b.estimated_rate_exact) : '—'}</td>
                          <td className={b.total_cache_unavailable ? undefined : "pkg-price"} align="right">
                            {b.total_cache_unavailable ? L.formulaUnavailable : (b.total_exact ? formatInrExact(b.total_exact) : '—')}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            )}

            {tab === 'checklist' && (
              <div style={{ display: 'grid', gap: 8 }}>
                {(report.checklist || []).map((item) => (
                  <div key={item.id} className="ta-checklist-row" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, padding: 8, borderRadius: 8, border: '1px solid var(--border)', background: 'var(--bg)' }}>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 8, flex: 1, cursor: 'pointer' }}>
                      <input type="checkbox" checked={item.completed} onChange={() => handleToggleChecklist(item)} />
                      <span>
                        <CheckSquare size={14} style={{ marginRight: 6, verticalAlign: 'middle' }} />
                        {item.label}
                        {['conditional', 'optional'].includes(item.evidence_ref?.applicability) &&
                          <small> · {termNames[item.evidence_ref.applicability][hi ? 1 : 0]}</small>}
                      </span>
                    </label>
                    {item.evidence_ref && (
                      <button
                        type="button"
                        className="btn-secondary"
                        data-testid={`checklist-view-source-${item.id}`}
                        onClick={() => setSelectedSource(item.evidence_ref)}
                        style={{ padding: '4px 10px', fontSize: '0.78rem' }}
                      >
                        {L.viewSource}
                      </button>
                    )}
                  </div>
                ))}
              </div>
            )}
          </section>

          {/* Split Source Viewer */}
          <section className={`source-column ${previewData?.type === 'image' ? 'pkg-image' : ''}`} style={{ background: 'var(--surface)', border: '1px solid var(--border)', borderRadius: 12, padding: 16 }}>
            {selectedSource && (
              <div className="ta-source-header">
                <div className="ta-source-title">
                  <strong>{selectedSource.document_name || 'Source document'}</strong>
                  {selectedSource.page ? <span> · Page {selectedSource.page}</span> : null}
                </div>
                <button
                  type="button"
                  className="ta-staged-remove"
                  aria-label="Close source preview"
                  onClick={() => setSelectedSource(null)}
                >
                  <X size={15} />
                </button>
              </div>
            )}
            {!selectedSource && <div className="pkg-empty"><FileText size={28}/><strong>{hi ? 'मूल दस्तावेज़' : 'Source preview'}</strong><p>{L.previewUnavailable}</p></div>}
            {previewData?.type === 'image' && (
              <>
                <PageViewer
                  source={{ page: previewData.page || 1, bbox: previewData.bbox, top: selectedSource?.top, height: selectedSource?.height }}
                  doc={{ name: previewData.docName }}
                  image={previewData.url}
                />
                {selectedSource?.exact_text && (
                  <div className="evidence-note" style={{ marginTop: 10 }}>
                    <b>{L.originalExcerpt}</b>
                    <p>{selectedSource.exact_text}</p>
                  </div>
                )}
              </>
            )}
            {previewData?.type === 'docx' && (
              <div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 10 }}>
                  <FileText size={16} /> <strong>{previewData.display_name}</strong>
                </div>
                <div style={{ display: 'grid', gap: 8, maxHeight: 460, overflowY: 'auto' }}>
                  {(previewData.blocks || []).map((blk) => (
                    <div
                      key={blk.block_id}
                      style={{
                        padding: 8,
                        borderRadius: 6,
                        background: blk.block_id === previewData.highlightBlock ? 'rgba(59,130,246,0.14)' : 'var(--bg)',
                        border: '1px solid var(--border)',
                        fontSize: '0.85rem',
                      }}
                    >
                      {blk.locator?.heading && <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>{blk.locator.heading}</div>}
                      <div>{blk.raw_text}</div>
                    </div>
                  ))}
                </div>
              </div>
            )}
            {previewData?.type === 'spreadsheet' && (
              <div className="pkg-sheet">
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 10 }}>
                  <FileSpreadsheet size={16} /> <strong>{previewData.active_sheet} · {previewData.highlightRange}</strong>
                </div>
                <div style={{ overflowX: 'auto', maxHeight: 460 }}>
                  <table key={previewData.highlightRange} style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.8rem' }}>
                    <tbody>
                      {(previewData.rows || []).filter(r => !selectedSource.locator?.row ||
                        Math.abs(r.row - selectedSource.locator.row) <= 2).map((r) => (
                        <tr key={r.row} style={{ borderBottom: '1px solid var(--border)', fontWeight: r.row === 1 ? 700 : 400 }}>
                          <td style={{ padding: '4px 6px', color: 'var(--text-muted)' }}>{r.row}</td>
                          {r.cells.map((c) => (
                            <td
                              key={c.block_id}
                              style={{
                                padding: '4px 8px',
                                background: c.locator?.range === previewData.highlightRange ? 'rgba(59,130,246,0.18)' : 'transparent',
                              }}
                            >
                              {c.display_text || c.raw_text || '—'}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
            {selectedSource && !previewData && (
              <div className="evidence-note">
                <ImageIcon size={16} /> <b>{L.originalExcerpt}</b>
                <p>{selectedSource.exact_text}</p>
              </div>
            )}
          </section>
        </div>
        </>
      )}
    </div>
  );
}
