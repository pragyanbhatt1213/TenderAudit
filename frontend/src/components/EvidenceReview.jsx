import { useState } from 'react';
import { ChevronRight } from 'lucide-react';
import { createPortal } from 'react-dom';
import PageViewer from './PageViewer';

const labels = {
  min_avg_annual_turnover: 'Average annual turnover', annual_turnover: 'Annual turnover',
  min_experience_years: 'Minimum experience', years_in_business: 'Years in business',
  emd_amount: 'Earnest money deposit', emd_required: 'Earnest money deposit',
  epbg_percentage: 'Performance guarantee', epbg_months: 'Guarantee duration',
  submission_deadline: 'Bid deadline', bid_opening_date: 'Bid opening',
  bid_validity_days: 'Offer validity', estimated_bid_value: 'Estimated bid value',
  contract_period: 'Contract period', tender_id: 'Bid number', local_office: 'Local office or branch',
  vehicle_registration: 'Vehicle registration', document: 'Document',
};
const rupees = new Intl.NumberFormat('en-IN', { style: 'currency', currency: 'INR', minimumFractionDigits: 0 });

function format({ field, value }) {
  switch (field) {
    case 'min_avg_annual_turnover':
    case 'annual_turnover':
    case 'estimated_bid_value':
    case 'emd_amount': return rupees.format(value);
    case 'emd_required': return value ? 'Required' : 'Not required';
    case 'epbg_percentage': return value + '%';
    case 'epbg_months': return value + ' months';
    case 'min_experience_years':
    case 'years_in_business': return value + (value === 1 ? ' year' : ' years');
    case 'bid_validity_days': return value + ' days';
    default: return String(value).replace(/(Year|Month|Day)\(s\)/i, '$1s');
  }
}

export default function EvidenceReview({ result, job }) {
  const [selected, select] = useState(0);
  const [tab, setTab] = useState('Requirements');
  const [turnover, setTurnover] = useState('');
  const [checked, setChecked] = useState([]);
  const rows = result.evidence;
  const threshold = rows.find(r => r.field === 'min_avg_annual_turnover' && !r.conflict);
  const documents = rows.filter(r => r.field === 'document');
  const requirements = rows.filter(r => r.field !== 'document');
  const tabs = ['Requirements', ...(threshold ? ['Bidder fit'] : []), ...(documents.length ? ['Checklist'] : [])];
  const current = tab === 'Bidder fit' ? threshold : tab === 'Checklist' ? documents[selected] : requirements[selected] || documents[0];
  const source = { ...current.source, top: current.top, height: current.height };
  const gap = threshold?.value - Number(turnover);
  return <div className="demo live-review">
    {job.quick && createPortal(<article className="bid-print">
      <p>TenderAudit · Quick review · Partial results</p><h1>{job.filename}</h1>
      {rows.map((row, i) => <p key={i}>{row.conflict && 'Review · '}{labels[row.field]} · <b>{format(row)}</b> · p. {row.source.page} {row.calculation}
        {row.field === 'document' && (checked.includes(documents.indexOf(row)) ? ' · Ready' : ' · Pending')}</p>)}
      {threshold && turnover && <p>Trial average turnover · ₹{turnover}</p>}
    </article>, document.body)}
    {job.quick && <p>Quick review covers supported fields only. Check the PDF for missing clauses and exemptions.</p>}
    {result.review_notes?.map(note => <p role="alert" key={note}>{note}</p>)}
    <div className="bid-columns">
      <section className="bid-panel">
        <div className="bid-tabs">{tabs.map(name => <button key={name} aria-pressed={tab === name}
          onClick={() => { select(0); setTab(name); }}>{name}</button>)}</div>
        {tab === 'Requirements' && (requirements.length ? requirements.map((row, index) =>
          <button className="finding" key={index} aria-pressed={index === selected} onClick={() => select(index)}>
            <span>{labels[row.field] || row.field}</span><strong>{row.conflict && 'Review · '}{format(row)}</strong><ChevronRight size={15} />
          </button>) : <p className="bid-checks">See the checklist for document requirements.</p>)}
        {tab === 'Bidder fit' && <div className="turnover-trial">
          <h2>Turnover check</h2><p>Compare your average with the cited minimum of {format(threshold)}. Other criteria still apply.</p>
          <label htmlFor="average">Average annual turnover (₹)</label>
          <input id="average" type="number" min="0" value={turnover} onChange={e => setTurnover(e.target.value)} />
          <strong aria-live="polite">{!turnover || Number(turnover) < 0 || !Number.isSafeInteger(Number(turnover))
            ? 'Enter turnover in whole rupees' : gap > 0 ? rupees.format(gap) + ' below the minimum' : 'Meets this threshold'}</strong>
        </div>}
        {tab === 'Checklist' && <div className="bid-checks">
          <strong>{checked.length} of {documents.length} detected documents marked ready</strong>
          {documents.map((row, i) => <label key={i}><input type="checkbox" checked={checked.includes(i)}
            onChange={e => { select(i); setChecked(e.target.checked ? [...checked, i] : checked.filter(j => j !== i)); }} />{row.value}</label>)}
          <p>Verify missing rows against the original. Checks last until you leave the review.</p>
        </div>}
      </section>
      <div className="source-column">
        <PageViewer source={source} doc={{ name: 'Uploaded PDF' }} image={`/api/jobs/${job.job_id}/page/${source.page}`} />
        <div className="evidence-note"><b>{current.ocr ? 'OCR · Verify transcription' : 'PDF text'} · p. {source.page}</b>
          <p>{source.exact_text}</p>{current.calculation && <strong>{current.calculation} ≈ {format(current)}</strong>}
        </div>
      </div>
    </div>
  </div>;
}
