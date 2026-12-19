import { useState } from 'react';
import { createPortal } from 'react-dom';
import { Printer, RotateCcw } from 'lucide-react';
import './BidReview.css';

const rupees = new Intl.NumberFormat('en-IN', {
  style: 'currency', currency: 'INR', minimumFractionDigits: 0, maximumFractionDigits: 2,
});

function reference(source) {
  if (!source?.page || source.page < 1) return 'Page unavailable';
  const clause = source.clause && source.clause !== 'NOT_FOUND' ? ` · Clause ${source.clause}` : '';
  return `Page ${source.page}${clause}`;
}

export default function BidReview({ result, profile, onSource, filename, evaluation }) {
  const terms = result.emd_and_exemptions || {};
  const metadata = result.metadata || {};
  const eligibility = result.eligibility_criteria || {};
  const profileCapacity = (profile?.currency || 'INR').toUpperCase() === 'INR' ? profile?.max_emd_capacity : null;
  const defaultCapacity = profileCapacity;
  const [override, setOverride] = useState(null);
  const capacity = override ?? defaultCapacity ?? '';
  const amount = terms.emd_amount;
  const quote = terms.source?.exact_text?.trim();
  const hasQuote = quote && quote !== 'NOT_FOUND';
  const inRupees = (terms.currency || 'INR').toUpperCase() === 'INR';
  const comparable = terms.emd_required === true && Number.isFinite(amount) && amount > 0
    && hasQuote && terms.source.page > 0 && inRupees;
  const isValid = capacity !== '' && Number.isSafeInteger(Number(capacity)) && Number(capacity) >= 0;
  const difference = comparable && isValid ? Number(capacity) - amount : null;
  const waived = terms.emd_required === false && hasQuote && !amount;
  const outcome = waived ? 'No deposit required' : difference == null ? 'Needs review'
    : difference < 0 ? `${rupees.format(-difference)} shortfall`
    : difference === 0 ? 'Exact amount covered' : `${rupees.format(difference)} above requirement`;
  const deadline = metadata.submission_deadline || 'Check submission deadline';
  const openQuote = <button className="overview-citation-button" onClick={() => onSource(terms.source, 'Earnest money deposit')}>{reference(terms.source)}</button>;

  return (
    <section className="bid-review">
      <div className="review-top">
        <span className="review-label">Earnest money deposit</span>
        {hasQuote && openQuote}
      </div>
      <h2>{waived ? 'Not required' : Number.isFinite(amount) ? (inRupees ? rupees.format(amount) : `${terms.currency} ${amount}`) : 'Amount unconfirmed'}</h2>
      {hasQuote && <blockquote>“{quote}”</blockquote>}
      {comparable ? (
        <>
          <div className="review-top">
            <label htmlFor="capacity">Trial capacity in rupees</label>
            <button className="review-reset" onClick={() => setOverride(null)}><RotateCcw size={14} /> Reset</button>
          </div>
          <input id="capacity" type="number" min="0" step="1" value={capacity}
            placeholder="Enter whole rupees" onChange={event => setOverride(event.target.value)} />
          <div className="review-presets">
            <button onClick={() => setOverride(String(amount))}>Match deposit</button>
            <button onClick={() => setOverride(String(Math.ceil(amount * 11 / 10)))}>Add 10% headroom</button>
          </div>
        </>
      ) : waived ? null : <p>Check the source for a required INR deposit, its amount and the cited page before comparing capacity.</p>}
      <div aria-live="polite" className={`review-outcome ${difference == null ? '' : difference < 0 ? 'short' : 'covered'}`}>
        <strong>{outcome}</strong>
        {comparable && <span>{isValid ? 'Before exemptions. Trial capacity appears in the brief only.' : 'Enter a nonnegative amount in whole rupees.'}</span>}
      </div>
      <footer>
        <div><span className="review-label">Submission deadline</span><strong>{deadline}</strong></div>
        <button className="outline-pill" onClick={() => window.print()}><Printer size={16} /> Print bid brief</button>
      </footer>
      {createPortal(
        <article className="bid-print">
          <p>TenderAudit · Bid review</p>
          <h1>{metadata.tender_id || filename}</h1>
          {result.scope_of_work?.summary !== 'NOT_FOUND' && <p>{result.scope_of_work?.summary}</p>}
          {result.evidence?.map((row, i) => <p key={i}>{row.conflict && 'Review · '}{row.field.replaceAll('_', ' ')} · {row.calculation} {String(row.value)} · {reference(row.source)}</p>)}
          <h2>Submission deadline</h2>
          <p>{deadline} · {reference(metadata.source)}</p>
          <h2>Earnest money deposit · {reference(terms.source)}</h2>
          <p>{hasQuote ? quote : 'Source clause unavailable'}</p>
          {comparable && isValid && <p>Deposit {rupees.format(amount)} · Trial capacity {rupees.format(capacity)}</p>}
          <strong>{outcome} · Capacity comparison before exemptions</strong>
          <h2>Eligibility · {reference(eligibility.source)}</h2>
          <p>{eligibility.source?.exact_text || 'Check the original eligibility criteria.'}</p>
          {evaluation && <h3>Saved bidder profile · {evaluation.eligibility_status === 'CONDITIONAL' ? 'Needs review' : evaluation.eligibility_status}</h3>}
          {evaluation?.gate_results?.map(gate => <p key={gate.gate}><b>{gate.gate} · {gate.status === 'CONDITIONAL' ? 'Needs review' : gate.status}</b> — {gate.reason}</p>)}
        </article>, document.body
      )}
    </section>
  );
}
