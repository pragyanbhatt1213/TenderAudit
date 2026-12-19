import { useState } from 'react';
import { createPortal } from 'react-dom';
import {
  ChevronRight, LayoutGrid, Moon, Plus,
  Printer, RotateCcw, Sun,
} from 'lucide-react';
import PageViewer from './PageViewer';
import BrandMark from './BrandMark';


const assetRoot = import.meta.env.BASE_URL + 'demo/';
const documents = {
  bid: { name: 'GeM bid', file: assetRoot + 'GeM-Bidding-10262878.pdf' },
  terms: { name: 'Staff car terms', file: assetRoot + '78.pdf' },
};

// Highlight coordinates are percentages of the rendered source page.
const findings = [
  { label: 'Average annual turnover', value: '₹20 lakh', doc: 'bid', page: 1, top: 55.3, height: 7.3 },
  { label: 'Similar service experience', value: '3 years', doc: 'bid', page: 1, top: 62.4, height: 6 },
  { label: 'Earnest money deposit', value: 'Not required', doc: 'bid', page: 2, top: 74.5, height: 8.4 },
  { label: 'Performance guarantee', value: '5% · 24 months', doc: 'bid', page: 3, top: 6.5, height: 7.7 },
  { label: 'Registered office or branch', value: 'Dehradun', doc: 'terms', page: 1, top: 60.8, height: 3.1 },
  { label: 'Vehicle registration', value: 'UK 07', doc: 'terms', page: 2, top: 76.4, height: 3.8 },
  { label: 'Bid deadline', value: '19 Dec 2026, 17:00', doc: 'bid', page: 1, top: 22.7, height: 3 },
  { label: 'Estimated bid value', value: '₹15 lakh', doc: 'bid', page: 2, top: 56, height: 5.8 },
  { label: 'Contract period', value: '2 years', doc: 'bid', page: 1, top: 52.4, height: 3 },
];
const checklist = [
  'Annual turnover for the last three years', 'Three years of similar service experience',
  'MSE or startup certificate, if applicable', 'GST registration', 'PAN card',
  'Technical specifications undertaking', 'Signed acceptance of terms',
  'Non-blacklisting undertaking', 'Income tax returns for three years', 'Registered local office address proof',
];
const checklistSource = { doc: 'terms', page: 3, top: 21.5, height: 37.5 };
const turnoverSource = { doc: 'terms', page: 1, top: 32.3, height: 5.6 };
const tabs = ['Requirements', 'Bidder fit', 'Checklist'];

export default function SampleTender({ theme, toggleTheme, onAnalyzeClick, repository }) {
  const [tab, setTab] = useState(tabs[0]);
  const [selected, setSelected] = useState(findings[0]);
  const [turnover, setTurnover] = useState('1500000');
  const [checked, setChecked] = useState([]);
  const gap = 2000000 - Number(turnover);
  const trial = !turnover || Number(turnover) < 0 || !Number.isSafeInteger(Number(turnover))
    ? 'Enter turnover in whole rupees'
    : gap > 0 ? `₹${gap.toLocaleString('en-IN')} below the minimum` : 'Meets the average turnover threshold';
  const source = tab === 'Checklist' ? checklistSource : tab === 'Bidder fit' ? turnoverSource : selected;

  return (
    <div className="demo">
      <header><nav>
        <a href="#home" aria-label="TenderAudit home" className="sample-brand-link"><BrandMark /></a><span className="demo-divider">/</span><span>Sample analysis</span>
        <button className="theme-switch" onClick={toggleTheme} aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} mode`}>
          {theme === 'light' ? <Moon size={17} /> : <Sun size={17} />}
        </button>
        {repository
          ? <a className="workspace-link" href={repository}>GitHub ↗</a>
          : <a className="workspace-link" href="#workspace"><LayoutGrid size={15} /> Workspace</a>}
        {onAnalyzeClick && (
          <button type="button" className="sample-analyze-btn" onClick={onAnalyzeClick}>
            <Plus size={15} /> Analyze tender
          </button>
        )}
      </nav></header>
      <main>
        <div className="bid-heading">
          <div>
            <div className="bid-id"><span>GeM</span> GEM/2026/B/8357933 <small>Example bid · Precomputed</small></div>
            <h1>Monthly SUV hiring</h1>
            <p>Cantonment Board Dehradun <span>·</span> Published 5 Dec 2026</p>
          </div>
          <button className="brief-button" onClick={() => window.print()}><Printer size={16} /> Print brief</button>
        </div>
        {repository && <p className="pages-hint">
          Select a requirement to see its source. Try a different turnover under Bidder fit
          or mark documents ready in Checklist. Changes last until you leave this review.
        </p>}
        <div className="bid-columns">
          <section className="bid-panel">
            <div className="bid-tabs">
              {tabs.map(name => <button key={name} aria-pressed={name === tab} onClick={() => setTab(name)}>{name}</button>)}
            </div>
            {tab === 'Requirements' && findings.map(item => (
              <button key={item.label} className="finding" aria-pressed={item === selected} onClick={() => setSelected(item)}>
                <span>{item.label}</span><strong>{item.value}</strong><ChevronRight size={15} />
              </button>
            ))}
            {tab === 'Bidder fit' && <div className="turnover-trial">
              <h2>Turnover check</h2>
              <p>The GeM bid specifies a three-year average of ₹20 lakh. Clause 3 of the staff car terms also refers to annual turnover. Check each year before deciding.</p>
              <label htmlFor="trial">Trial average annual turnover (₹)</label>
              <input id="trial" type="number" min="0" value={turnover} onChange={event => setTurnover(event.target.value)} />
              <strong aria-live="polite">{trial}</strong>
              <button onClick={() => setTurnover('1500000')}><RotateCcw size={14} /> Reset example</button>
            </div>}
            {tab === 'Checklist' && <div className="bid-checks">
              <strong>{checked.length} of {checklist.length} documents marked ready</strong>
              {checklist.map(item => <label key={item}><input type="checkbox" checked={checked.includes(item)}
                onChange={event => setChecked(event.target.checked ? [...checked, item] : checked.filter(entry => entry !== item))} />{item}</label>)}
            </div>}
          </section>
          <PageViewer source={source} doc={documents[source.doc]} image={`${assetRoot}${source.doc}-${source.page}.jpg`} />
        </div>
      </main>
      {createPortal(<article className="bid-print">
        <p>TenderAudit · Precomputed demo · GEM/2026/B/8357933</p>
        <h1>Monthly SUV hiring · Dehradun</h1>
        {findings.map(item => <p key={item.label}>{item.label} · <b>{item.value}</b> · {documents[item.doc].name}, p. {item.page}</p>)}
        <h2>Trial turnover comparison</h2>
        <p>₹{turnover || '—'} · {trial}. Check individual years against staff car terms, clause 3.</p>
        <h2>Submission checklist · Staff car terms, p. 3</h2>
        {checklist.map(item => <p key={item}>{checked.includes(item) ? '[x]' : '[ ]'} {item}</p>)}
      </article>, document.body)}
    </div>
  );
}
