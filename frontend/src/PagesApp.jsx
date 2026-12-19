import { useEffect, useState } from 'react';
import { ArrowRight, ArrowUpRight, PlayCircle } from 'lucide-react';
import HomePage from './components/HomePage';
import SampleTender from './components/SampleTender';
import './components/BidReview.css';
import './pages.css';

const repository = import.meta.env.VITE_REPOSITORY_URL || 'https://github.com/pragyanbhatt1213/TenderAudit';
const video = import.meta.env.VITE_DEMO_VIDEO_URL;
const isSample = () => window.location.hash === '#sample';

export default function PagesApp() {
  const [sample, setSample] = useState(isSample);
  const [theme, setTheme] = useState(() => localStorage.getItem('theme') ||
    (window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'));

  useEffect(() => {
    const navigate = () => {
      setSample(isSample());
      window.scrollTo(0, 0);
    };
    window.addEventListener('hashchange', navigate);
    return () => window.removeEventListener('hashchange', navigate);
  }, []);

  useEffect(() => {
    document.title = sample ? 'Monthly SUV hiring · TenderAudit' : 'TenderAudit · Interactive GeM review';
  }, [sample]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem('theme', theme);
  }, [theme]);

  const shared = { repository, theme, toggleTheme: () => setTheme(theme === 'dark' ? 'light' : 'dark') };
  if (sample) return <SampleTender {...shared} />;

  return (
    <HomePage {...shared}>
      <h1 className="ta-home-title">Review a real GeM tender</h1>
      <p className="ta-home-subtitle">
        Check requirements against the original bid, try a bidder’s turnover and build a submission checklist.
      </p>
      <div className="ta-home-cta">
        <a className="ta-btn-home-primary pages-open" href="#sample">
          Explore interactive demo <ArrowRight size={16} />
        </a>
        <a className="ta-btn-home-secondary" href={repository + '#try-it-locally'}>Run locally</a>
      </div>
      <p className="pages-note">Precomputed example · Run locally to analyze your own files.</p>
      {video?.startsWith('https://') && (
        <a className="pages-link" href={video}><PlayCircle size={16} /> Watch the live analysis</a>
      )}
      <section className="pages-results" aria-label="Development benchmark">
        <dl>
          <div><dt>Conditions matched</dt><dd>17/17</dd></div>
          <div><dt>Full AI time saved</dt><dd>71%</dd></div>
          <div><dt>Backend tests passed</dt><dd>554</dd></div>
        </dl>
        <a className="pages-link" href={repository + '#evaluation'}>
          Results on 10 development PDFs <ArrowUpRight size={15} />
        </a>
      </section>
    </HomePage>
  );
}
