export default function BrandMark({ large = false }) {
  return (
    <span className={`brand-mark${large ? ' brand-mark-large' : ''}`} aria-label="TenderAudit">
      <svg
        className="brand-icon"
        viewBox="0 0 40 40"
        fill="none"
        aria-hidden="true"
      >
        <rect x="1" y="1" width="38" height="38" rx="10" fill="var(--text-ink)" />
        <path
          d="M12 9h10l6 6v16H12V9Z"
          stroke="var(--canvas)"
          strokeWidth="2"
          strokeLinejoin="round"
        />
        <path d="M22 9v6h6" stroke="var(--canvas)" strokeWidth="2" strokeLinejoin="round" />
        <path
          d="m16 23 3 3 6-7"
          stroke="var(--canvas)"
          strokeWidth="2.4"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
      <span className="brand-wordmark">
        Tender<span>Audit</span>
      </span>
    </span>
  );
}
