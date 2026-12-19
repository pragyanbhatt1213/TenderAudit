import { useState } from 'react';
import SourceDrawer from './SourceDrawer';
import BidReview from './BidReview';

function display(value, fallback = 'Not found') {
  if (value === null || value === undefined || value === '' || value === 'NOT_FOUND') {
    return fallback;
  }
  return String(value);
}

function amount(value, currency) {
  if (value === null || value === undefined || value === '') return 'Not found';
  const numeric = Number(value);
  return Number.isFinite(numeric)
    ? `${currency || 'INR'} ${numeric.toLocaleString()}`
    : `${display(value)} ${currency || 'INR'}`;
}

function ValueCard({ label, value, detail }) {
  return (
    <div className="overview-kpi">
      <span className="overview-kpi-label">{label}</span>
      <strong className="overview-kpi-value">{value}</strong>
      {detail && <span className="overview-kpi-subtext">{detail}</span>}
    </div>
  );
}

function DataList({ values, emptyText = 'None extracted' }) {
  if (!Array.isArray(values) || values.length === 0) {
    return <p className="overview-empty">{emptyText}</p>;
  }
  return (
    <ul className="overview-list">
      {values.map((value, index) => <li key={`${value}-${index}`}>{display(value)}</li>)}
    </ul>
  );
}

function SourceLink({ source, onClick }) {
  if (!source) return null;
  return (
    <button className="overview-citation-button" onClick={onClick}>
      View source{Number(source.page) > 0 ? ` · page ${source.page}` : ''}
    </button>
  );
}

export default function ProcurementOverview({ result, scope, jobId, profile, filename, evaluation }) {
  const [selectedSource, setSelectedSource] = useState(null);
  const metadata = result?.metadata || {};
  const emd = result?.emd_and_exemptions || {};
  const eligibility = result?.eligibility_criteria || {};
  const boqItems = Array.isArray(result?.boq_items) ? result.boq_items : [];
  const locations = Array.isArray(result?.delivery_locations) ? result.delivery_locations : [];
  const redFlags = Array.isArray(result?.compliance_red_flags) ? result.compliance_red_flags : [];
  const specifications = Array.isArray(result?.technical_specifications)
    ? result.technical_specifications
    : [];
  const deliverables = Array.isArray(scope?.deliverables) ? scope.deliverables : [];
  const currency = emd.currency || 'INR';
  const issuingAuthority = display(metadata.issuing_authority, '');
  const department = display(metadata.department_or_ministry, '');
  const authorityValue = issuingAuthority || department || 'Not found';
  let emdStatus = 'Needs review';
  if (emd.emd_required === true) {
    emdStatus = 'EMD required';
  } else if (emd.emd_required === false && (emd.emd_amount == null || emd.emd_amount === 0)
    && display(emd.source?.exact_text, '').trim()) {
    emdStatus = 'EMD not required';
  }

  const openSource = (source, title) => {
    setSelectedSource({ source, title });
  };

  return (
    <div className="procurement-overview">
      <section className="overview-summary-banner">
        <div className="overview-summary-copy">
          <span className="overview-kpi-label">Executive Summary</span>
          <h2>{metadata.tender_id ? `Tender ${metadata.tender_id}` : 'Tender Overview'}</h2>
          <p>{display(scope?.summary, 'No scope summary was extracted from this document.')}</p>
        </div>
        <div className="overview-counts" aria-label="Extraction summary counts">
          <span className="overview-count-badge">Specifications {specifications.length}</span>
          <span className="overview-count-badge">BOQ Items {boqItems.length}</span>
          <span className="overview-count-badge">Red Flags {redFlags.length}</span>
          <span className="overview-count-badge">Deliverables {deliverables.length}</span>
        </div>
      </section>

      <BidReview key={profile?.profile_hash} result={result} profile={profile} filename={filename}
        evaluation={evaluation} onSource={openSource} />
      <section className="overview-kpi-grid" aria-label="Tender key details">
        <ValueCard label="Tender ID" value={display(metadata.tender_id)} />
        <ValueCard
          label="Issuing Authority / Department"
          value={authorityValue}
          detail={issuingAuthority && department ? department : null}
        />
        <ValueCard label="Bid Validity" value={metadata.bid_validity_days != null ? `${metadata.bid_validity_days} days` : 'Not found'} />
        <div className="overview-kpi">
          <span className="overview-kpi-label">Exemptions</span>
          <div className="overview-inline-badges">
            <span className={`overview-pill ${emd.mse_exemption_allowed ? 'allowed' : 'denied'}`}>
              MSE {emd.mse_exemption_allowed ? 'allowed' : 'allowance unconfirmed'}
            </span>
            <span className={`overview-pill ${emd.startup_exemption_allowed ? 'allowed' : 'denied'}`}>
              Startup {emd.startup_exemption_allowed ? 'allowed' : 'allowance unconfirmed'}
            </span>
          </div>
        </div>
      </section>

      <section className="overview-section">
        <h3>Additional Tender & EMD Terms</h3>
        <div className="overview-matrix">
          <div className="overview-matrix-card">
            <span className="overview-matrix-label">Published Date</span>
            <strong className="overview-matrix-value">{display(metadata.published_date)}</strong>
          </div>
          <div className="overview-matrix-card">
            <span className="overview-matrix-label">Bid Opening Date</span>
            <strong className="overview-matrix-value">{display(metadata.bid_opening_date)}</strong>
          </div>
          <div className="overview-matrix-card">
            <span className="overview-matrix-label">Department / Ministry</span>
            <strong className="overview-matrix-value">{display(metadata.department_or_ministry)}</strong>
          </div>
          <div className="overview-matrix-card">
            <span className="overview-matrix-label">Corrigendum</span>
            <strong className="overview-matrix-value">
              {metadata.is_corrigendum ? 'Yes' : 'No'}
              {metadata.base_tender_id ? ` · Base tender ${metadata.base_tender_id}` : ''}
            </strong>
          </div>
          <div className="overview-matrix-card">
            <span className="overview-matrix-label">EMD / ePBG</span>
            <strong className="overview-matrix-value">
              {emdStatus}{emd.epbg_percentage != null && ` · ${emd.epbg_percentage}% ePBG`}
            </strong>
            <DataList values={emd.exemption_conditions} emptyText="No exemption conditions extracted" />
            <SourceLink
              source={emd.source}
              onClick={() => openSource(emd.source, 'EMD and exemption terms')}
            />
          </div>
        </div>
      </section>

      <section className="overview-section">
        <h3>Eligibility & Qualification Matrix</h3>
        <div className="overview-matrix">
          <div className="overview-matrix-card">
            <span className="overview-matrix-label">Minimum Average Annual Turnover</span>
            <strong className="overview-matrix-value">
              {amount(eligibility.min_avg_annual_turnover, currency)}
            </strong>
            {eligibility.turnover_years != null && (
              <span className="overview-kpi-subtext">Measured over {eligibility.turnover_years} years</span>
            )}
            <div className="overview-inline-badges">
              <span className={`overview-pill ${eligibility.mse_turnover_relaxation ? 'allowed' : 'denied'}`}>
                MSE relaxation {eligibility.mse_turnover_relaxation ? 'allowed' : 'unconfirmed'}
              </span>
            </div>
          </div>
          <div className="overview-matrix-card">
            <span className="overview-matrix-label">Minimum Experience</span>
            <strong className="overview-matrix-value">
              {eligibility.min_experience_years != null ? `${eligibility.min_experience_years} years` : 'Not specified'}
            </strong>
            <div className="overview-inline-badges">
              <span className={`overview-pill ${eligibility.mse_experience_relaxation ? 'allowed' : 'denied'}`}>
                MSE relaxation {eligibility.mse_experience_relaxation ? 'allowed' : 'unconfirmed'}
              </span>
            </div>
          </div>
          <div className="overview-matrix-card">
            <span className="overview-matrix-label">Required Certifications</span>
            <DataList values={eligibility.required_certifications} />
          </div>
          <div className="overview-matrix-card">
            <span className="overview-matrix-label">Similar Work Criteria</span>
            <DataList values={eligibility.similar_work_criteria} />
            <SourceLink
              source={eligibility.source}
              onClick={() => openSource(eligibility.source, 'Eligibility criteria')}
            />
          </div>
        </div>
      </section>

      <section className="overview-section">
        <h3>Compliance Red Flags & Risk Alerts</h3>
        {redFlags.length === 0 ? (
          <p className="overview-empty">No compliance red flags were extracted.</p>
        ) : (
          <div className="overview-risk-list">
            {redFlags.map((flag, index) => {
              const severity = String(flag.severity || 'LOW').toLowerCase();
              return (
                <article className={`overview-risk-card severity-${severity}`} key={`${flag.clause_title}-${index}`}>
                  <div className="overview-risk-heading">
                    <span>{display(flag.clause_title, 'Compliance clause')}</span>
                    <span className={`overview-pill severity-${severity}`}>{severity.toUpperCase()}</span>
                  </div>
                  <p className="overview-risk-description">{display(flag.description)}</p>
                  <SourceLink
                    source={flag.source}
                    onClick={() => openSource(flag.source, flag.clause_title || 'Compliance source')}
                  />
                </article>
              );
            })}
          </div>
        )}
      </section>

      <section className="overview-section">
        <h3>BOQ Schedule</h3>
        {boqItems.length === 0 ? (
          <p className="overview-empty">No BOQ line items were extracted.</p>
        ) : (
          <div className="overview-table-wrap">
            <table className="overview-table">
              <thead>
                <tr>
                  <th>Item Name</th>
                  <th>Category</th>
                  <th>Quantity</th>
                  <th>Unit</th>
                  <th>Delivery Days</th>
                  <th>Option Clause</th>
                  <th>Key Specifications</th>
                  <th>Source</th>
                </tr>
              </thead>
              <tbody>
                {boqItems.map((item, index) => (
                  <tr key={`${item.item_name}-${index}`}>
                    <td><strong>{display(item.item_name)}</strong></td>
                    <td>{display(item.category)}</td>
                    <td>{display(item.quantity)}</td>
                    <td>{display(item.unit)}</td>
                    <td>{item.delivery_timeline_days != null ? item.delivery_timeline_days : 'Not found'}</td>
                    <td>{item.option_clause_pct != null ? `${item.option_clause_pct}%` : 'Not found'}</td>
                    <td>
                      {Object.entries(item.key_specs || {}).length > 0
                        ? Object.entries(item.key_specs).map(([key, value]) => `${key}: ${value}`).join('; ')
                        : 'Not found'}
                    </td>
                    <td>
                      <SourceLink
                        source={item.source}
                        onClick={() => openSource(item.source, item.item_name || 'BOQ item')}
                      />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="overview-section">
        <h3>Delivery Locations</h3>
        {locations.length === 0 ? (
          <p className="overview-empty">No delivery locations were extracted.</p>
        ) : (
          <div className="overview-table-wrap">
            <table className="overview-table">
              <thead>
                <tr><th>Location</th><th>City</th><th>District</th><th>State</th><th>Quantity</th><th>Source</th></tr>
              </thead>
              <tbody>
                {locations.map((location, index) => (
                  <tr key={`${location.location_name}-${location.city}-${index}`}>
                    <td><strong>{display(location.location_name)}</strong></td>
                    <td>{display(location.city)}</td>
                    <td>{display(location.district)}</td>
                    <td>{display(location.state)}</td>
                    <td>{display(location.quantity)}</td>
                    <td>
                      <SourceLink
                        source={location.source}
                        onClick={() => openSource(location.source, location.location_name || 'Delivery location')}
                      />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <SourceDrawer
        jobId={jobId}
        isOpen={Boolean(selectedSource)}
        onClose={() => setSelectedSource(null)}
        source={selectedSource?.source}
        title={selectedSource?.title || 'Source evidence'}
      />
    </div>
  );
}
