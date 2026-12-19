import React, { useState } from 'react';
import { AlertOctagon, CheckCircle2, RotateCcw, Eye } from 'lucide-react';

export default function ConflictsPanel({
  conflictsData,
  reviewEvents = [],
  labels = {},
  language = 'en',
  busy = false,
  error = null,
  onSubmitReview,
  onViewSource,
}) {
  const [rationales, setRationales] = useState({});
  const [customValues, setCustomValues] = useState({});

  const items = conflictsData?.conflicts || [];

  const getRationale = (key) => rationales[key] || '';
  const setRationale = (key, val) => setRationales((prev) => ({ ...prev, [key]: val }));

  return (
    <div className="ta-p43-panel" data-testid="conflicts-panel">
      {error && <div className="ta-p43-error">{error}</div>}

      {items.length === 0 ? (
        <div className="ta-empty-state">
          <CheckCircle2 size={18} />{' '}
          {language === 'hi'
            ? 'कोई खुला विवाद या अवरोधक विसंगति नहीं है।'
            : 'No open conflicts or blocking discrepancies found.'}
        </div>
      ) : (
        <div className="ta-p43-cards">
          {items.map((item) => {
            const key = item.target_key;
            const isOpen = Boolean(item.blocking || item.status === 'CONFLICT' || item.status === 'REVIEW_REQUIRED');
            const isReviewed = item.disposition === 'reviewer_interpretation';
            const alts = item.alternatives || [];
            const rationale = getRationale(key);

            return (
              <div
                key={key}
                className={`ta-p43-card ${isOpen ? 'ta-p43-card-blocking' : 'ta-p43-card-resolved'}`}
                data-testid={`conflict-card-${item.field}`}
              >
                <div className="ta-p43-card-head">
                  <div>
                    <strong>{item.field}</strong>
                    {item.lot && <span className="ta-badge">{item.lot}</span>}
                    {item.subject && item.subject !== 'bidder' && <span className="ta-badge">{item.subject}</span>}
                  </div>
                  <span className={`ta-badge ${isOpen ? 'ta-badge-disputed' : 'ta-badge-reviewed'}`}>
                    {isOpen ? <AlertOctagon size={12} /> : <CheckCircle2 size={12} />}{' '}
                    {isReviewed
                      ? (labels.reviewer_interpretation || 'Reviewer interpretation')
                      : item.status}
                  </span>
                </div>

                {item.rationale && <p className="ta-p43-rationale">{item.rationale}</p>}

                {alts.length > 0 && (
                  <div className="ta-p43-alts">
                    {alts.map((alt) => (
                      <div key={alt.candidate_id} className="ta-p43-alt-row">
                        <div>
                          <span className="ta-p43-alt-val">{alt.raw_text || String(alt.value ?? '—')}</span>
                          <span className="ta-p43-meta"> · doc {String(alt.document_id).slice(0, 8)}</span>
                        </div>
                        <div className="ta-p43-alt-actions">
                          {onViewSource && (
                            <button
                              type="button"
                              className="ta-btn-ghost ta-btn-xs"
                              onClick={() => onViewSource({
                                document_id: alt.document_id,
                                page: 1,
                                exact_text: alt.raw_text || String(alt.value ?? ''),
                              })}
                            >
                              <Eye size={12} /> {labels.view_source || 'View source'}
                            </button>
                          )}
                          {isOpen && (
                            <button
                              type="button"
                              className="ta-btn-primary ta-btn-xs"
                              disabled={busy || !rationale.trim()}
                              onClick={() => onSubmitReview({
                                target_key: key,
                                action: 'select_candidate',
                                selected_candidate_id: alt.candidate_id,
                                rationale,
                              })}
                            >
                              {language === 'hi' ? 'चुनें' : 'Select'}
                            </button>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                {isOpen && (
                  <div className="ta-p43-review-controls">
                    <input
                      type="text"
                      className="ta-input"
                      placeholder={
                        language === 'hi'
                          ? 'समीक्षा कारण लिखें (आवश्यक)...'
                          : 'Reviewer rationale (required)...'
                      }
                      value={rationale}
                      onChange={(e) => setRationale(key, e.target.value)}
                      data-testid={`rationale-input-${item.field}`}
                    />
                    <div className="ta-p43-custom-row">
                      <input
                        type="text"
                        className="ta-input"
                        placeholder={
                          language === 'hi'
                            ? 'या अनंतिम व्याख्या दर्ज करें...'
                            : 'Or enter provisional interpretation value...'
                        }
                        value={customValues[key] || ''}
                        onChange={(e) => setCustomValues((prev) => ({ ...prev, [key]: e.target.value }))}
                      />
                      <button
                        type="button"
                        className="ta-btn-secondary ta-btn-xs"
                        disabled={busy || !rationale.trim() || !(customValues[key] || '').trim()}
                        onClick={() => onSubmitReview({
                          target_key: key,
                          action: 'provisional_interpretation',
                          new_interpretation: {
                            value: customValues[key].trim(),
                            raw_text: customValues[key].trim(),
                          },
                          rationale,
                        })}
                      >
                        {language === 'hi' ? 'अनंतिम सहेजें' : 'Save provisional'}
                      </button>
                    </div>
                  </div>
                )}

                {isReviewed && (
                  <div className="ta-p43-review-controls">
                    <input
                      type="text"
                      className="ta-input"
                      placeholder={language === 'hi' ? 'वापस लेने का कारण...' : 'Reason to revert...'}
                      value={rationale}
                      onChange={(e) => setRationale(key, e.target.value)}
                      data-testid={`revert-rationale-${item.field}`}
                    />
                    <button
                      type="button"
                      className="ta-btn-ghost ta-btn-xs"
                      disabled={busy || !rationale.trim()}
                      onClick={() => onSubmitReview({
                        target_key: key,
                        action: 'revert',
                        rationale,
                      })}
                      data-testid={`revert-btn-${item.field}`}
                    >
                      <RotateCcw size={12} /> {language === 'hi' ? 'निर्णय वापस लें' : 'Revert decision'}
                    </button>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}

      {reviewEvents.length > 0 && (
        <div className="ta-p43-section">
          <h4>{language === 'hi' ? 'समीक्षा इतिहास' : 'Review Audit Log'} ({reviewEvents.length})</h4>
          <ul className="ta-p43-audit-log">
            {reviewEvents.map((ev) => (
              <li key={ev.id}>
                <strong>rev {ev.report_revision}</strong> · <code>{ev.action}</code> · {ev.target_key} — {ev.rationale}
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
