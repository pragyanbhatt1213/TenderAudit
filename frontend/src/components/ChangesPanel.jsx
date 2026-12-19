import React from 'react';
import { FileEdit, PlusCircle, Trash2, AlertTriangle, CheckCircle2, Eye } from 'lucide-react';

export default function ChangesPanel({
  changesData,
  labels = {},
  language = 'en',
  onViewSource,
}) {
  if (!changesData) {
    return (
      <div className="ta-empty-state">
        {language === 'hi' ? 'संशोधन परिवर्तन लोड हो रहे हैं...' : 'Loading amendment changes...'}
      </div>
    );
  }

  const additions = changesData.additions || [];
  const replacements = changesData.replacements || [];
  const deletions = changesData.deletions || [];
  const pending = changesData.pending_relationships || [];
  const instructions = changesData.instructions || [];
  const unchangedCount = changesData.unchanged_count || 0;

  const hasAny =
    additions.length > 0 ||
    replacements.length > 0 ||
    deletions.length > 0 ||
    pending.length > 0 ||
    instructions.length > 0;

  return (
    <div className="ta-p43-panel" data-testid="changes-panel">
      <div className="ta-p43-summary-strip">
        <span className="ta-badge ta-badge-amended">
          <FileEdit size={13} /> {replacements.length} {language === 'hi' ? 'संशोधित' : 'Replaced'}
        </span>
        <span className="ta-badge ta-badge-added">
          <PlusCircle size={13} /> {additions.length} {language === 'hi' ? 'नया जोड़ा गया' : 'Added'}
        </span>
        <span className="ta-badge ta-badge-withdrawn">
          <Trash2 size={13} /> {deletions.length} {language === 'hi' ? 'निरस्त' : 'Withdrawn'}
        </span>
        <span className="ta-badge ta-badge-disputed">
          <AlertTriangle size={13} /> {pending.length} {language === 'hi' ? 'लंबित/विवादित' : 'Pending'}
        </span>
        <span className="ta-badge ta-badge-unchanged">
          <CheckCircle2 size={13} /> {unchangedCount} {language === 'hi' ? 'अपरिवर्तित' : 'Unchanged'}
        </span>
      </div>

      {!hasAny && (
        <div className="ta-empty-state">
          {language === 'hi'
            ? 'इस पैकेज में कोई स्पष्ट संशोधन या शुद्धिपत्र निर्देश नहीं मिला। (अन्य खंड अपरिवर्तित हैं।)'
            : 'No explicit amendment or corrigendum instructions were found in this package.'}
        </div>
      )}

      {replacements.length > 0 && (
        <div className="ta-p43-section">
          <h4>{language === 'hi' ? 'संशोधित शर्तें (Original -> Revised)' : 'Amended Requirements (Original -> Revised)'}</h4>
          <div className="ta-p43-cards">
            {replacements.map((item) => {
              const chain = item.evidence_chain || [];
              const firstInst = chain[0] || {};
              return (
                <div key={item.target_key} className="ta-p43-card">
                  <div className="ta-p43-card-head">
                    <strong>{item.field}{item.lot ? ` · ${item.lot}` : ''}</strong>
                    <span className="ta-badge ta-badge-amended">{item.disposition}</span>
                  </div>
                  <div className="ta-p43-diff">
                    <div>
                      <span className="ta-p43-diff-label">{labels.original_clause || 'Original clause'}:</span>{' '}
                      <span className="ta-p43-old">{firstInst.old_raw_text || String(firstInst.old_value ?? '—')}</span>
                    </div>
                    <div>
                      <span className="ta-p43-diff-label">{labels.revised_clause || 'Revised clause'}:</span>{' '}
                      <span className="ta-p43-new">{item.effective_raw_text || String(item.effective_value ?? '—')}</span>
                    </div>
                  </div>
                  {item.rationale && <p className="ta-p43-rationale">{item.rationale}</p>}
                  {onViewSource && firstInst.source_doc_id && (
                    <button
                      type="button"
                      className="ta-btn-ghost ta-btn-xs"
                      onClick={() => onViewSource({
                        document_id: firstInst.source_doc_id,
                        document_name: firstInst.source_doc_name,
                        page: 1,
                        exact_text: firstInst.excerpt || firstInst.new_raw_text,
                      })}
                    >
                      <Eye size={12} /> {labels.view_source || 'View source'}
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {instructions.length > 0 && (
        <div className="ta-p43-section">
          <h4>{language === 'hi' ? 'निकाले गए शुद्धिपत्र निर्देश' : 'Extracted Amendment Instructions'} ({instructions.length})</h4>
          <div className="ta-p43-cards">
            {instructions.map((inst) => (
              <div key={inst.instruction_id} className="ta-p43-card">
                <div className="ta-p43-card-head">
                  <strong>{inst.field || 'general_clause'}{inst.lot ? ` · ${inst.lot}` : ''}</strong>
                  <span className="ta-badge">{inst.operation}</span>
                </div>
                <div className="ta-p43-meta">
                  {inst.source_doc_name || inst.source_doc_id}
                  {inst.amendment_number ? ` · #${inst.amendment_number}` : ''}
                  {inst.issue_date ? ` · ${inst.issue_date}` : ''}
                </div>
                {inst.excerpt && <blockquote className="ta-p43-excerpt">{inst.excerpt}</blockquote>}
                {onViewSource && inst.source_doc_id && (
                  <button
                    type="button"
                    className="ta-btn-ghost ta-btn-xs"
                    onClick={() => onViewSource({
                      document_id: inst.source_doc_id,
                      document_name: inst.source_doc_name,
                      page: 1,
                      exact_text: inst.excerpt,
                    })}
                  >
                    <Eye size={12} /> {labels.view_source || 'View source'}
                  </button>
                )}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
