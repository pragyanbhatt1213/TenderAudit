import { X } from 'lucide-react';
import ProfilePanel from './ProfilePanel';

export default function CompanyProfileModal({ isOpen, onClose, onSaved }) {
  if (!isOpen) return null;

  return (
    <div
      className="modal-overlay"
      onClick={onClose}
      role="presentation"
    >
      <div
        className="modal-content company-profile-modal"
        onClick={(event) => event.stopPropagation()}
        role="dialog"
        aria-modal="true"
        aria-labelledby="company-profile-modal-title"
      >
        <button
          className="modal-close"
          onClick={onClose}
          aria-label="Close bidder profile"
        >
          <X size={20} />
        </button>
        <ProfilePanel
          compact
          onSaved={(profile) => {
            onSaved?.(profile);
            if (profile?.is_configured) onClose();
          }}
        />
      </div>
    </div>
  );
}
