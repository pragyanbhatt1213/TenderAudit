import { Plus, User, LayoutGrid, Sun, Moon, BookOpen } from 'lucide-react';
import BrandMark from './BrandMark';
import RuntimeSelector from './RuntimeSelector';

export default function Header({ 
  onShowProfile, 
  onUploadClick, 
  onLogoClick,
  onWorkspaceClick,
  showProfile, 
  hasSelectedJob,
  theme,
  onToggleTheme,
  onShowDocs,
  showDocs
}) {
  return (
    <header className="app-header">
      <div className="header-content">
        <button className="header-brand" onClick={onLogoClick} aria-label="TenderAudit home">
          <BrandMark />
        </button>

        <nav className="header-nav">
          <button 
            className={`nav-item ${!hasSelectedJob && !showProfile && !showDocs ? 'active' : ''}`}
            onClick={onWorkspaceClick || onLogoClick}
          >
            <LayoutGrid size={18} />
            Workspace
          </button>
          <button 
            className={`nav-item ${showDocs ? 'active' : ''}`}
            onClick={onShowDocs}
          >
            <BookOpen size={18} />
            Documentation
          </button>
        </nav>


        <div className="header-right">
          <RuntimeSelector />

          <div className="v-divider"></div>

          <button 
            className="icon-btn" 
            onClick={onToggleTheme} 
            title={theme === 'dark' ? 'Switch to Light' : 'Switch to Dark'}
            aria-label="Toggle color theme"
          >
            {theme === 'dark' ? <Sun size={18} /> : <Moon size={18} />}
          </button>

          <div className="v-divider"></div>

          <button className="primary-pill" aria-label="Analyze tender" onClick={onUploadClick}>
            <Plus size={18} />
            <span>Analyze tender</span>
          </button>
          
          <div className="v-divider"></div>
          
          <button 
            className={`profile-trigger ${showProfile ? 'active' : ''}`}
            aria-label="Bidder profile"
            onClick={onShowProfile}
          >
            <User size={20} />
          </button>
        </div>
      </div>
    </header>
  );
}
