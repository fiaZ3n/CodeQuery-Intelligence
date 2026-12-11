import {
  Activity,
  ChevronLeft,
  ChevronRight,
  Cpu,
  LayoutDashboard,
  Menu,
  SearchCode,
  X,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import type { HealthResponse, PageId } from '../types/api';

interface NavItemConfig {
  id: PageId;
  label: string;
  icon: typeof LayoutDashboard;
}

const NAV_ITEMS: NavItemConfig[] = [
  { id: 'analyze', label: 'Analyze Code', icon: SearchCode },
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
];

interface AppShellProps {
  activePage: PageId;
  onNavigate: (page: PageId) => void;
  health: HealthResponse | null;
  healthError: string | null;
  children: ReactNode;
}

export function AppShell({
  activePage,
  onNavigate,
  health,
  healthError,
  children,
}: AppShellProps) {
  const [collapsed, setCollapsed] = useState(false);
  const mobileDialogRef = useRef<HTMLDialogElement | null>(null);

  const openMobileDrawer = () => {
    mobileDialogRef.current?.showModal();
  };

  const closeMobileDrawer = () => {
    mobileDialogRef.current?.close();
  };

  useEffect(() => {
    const dialog = mobileDialogRef.current;
    if (!dialog) return;
    const handleBackdropClick = (event: MouseEvent) => {
      if (event.target === dialog) {
        dialog.close();
      }
    };
    dialog.addEventListener('click', handleBackdropClick);
    return () => dialog.removeEventListener('click', handleBackdropClick);
  }, []);

  const currentNavLabel = NAV_ITEMS.find((item) => item.id === activePage)?.label ?? 'Overview';

  const statusBadge = (() => {
    if (healthError) {
      return { className: 'badge badge--error', label: 'API Offline' };
    }
    if (!health) {
      return { className: 'badge', label: 'Connecting...' };
    }
    if (
      (health.status === 'ok' || health.code_model_loaded) &&
      (health.code_model_loaded || health.classification_model_loaded)
    ) {
      return { className: 'badge badge--success', label: 'Models Ready' };
    }
    return { className: 'badge badge--warning', label: 'Models Not Trained' };
  })();

  const renderNavItems = (onItemSelect?: () => void) => (
    <nav className="sidebar-nav" aria-label="Primary Navigation">
      {NAV_ITEMS.map((item) => {
        const Icon = item.icon;
        const isActive = item.id === activePage;
        return (
          <button
            key={item.id}
            type="button"
            className={`nav-item${isActive ? ' is-active' : ''}`}
            aria-current={isActive ? 'page' : undefined}
            onClick={() => {
              onNavigate(item.id);
              onItemSelect?.();
            }}
            title={collapsed ? item.label : undefined}
          >
            <Icon size={18} className="nav-icon" aria-hidden="true" />
            <span className="nav-label">{item.label}</span>
          </button>
        );
      })}
    </nav>
  );

  return (
    <div className="app-shell">
      <aside className={`app-sidebar${collapsed ? ' is-collapsed' : ''}`} aria-label="Sidebar">
        <div className="sidebar-brand">
          <div className="brand-mark">
            <span className="brand-icon" aria-hidden="true">
              <Cpu size={16} />
            </span>
            <div className="brand-text">
              <span className="brand-title">CodeQuery</span>
              <span className="brand-subtitle">NLP Intelligence</span>
            </div>
          </div>
          <button
            type="button"
            className="btn btn-ghost btn-icon"
            onClick={() => setCollapsed((prev) => !prev)}
            aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          >
            {collapsed ? <ChevronRight size={16} /> : <ChevronLeft size={16} />}
          </button>
        </div>

        {renderNavItems()}

        <div className="sidebar-footer">
          <div className="sidebar-footer-text">
            <div>Glassy Lunar Workspace</div>
            <div style={{ marginTop: '0.2rem' }}>
              Active Model: {health?.active_code_model_name ?? health?.active_model_name ?? 'Not available'}
            </div>
          </div>
        </div>
      </aside>

      <dialog
        ref={mobileDialogRef}
        className="mobile-nav-drawer"
        aria-label="Mobile Navigation"
      >
        <div className="mobile-drawer-panel">
          <div className="sidebar-brand">
            <div className="brand-mark">
              <span className="brand-icon" aria-hidden="true">
                <Cpu size={16} />
              </span>
              <div className="brand-text">
                <span className="brand-title">CodeQuery</span>
                <span className="brand-subtitle">NLP Intelligence</span>
              </div>
            </div>
            <button
              type="button"
              className="btn btn-ghost btn-icon"
              onClick={closeMobileDrawer}
              aria-label="Close navigation menu"
              autoFocus
            >
              <X size={18} />
            </button>
          </div>
          {renderNavItems(closeMobileDrawer)}
        </div>
      </dialog>

      <div className="app-main-wrapper">
        <header className="app-header">
          <div className="header-left">
            <button
              type="button"
              className="btn btn-ghost btn-icon mobile-menu-btn"
              onClick={openMobileDrawer}
              aria-label="Open navigation menu"
            >
              <Menu size={18} />
            </button>
            <h2 className="header-title">{currentNavLabel}</h2>
          </div>

          <div className="header-status-group">
            <span className={statusBadge.className}>
              <Activity size={13} aria-hidden="true" />
              {statusBadge.label}
            </span>
            <span className="badge mono">
              Index: {health ? health.indexed_question_count.toLocaleString() : '—'}
            </span>
          </div>
        </header>

        <main className="app-main">{children}</main>
      </div>
    </div>
  );
}
