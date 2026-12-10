import { AlertCircle, Database, Info, Loader2 } from 'lucide-react';
import type { ReactNode } from 'react';

interface StateBannerProps {
  variant: 'loading' | 'empty' | 'error' | 'warning' | 'info';
  title: string;
  description?: string;
  action?: ReactNode;
}

export function StateBanner({ variant, title, description, action }: StateBannerProps) {
  const icon = (() => {
    switch (variant) {
      case 'loading':
        return <Loader2 size={18} aria-hidden="true" className="spin-icon" />;
      case 'error':
        return <AlertCircle size={18} aria-hidden="true" style={{ color: 'var(--semantic-error)' }} />;
      case 'warning':
        return <AlertCircle size={18} aria-hidden="true" style={{ color: 'var(--semantic-warning)' }} />;
      case 'empty':
        return <Database size={18} aria-hidden="true" style={{ color: 'var(--text-muted-slate)' }} />;
      case 'info':
      default:
        return <Info size={18} aria-hidden="true" style={{ color: 'var(--semantic-info)' }} />;
    }
  })();

  const bannerClass =
    variant === 'error'
      ? 'state-banner state-banner--error'
      : variant === 'warning'
        ? 'state-banner state-banner--warning'
        : variant === 'info'
          ? 'state-banner state-banner--info'
          : 'state-banner';

  return (
    <div
      className={bannerClass}
      role={variant === 'error' ? 'alert' : 'status'}
      aria-live="polite"
    >
      <div style={{ marginTop: '2px', flexShrink: 0 }}>{icon}</div>
      <div style={{ flex: 1, minWidth: 0 }}>
        <div style={{ color: 'var(--text-pearl-white)', fontWeight: 600, fontSize: '0.92rem' }}>
          {title}
        </div>
        {description ? (
          <p style={{ marginTop: '0.2rem', fontSize: '0.85rem', color: 'var(--text-moon-silver)' }}>
            {description}
          </p>
        ) : null}
        {action ? <div style={{ marginTop: '0.75rem' }}>{action}</div> : null}
      </div>
    </div>
  );
}
