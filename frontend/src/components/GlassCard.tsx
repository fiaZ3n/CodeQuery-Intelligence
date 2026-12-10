import type { ReactNode } from 'react';

interface GlassCardProps {
  children: ReactNode;
  interactive?: boolean;
  className?: string;
}

export function GlassCard({ children, interactive = false, className = '' }: GlassCardProps) {
  const classes = [
    'glass-card',
    interactive ? 'glass-card--interactive' : '',
    className,
  ]
    .filter(Boolean)
    .join(' ');

  return <section className={classes}>{children}</section>;
}
