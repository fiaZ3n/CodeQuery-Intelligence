import { useEffect, useState } from 'react';
import { apiClient, ApiError } from './api/client';
import { AppShell } from './components/AppShell';
import { AnalyzeQuestionPage } from './pages/AnalyzeQuestionPage';
import { OverviewPage } from './pages/OverviewPage';
import type { HealthResponse, PageId } from './types/api';

export function App() {
  const [activePage, setActivePage] = useState<PageId>('analyze');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const fetchHealth = async () => {
      try {
        const res = await apiClient.getHealth();
        if (active) {
          setHealth(res);
          setHealthError(null);
        }
      } catch (err) {
        if (active) {
          setHealth(null);
          setHealthError(err instanceof ApiError ? err.detail : 'Backend API unreachable');
        }
      }
    };
    void fetchHealth();
    return () => {
      active = false;
    };
  }, [activePage]);

  const renderPage = () => {
    switch (activePage) {
      case 'overview':
        return <OverviewPage health={health} onNavigate={setActivePage} />;
      case 'analyze':
      default:
        return <AnalyzeQuestionPage health={health} />;
    }
  };

  return (
    <AppShell
      activePage={activePage}
      onNavigate={setActivePage}
      health={health}
      healthError={healthError}
    >
      {renderPage()}
    </AppShell>
  );
}

export default App;
