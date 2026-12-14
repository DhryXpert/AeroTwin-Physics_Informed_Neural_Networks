import React from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { AppHeader } from './components/layout/AppHeader';
import { AppSidebar } from './components/layout/AppSidebar';
import { AnalyticsPage } from './pages/AnalyticsPage';
import { DatasetExplorerPage } from './pages/DatasetExplorerPage';
import { DigitalTwinStudioPage } from './pages/DigitalTwinStudioPage';
import { OverviewPage } from './pages/OverviewPage';
import { PinnLaboratoryPage } from './pages/PinnLaboratoryPage';
import { SensorMonitoringPage } from './pages/SensorMonitoringPage';
import { SettingsPage } from './pages/SettingsPage';
import { SimulationWorkspacePage } from './pages/SimulationWorkspacePage';
import { TrainingHistoryPage } from './pages/TrainingHistoryPage';

export const App: React.FC = () => {
  return (
    <BrowserRouter>
      <div className="flex min-h-screen bg-aero-bg text-aero-text">
        <AppSidebar />
        <div className="flex min-w-0 flex-1 flex-col">
          <AppHeader />
          <main className="flex-1 overflow-x-hidden">
            <Routes>
              <Route path="/" element={<OverviewPage />} />
              <Route path="/studio" element={<DigitalTwinStudioPage />} />
              <Route path="/simulations" element={<SimulationWorkspacePage />} />
              <Route path="/pinn-lab" element={<PinnLaboratoryPage />} />
              <Route path="/datasets" element={<DatasetExplorerPage />} />
              <Route path="/sensors" element={<SensorMonitoringPage />} />
              <Route path="/analytics" element={<AnalyticsPage />} />
              <Route path="/history" element={<TrainingHistoryPage />} />
              <Route path="/settings" element={<SettingsPage />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </main>
        </div>
      </div>
    </BrowserRouter>
  );
};

export default App;
