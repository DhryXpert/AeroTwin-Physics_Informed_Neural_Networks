import { create } from 'zustand';
import {
  DEFAULT_SETTINGS,
  DEMO_DATASETS,
  DEMO_PROJECTS,
  DEMO_SIMULATIONS,
  DEMO_TRAINING_RUNS,
} from '../services/demoData';
import type {
  DatasetRecord,
  Project,
  SimulationInput,
  SimulationRecord,
  TemperatureUnit,
  TrainingRun,
  WorkspaceSettings,
} from '../types/aerotwin';

interface AeroTwinState {
  sidebarCollapsed: boolean;
  mobileNavOpen: boolean;
  projects: Project[];
  activeProjectId: string;
  searchQuery: string;
  temperatureUnit: TemperatureUnit;
  simulations: SimulationRecord[];
  activeSimulationId: string;
  trainingRuns: TrainingRun[];
  datasets: DatasetRecord[];
  selectedDatasetId: string;
  settings: WorkspaceSettings;

  toggleSidebar: () => void;
  setMobileNavOpen: (open: boolean) => void;
  setActiveProjectId: (id: string) => void;
  setSearchQuery: (q: string) => void;
  toggleTemperatureUnit: () => void;
  setTemperatureUnit: (unit: TemperatureUnit) => void;
  setActiveSimulationId: (id: string) => void;
  runDemoSimulation: (input: SimulationInput) => SimulationRecord;
  addTrainingRun: (run: TrainingRun) => void;
  selectDataset: (id: string) => void;
  addDemoDataset: (dataset: DatasetRecord) => void;
  updateSettings: (patch: Partial<WorkspaceSettings>) => void;
}

export const useAeroTwinStore = create<AeroTwinState>((set, get) => ({
  sidebarCollapsed: false,
  mobileNavOpen: false,
  projects: DEMO_PROJECTS,
  activeProjectId: DEMO_PROJECTS[0].id,
  searchQuery: '',
  temperatureUnit: 'K',
  simulations: DEMO_SIMULATIONS,
  activeSimulationId: DEMO_SIMULATIONS[0].id,
  trainingRuns: DEMO_TRAINING_RUNS,
  datasets: DEMO_DATASETS,
  selectedDatasetId: DEMO_DATASETS[0].id,
  settings: DEFAULT_SETTINGS,

  toggleSidebar: () => set((s) => ({ sidebarCollapsed: !s.sidebarCollapsed })),
  setMobileNavOpen: (open) => set({ mobileNavOpen: open }),
  setActiveProjectId: (id) => set({ activeProjectId: id }),
  setSearchQuery: (q) => set({ searchQuery: q }),
  toggleTemperatureUnit: () =>
    set((s) => ({ temperatureUnit: s.temperatureUnit === 'K' ? 'C' : 'K' })),
  setTemperatureUnit: (unit) => set({ temperatureUnit: unit }),
  setActiveSimulationId: (id) => set({ activeSimulationId: id }),

  runDemoSimulation: (input) => {
    const { activeProjectId, simulations } = get();
    // Deterministic illustrative summary derived from user boundary/initial settings (labeled DEMO)
    const alpha = input.thermalConductivity / (input.density * input.specificHeat);
    const heatFactor = Math.min(1, Math.sqrt(alpha * input.durationSec * 1e4) * 0.55);
    const tMinK = Math.min(input.initialTempK, input.coolingTempK) + 12.0;
    const tMaxK =
      input.initialTempK +
      (input.boundaryTempK - input.initialTempK) * heatFactor +
      (input.heatSource > 0 ? Math.min(45, input.heatSource * 0.001) : 0);
    const tMeanK = (tMinK + tMaxK) * 0.52;

    const record: SimulationRecord = {
      ...input,
      id: `sim-${String(simulations.length + 1).padStart(3, '0')}`,
      projectId: activeProjectId,
      status: 'completed',
      tMinK: Number(tMinK.toFixed(1)),
      tMaxK: Number(tMaxK.toFixed(1)),
      tMeanK: Number(tMeanK.toFixed(1)),
      relativeL2Error: 0.0124,
      pdeResidual: 0.000041,
      createdAt: new Date().toISOString().slice(0, 16).replace('T', ' '),
      isDemo: true,
    };

    set({
      simulations: [record, ...simulations],
      activeSimulationId: record.id,
    });
    return record;
  },

  addTrainingRun: (run) =>
    set((s) => ({ trainingRuns: [run, ...s.trainingRuns] })),

  selectDataset: (id) => set({ selectedDatasetId: id }),
  addDemoDataset: (dataset) =>
    set((s) => ({
      datasets: [dataset, ...s.datasets],
      selectedDatasetId: dataset.id,
    })),

  updateSettings: (patch) =>
    set((s) => ({
      settings: { ...s.settings, ...patch },
      temperatureUnit: patch.defaultUnit ?? s.temperatureUnit,
    })),
}));
