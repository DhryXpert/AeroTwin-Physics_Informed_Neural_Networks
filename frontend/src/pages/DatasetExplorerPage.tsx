import React, { useRef, useState } from 'react';
import { Database, Upload } from 'lucide-react';
import { PageContainer } from '../components/layout/PageContainer';
import { ChartCard } from '../components/ui/ChartCard';
import { StatusBadge } from '../components/ui/StatusBadge';
import { useAeroTwinStore } from '../store/useAeroTwinStore';
import type { DataSourceType, DatasetRecord } from '../types/aerotwin';

const SOURCE_LABEL: Record<DataSourceType, string> = {
  experimental: 'Experimental',
  cfd_generated: 'CFD / Simulator',
  synthetic: 'Synthetic',
};

export const DatasetExplorerPage: React.FC = () => {
  const {
    datasets,
    selectedDatasetId,
    selectDataset,
    addDemoDataset,
    activeProjectId,
    searchQuery,
  } = useAeroTwinStore();

  const fileRef = useRef<HTMLInputElement>(null);
  const [uploadSource, setUploadSource] = useState<DataSourceType>('experimental');
  const [uploadMsg, setUploadMsg] = useState<string | null>(null);

  const filteredDatasets = datasets.filter((d) =>
    d.name.toLowerCase().includes(searchQuery.toLowerCase()),
  );
  const selected =
    datasets.find((d) => d.id === selectedDatasetId) ?? datasets[0];

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    let columns = ['x_m', 'y_m', 'time_sec', 'temperature_k'];
    let rowCount = 120;
    const previewRows: Array<Record<string, string | number>> = [];

    if (file.name.toLowerCase().endsWith('.csv')) {
      const text = await file.text();
      const lines = text
        .split(/\r?\n/)
        .map((l) => l.trim())
        .filter(Boolean);
      if (lines.length > 0) {
        columns = lines[0].split(',').map((c) => c.trim());
        rowCount = Math.max(0, lines.length - 1);
        for (const line of lines.slice(1, 5)) {
          const vals = line.split(',');
          const rowObj: Record<string, string | number> = {};
          columns.forEach((col, idx) => {
            const raw = vals[idx]?.trim() ?? '';
            const num = Number(raw);
            rowObj[col] = raw !== '' && !Number.isNaN(num) ? num : raw;
          });
          previewRows.push(rowObj);
        }
      }
    }

    const missingValues: Record<string, number> = {};
    columns.forEach((c) => {
      missingValues[c] = 0;
    });

    const newRecord: DatasetRecord = {
      id: `ds-upload-${Date.now()}`,
      projectId: activeProjectId,
      name: file.name,
      sourceType: uploadSource,
      fileFormat: file.name.endsWith('.parquet')
        ? 'parquet'
        : file.name.endsWith('.npz')
          ? 'npz'
          : 'csv',
      rowCount,
      fileSizeLabel: `${Math.max(1, Math.round(file.size / 1024))} KB`,
      license: 'User Uploaded (Local Demo)',
      columns,
      missingValues,
      previewRows,
      description: 'Locally parsed frontend preview dataset (not persisted to backend yet).',
      isDemo: true,
    };

    addDemoDataset(newRecord);
    setUploadMsg(`Parsed "${file.name}" (${rowCount} rows) into local demo workspace.`);
    e.target.value = '';
  };

  return (
    <PageContainer
      title="Dataset Explorer"
      subtitle="Inspect experimental, CFD-generated, and synthetic thermal datasets with schema and missing-value diagnostics."
      demoNotice="Frontend Demo Mode: Datasets shown are sample schemas matching docs/DATASET_RESEARCH.md. CSV uploads are parsed locally in-browser for preview."
    >
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: Dataset List & Upload */}
        <div className="space-y-4 lg:col-span-5">
          <div className="rounded-xl border border-aero-border bg-aero-surface p-5 shadow-card">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-aero-text">Upload Dataset (Preview)</h2>
              <StatusBadge label="CSV / NPZ / PARQUET" tone="demo" />
            </div>

            <div className="mt-3 flex flex-wrap items-center gap-2">
              <label className="text-xs text-aero-muted" htmlFor="ds-source-type">
                Source Label:
              </label>
              <select
                id="ds-source-type"
                value={uploadSource}
                onChange={(e) => setUploadSource(e.target.value as DataSourceType)}
                className="rounded-lg border border-aero-border bg-aero-bg px-2.5 py-1 text-xs text-aero-text"
              >
                <option value="experimental">Experimental</option>
                <option value="cfd_generated">CFD / Simulator</option>
                <option value="synthetic">Synthetic</option>
              </select>
            </div>

            <input
              ref={fileRef}
              type="file"
              accept=".csv,.parquet,.npz,.h5"
              onChange={handleFileUpload}
              className="hidden"
            />

            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              className="mt-3 flex w-full flex-col items-center justify-center rounded-xl border border-dashed border-aero-sage bg-aero-bg/70 px-4 py-5 text-center transition-colors hover:bg-aero-soft/60"
            >
              <Upload className="h-5 w-5 text-aero-primary" />
              <span className="mt-2 text-xs font-medium text-aero-text">
                Select a CSV or simulation file to inspect
              </span>
              <span className="mt-0.5 text-[11px] text-aero-muted">
                Client-side header & row preview
              </span>
            </button>

            {uploadMsg && (
              <p className="mt-2 rounded-lg bg-aero-soft px-3 py-1.5 text-xs text-aero-forest">
                {uploadMsg}
              </p>
            )}
          </div>

          <div className="rounded-xl border border-aero-border bg-aero-surface p-5 shadow-card">
            <h2 className="mb-3 text-sm font-semibold text-aero-text">
              Registered Datasets ({filteredDatasets.length})
            </h2>
            <ul className="space-y-2.5">
              {filteredDatasets.map((ds) => {
                const isSelected = ds.id === selected.id;
                return (
                  <li key={ds.id}>
                    <button
                      type="button"
                      onClick={() => selectDataset(ds.id)}
                      className={`w-full rounded-xl border p-3.5 text-left transition-colors ${
                        isSelected
                          ? 'border-aero-primary bg-aero-soft/60'
                          : 'border-aero-border bg-aero-bg/50 hover:bg-aero-bg'
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <Database className="h-4 w-4 shrink-0 text-aero-primary" />
                          <span className="text-xs font-semibold text-aero-text">
                            {ds.name}
                          </span>
                        </div>
                        <StatusBadge label={SOURCE_LABEL[ds.sourceType]} tone="nominal" />
                      </div>
                      <div className="mt-1.5 flex items-center justify-between font-mono text-[11px] text-aero-muted">
                        <span>
                          {ds.fileFormat.toUpperCase()} · {ds.rowCount.toLocaleString()} rows
                        </span>
                        <span>{ds.fileSizeLabel}</span>
                      </div>
                    </button>
                  </li>
                );
              })}
            </ul>
          </div>
        </div>

        {/* Right: Metadata, Missing Values & Column Preview */}
        <div className="space-y-5 lg:col-span-7">
          <ChartCard
            title={selected.name}
            subtitle={selected.description}
            badge={SOURCE_LABEL[selected.sourceType]}
          >
            <dl className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
              <div className="rounded-lg border border-aero-border bg-aero-bg p-3">
                <dt className="text-aero-muted">Format</dt>
                <dd className="mt-1 font-mono font-semibold text-aero-text">
                  {selected.fileFormat.toUpperCase()}
                </dd>
              </div>
              <div className="rounded-lg border border-aero-border bg-aero-bg p-3">
                <dt className="text-aero-muted">Row Count</dt>
                <dd className="mt-1 font-mono font-semibold text-aero-text tabular-nums">
                  {selected.rowCount.toLocaleString()}
                </dd>
              </div>
              <div className="rounded-lg border border-aero-border bg-aero-bg p-3">
                <dt className="text-aero-muted">Size</dt>
                <dd className="mt-1 font-mono font-semibold text-aero-text">
                  {selected.fileSizeLabel}
                </dd>
              </div>
              <div className="rounded-lg border border-aero-border bg-aero-bg p-3">
                <dt className="text-aero-muted">License</dt>
                <dd className="mt-1 truncate font-medium text-aero-text" title={selected.license}>
                  {selected.license}
                </dd>
              </div>
            </dl>

            {/* Missing-value summary */}
            <div className="mt-5">
              <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-aero-muted">
                Column Schema & Missing-Value Summary
              </h3>
              <div className="flex flex-wrap gap-2">
                {selected.columns.map((col) => {
                  const missing = selected.missingValues[col] ?? 0;
                  return (
                    <div
                      key={col}
                      className="flex items-center gap-2 rounded-lg border border-aero-border bg-aero-bg px-2.5 py-1.5 text-xs"
                    >
                      <span className="font-mono font-medium text-aero-text">{col}</span>
                      <span
                        className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                          missing > 0
                            ? 'bg-[#FDF3E3] text-[#7A4B12]'
                            : 'bg-aero-soft text-aero-forest'
                        }`}
                      >
                        {missing} null
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Column Preview Table */}
            <div className="mt-5">
              <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-aero-muted">
                Sample Row Preview
              </h3>
              {selected.previewRows.length === 0 ? (
                <p className="rounded-lg border border-aero-border bg-aero-bg p-4 text-xs text-aero-muted">
                  No tabular preview rows available for this binary format.
                </p>
              ) : (
                <div className="overflow-x-auto rounded-lg border border-aero-border">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead>
                      <tr className="border-b border-aero-border bg-aero-sidebar font-mono text-[11px] text-aero-muted">
                        {selected.columns.map((col) => (
                          <th key={col} className="px-3 py-2 font-semibold">
                            {col}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-aero-border">
                      {selected.previewRows.map((row, idx) => (
                        <tr key={idx} className="hover:bg-aero-bg">
                          {selected.columns.map((col) => (
                            <td key={col} className="px-3 py-2 font-mono text-aero-text tabular-nums">
                              {String(row[col] ?? '—')}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </ChartCard>
        </div>
      </div>
    </PageContainer>
  );
};
