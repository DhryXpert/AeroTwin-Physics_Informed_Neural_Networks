import React, { useState } from 'react';
import { Activity, MapPin } from 'lucide-react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { PageContainer } from '../components/layout/PageContainer';
import { ChartCard } from '../components/ui/ChartCard';
import { StatusBadge, statusToTone } from '../components/ui/StatusBadge';
import { DEMO_SENSORS } from '../services/demoData';
import { useAeroTwinStore } from '../store/useAeroTwinStore';
import { convertTemp, formatTemp } from '../utils/units';

export const SensorMonitoringPage: React.FC = () => {
  const { temperatureUnit, searchQuery } = useAeroTwinStore();
  const [selectedId, setSelectedId] = useState(DEMO_SENSORS[0].id);

  const visibleSensors = DEMO_SENSORS.filter(
    (s) =>
      s.code.toLowerCase().includes(searchQuery.toLowerCase()) ||
      s.zone.toLowerCase().includes(searchQuery.toLowerCase()),
  );

  const activeSensor =
    DEMO_SENSORS.find((s) => s.id === selectedId) ?? DEMO_SENSORS[0];

  const chartData = activeSensor.history.map((pt) => ({
    timeSec: pt.timeSec,
    synthetic: Number(convertTemp(pt.syntheticTempK, temperatureUnit).toFixed(1)),
    predicted: Number(convertTemp(pt.pinnPredictedK, temperatureUnit).toFixed(1)),
    residual: pt.residualK,
  }));

  return (
    <PageContainer
      title="Sensor Monitoring"
      subtitle="Thermocouple and optical pyrometer time-series overlaid against PINN predictions."
      demoNotice="Synthetic Sensor Data: All thermocouple readings below are explicitly synthetic demonstration values generated for UI verification until hardware/test-rig telemetry is connected."
    >
      {/* Sensor Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {visibleSensors.map((sensor) => {
          const isSelected = sensor.id === activeSensor.id;
          return (
            <button
              key={sensor.id}
              type="button"
              onClick={() => setSelectedId(sensor.id)}
              className={`rounded-xl border p-4 text-left shadow-card transition-colors ${
                isSelected
                  ? 'border-aero-primary bg-aero-soft/50'
                  : 'border-aero-border bg-aero-surface hover:border-aero-sage'
              }`}
            >
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Activity className="h-4 w-4 text-aero-primary" />
                  <span className="font-mono text-sm font-semibold text-aero-text">
                    {sensor.code}
                  </span>
                </div>
                <StatusBadge label={sensor.status} tone={statusToTone(sensor.status)} dot />
              </div>

              <div className="mt-3 font-mono text-2xl font-semibold text-aero-text tabular-nums">
                {formatTemp(sensor.currentTempK, temperatureUnit)}
              </div>

              <div className="mt-2 flex items-start gap-1.5 text-[11px] text-aero-muted">
                <MapPin className="mt-0.5 h-3 w-3 shrink-0" />
                <span>{sensor.locationLabel}</span>
              </div>

              <div className="mt-2 flex items-center justify-between border-t border-aero-border pt-2 font-mono text-[10px] text-aero-muted">
                <span>Zone: {sensor.zone}</span>
                <span>SYNTHETIC</span>
              </div>
            </button>
          );
        })}
      </div>

      {/* Historical Time-Series Chart */}
      <ChartCard
        title={`${activeSensor.code} — Synthetic Reading vs. PINN Prediction`}
        subtitle={`${activeSensor.locationLabel} · Units: °${temperatureUnit}`}
        badge="SYNTHETIC"
      >
        <div className="h-[360px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData} margin={{ top: 12, right: 16, left: 4, bottom: 8 }}>
              <CartesianGrid stroke="#DEE4D9" strokeDasharray="4 4" vertical={false} />
              <XAxis
                dataKey="timeSec"
                tickFormatter={(v) => `${v}s`}
                tick={{ fill: '#788379', fontSize: 11 }}
                axisLine={{ stroke: '#DEE4D9' }}
              />
              <YAxis
                tick={{ fill: '#788379', fontSize: 11 }}
                axisLine={false}
                tickLine={false}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#FFFFFF',
                  borderColor: '#DEE4D9',
                  borderRadius: '10px',
                  fontSize: '12px',
                }}
              />
              <Legend wrapperStyle={{ fontSize: '11px' }} />
              <Line
                type="monotone"
                dataKey="synthetic"
                name="Synthetic Sensor"
                stroke="#173D2D"
                strokeWidth={2.2}
                dot={{ r: 3.5, fill: '#B7CF83', stroke: '#173D2D' }}
              />
              <Line
                type="monotone"
                dataKey="predicted"
                name="PINN Prediction (Demo)"
                stroke="#245C43"
                strokeWidth={2}
                strokeDasharray="4 4"
                dot={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </ChartCard>
    </PageContainer>
  );
};
