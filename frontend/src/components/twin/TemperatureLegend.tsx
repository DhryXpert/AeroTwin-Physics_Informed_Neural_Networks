import React from 'react';
import { useAeroTwinStore } from '../../store/useAeroTwinStore';
import { formatTemp, temperatureToCssHex } from '../../utils/units';

interface TemperatureLegendProps {
  tMinK: number;
  tMaxK: number;
  className?: string;
}

export const TemperatureLegend: React.FC<TemperatureLegendProps> = ({
  tMinK,
  tMaxK,
  className = '',
}) => {
  const unit = useAeroTwinStore((s) => s.temperatureUnit);
  const stops = [0, 0.25, 0.5, 0.75, 1].map((t) => temperatureToCssHex(t));
  const tMidK = (tMinK + tMaxK) / 2;

  return (
    <div
      className={`rounded-xl border border-aero-border bg-aero-surface/95 px-3.5 py-2.5 shadow-card ${className}`}
    >
      <div className="mb-1.5 flex items-center justify-between gap-4 text-[11px] font-medium text-aero-muted">
        <span>Blade Thermal Field</span>
        <span className="font-mono text-aero-text">
          {unit === 'C' ? 'Celsius (°C)' : 'Kelvin (K)'}
        </span>
      </div>
      <div
        className="h-2.5 w-full rounded-full border border-aero-border"
        style={{
          background: `linear-gradient(90deg, ${stops.join(', ')})`,
        }}
      />
      <div className="mt-1.5 flex items-center justify-between font-mono text-[11px] text-aero-text tabular-nums">
        <span>{formatTemp(tMinK, unit, 0)}</span>
        <span className="text-aero-muted">{formatTemp(tMidK, unit, 0)}</span>
        <span>{formatTemp(tMaxK, unit, 0)}</span>
      </div>
    </div>
  );
};
