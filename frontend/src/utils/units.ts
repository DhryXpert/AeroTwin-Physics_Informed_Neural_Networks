import type { TemperatureUnit } from '../types/aerotwin';

export function convertTemp(tempK: number, unit: TemperatureUnit): number {
  return unit === 'C' ? tempK - 273.15 : tempK;
}

export function formatTemp(tempK: number, unit: TemperatureUnit, decimals = 1): string {
  const val = convertTemp(tempK, unit);
  return `${val.toFixed(decimals)} ${unit === 'C' ? '°C' : 'K'}`;
}

export function formatScientific(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
  if (value === 0) return '0.00';
  if (Math.abs(value) >= 0.01 && Math.abs(value) < 1000) {
    return value.toFixed(digits + 1);
  }
  return value.toExponential(digits);
}

/**
 * Perceptually legible thermal colormap (deep forest/slate cool -> amber -> bright thermal peak)
 * normalized t in [0, 1], returning RGB in [0, 1] for Three.js vertex colors.
 */
export function temperatureToRgb(tNorm: number): [number, number, number] {
  const t = Math.max(0, Math.min(1, tNorm));
  const stops: Array<[number, [number, number, number]]> = [
    [0.0, [0.14, 0.36, 0.26]],   // Cool cooled-channel (#245C43)
    [0.28, [0.35, 0.56, 0.44]],  // Mid-cool sage-teal
    [0.55, [0.85, 0.72, 0.28]],  // Warm amber
    [0.8, [0.88, 0.38, 0.16]],   // Hot orange-red
    [1.0, [0.98, 0.85, 0.42]],   // Peak leading-edge hotspot
  ];

  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (t >= t0 && t <= t1) {
      const f = (t - t0) / (t1 - t0);
      return [
        c0[0] + (c1[0] - c0[0]) * f,
        c0[1] + (c1[1] - c0[1]) * f,
        c0[2] + (c1[2] - c0[2]) * f,
      ];
    }
  }
  return stops[stops.length - 1][1];
}

export function temperatureToCssHex(tNorm: number): string {
  const [r, g, b] = temperatureToRgb(tNorm);
  const toHex = (v: number) =>
    Math.round(v * 255)
      .toString(16)
      .padStart(2, '0');
  return `#${toHex(r)}${toHex(g)}${toHex(b)}`;
}
