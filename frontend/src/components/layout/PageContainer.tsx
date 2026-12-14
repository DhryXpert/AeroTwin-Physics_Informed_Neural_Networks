import React from 'react';
import { Info } from 'lucide-react';
import { useAeroTwinStore } from '../../store/useAeroTwinStore';

interface PageContainerProps {
  title?: string;
  subtitle?: string;
  demoNotice?: string;
  actions?: React.ReactNode;
  children: React.ReactNode;
}

export const PageContainer: React.FC<PageContainerProps> = ({
  title,
  subtitle,
  demoNotice,
  actions,
  children,
}) => {
  const showDemoBanners = useAeroTwinStore((s) => s.settings.showDemoBanners);

  return (
    <div className="mx-auto w-full max-w-[1440px] space-y-6 px-4 py-6 sm:px-6 lg:px-8">
      {(title || actions) && (
        <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
          <div>
            {title && (
              <h1 className="text-xl font-semibold tracking-tight text-aero-text sm:text-2xl">
                {title}
              </h1>
            )}
            {subtitle && (
              <p className="mt-1 max-w-3xl text-sm text-aero-muted">{subtitle}</p>
            )}
          </div>
          {actions && <div className="flex flex-wrap items-center gap-2.5">{actions}</div>}
        </div>
      )}

      {demoNotice && showDemoBanners && (
        <div className="flex items-start gap-2.5 rounded-xl border border-aero-sage/60 bg-aero-soft/70 px-4 py-2.5 text-xs text-aero-forest">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-aero-primary" />
          <span>{demoNotice}</span>
        </div>
      )}

      {children}
    </div>
  );
};
