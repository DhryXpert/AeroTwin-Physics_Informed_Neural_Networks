import type { Config } from 'tailwindcss';

const config: Config = {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        aero: {
          bg: '#F7F6EF',
          sidebar: '#EFEEE4',
          surface: '#FFFFFF',
          primary: '#245C43',
          forest: '#173D2D',
          sage: '#A8BCA5',
          soft: '#E4EDE2',
          accent: '#B7CF83',
          text: '#202C25',
          muted: '#788379',
          border: '#DEE4D9',
        },
      },
      fontFamily: {
        sans: ['Inter', '-apple-system', 'BlinkMacSystemFont', 'Segoe UI', 'sans-serif'],
        mono: ['JetBrains Mono', 'IBM Plex Mono', 'ui-monospace', 'monospace'],
      },
      boxShadow: {
        card: '0 1px 2px rgba(32, 44, 37, 0.04)',
      },
    },
  },
  plugins: [],
};

export default config;
