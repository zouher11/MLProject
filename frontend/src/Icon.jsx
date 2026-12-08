import React from 'react';

// Pictogrammes monochromes : même épaisseur de trait à toutes les tailles.
const paths = {
  road: 'M2 21 8 3m14 18L16 3M12 4v3m0 4v3m0 4v3',
  plus: 'M12 5v14M5 12h14',
  assistant: 'M20 15a3 3 0 0 1-3 3H9l-5 3V6a3 3 0 0 1 3-3h10a3 3 0 0 1 3 3zM8 9h8M8 13h5',
  chart: 'M3 3v17h18M7 15l4-5 3 2 6-7',
  data: 'M3 5h18v14H3zM3 10h18M9 10v9',
  scan: 'M8 3H4a1 1 0 0 0-1 1v4m13-5h4a1 1 0 0 1 1 1v4M3 16v4a1 1 0 0 0 1 1h4m13-5v4a1 1 0 0 1-1 1h-4M8 12h8',
  lock: 'M6 10h12v11H6zM8 10V7a4 4 0 0 1 8 0v3M12 14v3',
  layers: 'm12 3 10 5-10 5L2 8zm-9 9 9 5 9-5M3 16l9 5 9-5',
  upload: 'M12 16V3m-5 5 5-5 5 5M3 15v5h18v-5',
  photo: 'M3 3h18v18H3zM4 18l6-6 4 4 3-3 4 4M8 8h.01'
};

export default function Icon({name}) {
  return <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor"
    strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d={paths[name]}/>
  </svg>;
}
