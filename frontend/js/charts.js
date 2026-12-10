const MAX_HISTORY_POINTS = 30;

export const VARIABLE_META = {
  moisture_pct: { label: 'Humedad Volumétrica', unit: '%', decimals: 2 },
  ec_ds_m: { label: 'Conductividad EC', unit: 'dS/m', decimals: 2 },
  temperature_c: { label: 'Temperatura Suelo', unit: '°C', decimals: 2 },
  ph: { label: 'pH Activo', unit: 'pH', decimals: 2 },
  salinity_ppt: { label: 'Salinidad Disuelta', unit: 'ppt', decimals: 2 },
  nitrogen_mg_kg: { label: 'Nitrógeno (N)', unit: 'mg/kg', decimals: 1 },
  phosphorus_mg_kg: { label: 'Fósforo (P)', unit: 'mg/kg', decimals: 1 },
  potassium_mg_kg: { label: 'Potasio (K)', unit: 'mg/kg', decimals: 1 }
};

const ALL_VAR_KEYS = Object.keys(VARIABLE_META);

function createEmptyNodeHistory() {
  const rawSeries = {};
  const kalmanSeries = {};
  for (const k of ALL_VAR_KEYS) {
    rawSeries[k] = [];
    kalmanSeries[k] = [];
  }
  return {
    labels: [],
    raw: rawSeries,
    kalman: kalmanSeries,
    appliedActions: []
  };
}

export class TelemetryChartsManager {
  constructor({ kalmanCanvas, coupledCanvas }) {
    this.kalmanCanvas = kalmanCanvas;
    this.coupledCanvas = coupledCanvas;

    this.selectedNodeId = 'N1';
    this.selectedVariable = 'moisture_pct';
    this.historyByNode = new Map();

    for (const id of ['N1', 'N2', 'N3', 'N4', 'N5']) {
      this.historyByNode.set(id, createEmptyNodeHistory());
    }

    this._initCharts();
  }

  _initCharts() {
    const ChartLib = window.Chart;
    if (!ChartLib) {
      console.error('Chart.js CDN no disponible en window.Chart');
      return;
    }

    ChartLib.defaults.color = '#97adc9';
    ChartLib.defaults.font.family = "'JetBrains Mono', monospace";
    ChartLib.defaults.font.size = 10;

    // GRÁFICO 1: Lectura Cruda (Con Ruido) vs. Filtro de Kalman 1D
    const kCtx = this.kalmanCanvas.getContext('2d');
    const kalmanGrad = kCtx.createLinearGradient(0, 0, 0, 150);
    kalmanGrad.addColorStop(0, 'rgba(56, 189, 248, 0.25)');
    kalmanGrad.addColorStop(1, 'rgba(56, 189, 248, 0.0)');

    this.kalmanChart = new ChartLib(kCtx, {
      type: 'line',
      data: {
        labels: [],
        datasets: [
          {
            label: 'Crudo (Ruido)',
            data: [],
            borderColor: 'rgba(245, 158, 11, 0.85)',
            backgroundColor: 'rgba(245, 158, 11, 0.15)',
            borderWidth: 1.5,
            borderDash: [4, 3],
            pointRadius: 1.8,
            pointHoverRadius: 4,
            tension: 0.15,
            fill: false
          },
          {
            label: 'Kalman (Estimado)',
            data: [],
            borderColor: '#38bdf8',
            backgroundColor: kalmanGrad,
            borderWidth: 2.2,
            pointRadius: 2,
            pointHoverRadius: 4.5,
            tension: 0.32,
            fill: true
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 220 },
        interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: {
            display: true,
            position: 'top',
            align: 'end',
            labels: {
              boxWidth: 12,
              boxHeight: 2,
              padding: 8,
              color: '#cbd5e1',
              font: { size: 9.5 }
            }
          },
          tooltip: {
            backgroundColor: 'rgba(7, 13, 24, 0.94)',
            borderColor: 'rgba(56, 189, 248, 0.45)',
            borderWidth: 1,
            padding: 8,
            callbacks: {
              label: (ctx) => {
                const meta = VARIABLE_META[this.selectedVariable];
                const v = Number(ctx.parsed.y).toFixed(meta.decimals);
                return `${ctx.dataset.label}: ${v} ${meta.unit}`;
              }
            }
          }
        },
        scales: {
          x: {
            grid: { color: 'rgba(148, 163, 184, 0.08)' },
            ticks: { maxTicksLimit: 6, maxRotation: 0, font: { size: 9 } }
          },
          y: {
            grid: { color: 'rgba(148, 163, 184, 0.1)' },
            ticks: { maxTicksLimit: 5, font: { size: 9.5 } }
          }
        }
      }
    });

    // GRÁFICO 2: Evolución Física Acoplada Humedad (%) vs. Conductividad EC (dS/m)
    const cCtx = this.coupledCanvas.getContext('2d');
    this.coupledChart = new ChartLib(cCtx, {
      type: 'line',
      data: {
        labels: [],
        datasets: [
          {
            label: 'Humedad (%)',
            data: [],
            yAxisID: 'yMoisture',
            borderColor: '#10b981',
            backgroundColor: 'rgba(16, 185, 129, 0.14)',
            borderWidth: 2.1,
            pointRadius: [],
            pointBackgroundColor: [],
            tension: 0.32,
            fill: true
          },
          {
            label: 'EC Salina (dS/m)',
            data: [],
            yAxisID: 'yEc',
            borderColor: '#fb923c',
            backgroundColor: 'rgba(251, 146, 60, 0.1)',
            borderWidth: 2.0,
            pointRadius: 2,
            tension: 0.32,
            fill: false
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 220 },
        interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: {
            display: true,
            position: 'top',
            align: 'end',
            labels: {
              boxWidth: 12,
              boxHeight: 2,
              padding: 8,
              color: '#cbd5e1',
              font: { size: 9.5 }
            }
          },
          tooltip: {
            backgroundColor: 'rgba(7, 13, 24, 0.94)',
            borderColor: 'rgba(16, 185, 129, 0.45)',
            borderWidth: 1,
            padding: 8,
            callbacks: {
              afterBody: (items) => {
                if (!items.length) return '';
                const idx = items[0].dataIndex;
                const hist = this.historyByNode.get(this.selectedNodeId);
                const act = hist?.appliedActions?.[idx] ?? 0;
                if (act === 2) return 'Acción: 2 · Lavado Salino Profundo';
                if (act === 1) return 'Acción: 1 · Riego Ligero';
                return 'Acción: 0 · Mantener';
              }
            }
          }
        },
        scales: {
          x: {
            grid: { color: 'rgba(148, 163, 184, 0.08)' },
            ticks: { maxTicksLimit: 6, maxRotation: 0, font: { size: 9 } }
          },
          yMoisture: {
            type: 'linear',
            position: 'left',
            title: {
              display: true,
              text: '% Hum',
              color: '#34d399',
              font: { size: 9, weight: 'bold' }
            },
            grid: { color: 'rgba(148, 163, 184, 0.1)' },
            ticks: { color: '#34d399', maxTicksLimit: 5, font: { size: 9 } }
          },
          yEc: {
            type: 'linear',
            position: 'right',
            title: {
              display: true,
              text: 'EC dS/m',
              color: '#fb923c',
              font: { size: 9, weight: 'bold' }
            },
            grid: { drawOnChartArea: false },
            ticks: { color: '#fb923c', maxTicksLimit: 5, font: { size: 9 } }
          }
        }
      }
    });
  }

  /**
   * Registra un ciclo completo de telemetría para los 5 nodos
   */
  ingestTelemetry(payload) {
    if (!payload || !Array.isArray(payload.nodes)) return;

    const cycleTag = `#${payload.cycle_id ?? 0}`;

    for (const node of payload.nodes) {
      let hist = this.historyByNode.get(node.node_id);
      if (!hist) {
        hist = createEmptyNodeHistory();
        this.historyByNode.set(node.node_id, hist);
      }

      // Evitar duplicar el mismo cycle_id si llega por GET /api/state y luego por WS inicial
      if (hist.labels.length > 0 && hist.labels[hist.labels.length - 1] === cycleTag) {
        const lastIdx = hist.labels.length - 1;
        for (const key of ALL_VAR_KEYS) {
          hist.raw[key][lastIdx] = node.raw?.[key] ?? 0;
          hist.kalman[key][lastIdx] = node.kalman?.[key] ?? 0;
        }
        hist.appliedActions[lastIdx] = node.rl_agent?.applied_action ?? 0;
        continue;
      }

      hist.labels.push(cycleTag);
      if (hist.labels.length > MAX_HISTORY_POINTS) {
        hist.labels.shift();
      }

      for (const key of ALL_VAR_KEYS) {
        hist.raw[key].push(node.raw?.[key] ?? 0);
        if (hist.raw[key].length > MAX_HISTORY_POINTS) {
          hist.raw[key].shift();
        }

        hist.kalman[key].push(node.kalman?.[key] ?? 0);
        if (hist.kalman[key].length > MAX_HISTORY_POINTS) {
          hist.kalman[key].shift();
        }
      }

      hist.appliedActions.push(node.rl_agent?.applied_action ?? 0);
      if (hist.appliedActions.length > MAX_HISTORY_POINTS) {
        hist.appliedActions.shift();
      }
    }

    this.refreshDisplayedCharts();
  }

  setSelectedNode(nodeId) {
    this.selectedNodeId = nodeId;
    this.refreshDisplayedCharts();
  }

  setSelectedVariable(varKey) {
    if (!VARIABLE_META[varKey]) return;
    this.selectedVariable = varKey;
    this.refreshDisplayedCharts();
  }

  refreshDisplayedCharts() {
    if (!this.kalmanChart || !this.coupledChart) return;
    const hist = this.historyByNode.get(this.selectedNodeId);
    if (!hist) return;

    const varKey = this.selectedVariable;

    // Actualizar Gráfico 1 (Crudo vs Kalman)
    this.kalmanChart.data.labels = hist.labels.slice();
    this.kalmanChart.data.datasets[0].data = hist.raw[varKey].slice();
    this.kalmanChart.data.datasets[1].data = hist.kalman[varKey].slice();
    this.kalmanChart.update('none');

    // Actualizar Gráfico 2 (Humedad vs EC con marcadores de riego activo)
    const radii = hist.appliedActions.map((act) => (act === 2 ? 4.8 : act === 1 ? 3.6 : 1.8));
    const pointColors = hist.appliedActions.map((act) =>
      act === 2 ? '#00e5ff' : act === 1 ? '#38bdf8' : '#10b981'
    );

    this.coupledChart.data.labels = hist.labels.slice();
    this.coupledChart.data.datasets[0].data = hist.kalman.moisture_pct.slice();
    this.coupledChart.data.datasets[0].pointRadius = radii;
    this.coupledChart.data.datasets[0].pointBackgroundColor = pointColors;
    this.coupledChart.data.datasets[1].data = hist.kalman.ec_ds_m.slice();
    this.coupledChart.update('none');
  }
}
