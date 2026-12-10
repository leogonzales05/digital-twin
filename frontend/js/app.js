import { SoilTerrain3D, DEFAULT_NODES_META } from './terrain3d.js';
import { TelemetryChartsManager } from './charts.js';

const BACKEND_HTTP = 'http://127.0.0.1:8080';
const BACKEND_WS = 'ws://127.0.0.1:8080/ws';

const KALMAN_TABLE_ROWS = [
  { key: 'moisture_pct', label: 'Humedad Vol.', unit: '%', dec: 2, warnDelta: 2.2 },
  { key: 'ec_ds_m', label: 'Conductividad EC', unit: 'dS/m', dec: 2, warnDelta: 0.45 },
  { key: 'temperature_c', label: 'Temperatura', unit: '°C', dec: 2, warnDelta: 1.4 },
  { key: 'ph', label: 'pH Activo', unit: '', dec: 2, warnDelta: 0.3 },
  { key: 'salinity_ppt', label: 'Salinidad', unit: 'ppt', dec: 2, warnDelta: 0.3 },
  { key: 'nitrogen_mg_kg', label: 'Nitrógeno (N)', unit: 'mg/kg', dec: 1, warnDelta: 4.5 },
  { key: 'phosphorus_mg_kg', label: 'Fósforo (P)', unit: 'mg/kg', dec: 1, warnDelta: 2.5 },
  { key: 'potassium_mg_kg', label: 'Potasio (K)', unit: 'mg/kg', dec: 1, warnDelta: 9.0 }
];

const ACTION_LABELS = {
  0: 'Mantener',
  1: 'Riego ligero',
  2: 'Riego profundo de lavado salino'
};

/**
 * Simulador físico-agronómico ligero para el "Modo Demo Local" opcional
 * Respeta estrictamente el contrato TelemetryPayload de schema_contract.md
 */
class LocalDemoSimulator {
  constructor() {
    this.cycleId = 1;
    this.globalAutopilot = true;
    this.nodeAutopilot = { N1: true, N2: true, N3: true, N4: true, N5: true };
    this.manualCommand = {};
    this.faultModes = { N1: 'clear', N2: 'clear', N3: 'clear', N4: 'clear', N5: 'clear' };

    // Estados físicos iniciales diferenciados por zona edáfica del valle Huaral/Chancay
    const presets = {
      N1: { m: 27.4, ec: 2.15, t: 23.4, ph: 6.82, n: 46.0, p: 22.4, k: 172.0 },
      N2: { m: 29.1, ec: 2.38, t: 23.9, ph: 6.91, n: 54.5, p: 26.1, k: 188.0 },
      N3: { m: 26.2, ec: 2.65, t: 24.3, ph: 6.76, n: 48.2, p: 23.5, k: 176.5 },
      N4: { m: 17.8, ec: 2.95, t: 25.8, ph: 6.62, n: 35.0, p: 17.8, k: 145.0 },
      N5: { m: 31.2, ec: 4.35, t: 24.6, ph: 7.38, n: 41.5, p: 20.2, k: 162.0 }
    };

    this.states = new Map();
    for (const meta of DEFAULT_NODES_META) {
      const p = presets[meta.node_id];
      this.states.set(meta.node_id, {
        meta,
        trueState: { ...p },
        kalmanEst: { ...p }
      });
    }
  }

  applyControl(cmd) {
    if (cmd.command_type === 'set_global_autopilot') {
      this.globalAutopilot = Boolean(cmd.enabled);
    } else if (cmd.command_type === 'set_node_autopilot' && cmd.node_id) {
      this.nodeAutopilot[cmd.node_id] = Boolean(cmd.enabled);
    } else if (cmd.command_type === 'manual_irrigation' && cmd.node_id) {
      this.manualCommand[cmd.node_id] = Number(cmd.action) || 0;
    } else if (cmd.command_type === 'inject_fault' && cmd.node_id) {
      this.faultModes[cmd.node_id] = cmd.fault_mode || 'clear';
      if (cmd.fault_mode === 'salinity_shock') {
        const st = this.states.get(cmd.node_id);
        if (st) st.trueState.ec = Math.min(6.2, st.trueState.ec + 1.85);
      } else if (cmd.fault_mode === 'clear') {
        const st = this.states.get(cmd.node_id);
        if (st && st.trueState.ec > 3.6) st.trueState.ec = 2.65;
      }
    }
  }

  _gauss() {
    let u = 0;
    let v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
  }

  step() {
    const phase = this.cycleId * 0.08;
    const solar = 665 + 95 * Math.sin(phase);
    const ambientTemp = 24.4 + 1.6 * Math.sin(phase - 0.3);
    const et0 = +(0.38 + (solar / 1000) * 0.16).toFixed(2);

    const nodesOut = [];

    for (const [id, st] of this.states.entries()) {
      const s = st.trueState;
      const k = st.kalmanEst;
      const fault = this.faultModes[id];

      // Política Q-Learning tabular sintética coherente
      const mState = k.m < 20.5 ? 'M_LOW' : k.m > 33.0 ? 'M_HIGH' : 'M_OPT';
      const ecState = k.ec > 3.8 ? 'EC_CRIT' : k.ec > 2.8 ? 'EC_MOD' : 'EC_LOW';
      const tState = k.t > 27.5 ? 'T_HIGH' : 'T_MOD';
      const stateKey = `${mState}|${ecState}|${tState}`;

      let qValues = [1.75, 0.45, -0.55];
      if (ecState === 'EC_CRIT') {
        qValues = [-0.95, 0.42, 2.35];
      } else if (mState === 'M_LOW') {
        qValues = [-0.62, 1.92, 0.78];
      } else if (ecState === 'EC_MOD' && k.m < 24.5) {
        qValues = [0.35, 1.54, 0.88];
      }

      let recAction = 0;
      if (qValues[1] > qValues[recAction]) recAction = 1;
      if (qValues[2] > qValues[recAction]) recAction = 2;

      const autoEnabled = this.globalAutopilot && this.nodeAutopilot[id];
      let appliedAction = 0;
      let controlSource = 'autopilot_rl';

      if (this.manualCommand[id] !== undefined) {
        appliedAction = this.manualCommand[id];
        controlSource = 'manual_override';
        delete this.manualCommand[id];
      } else if (autoEnabled) {
        appliedAction = recAction;
        controlSource = 'autopilot_rl';
      } else {
        appliedAction = 0;
        controlSource = 'manual_hold';
      }

      // Evolución física acoplada Humedad ↔ Conductividad EC
      const evapLoss = et0 * (id === 'N4' ? 0.95 : 0.62);
      const irrigGain = appliedAction === 2 ? 3.8 : appliedAction === 1 ? 1.85 : 0.0;
      s.m = Math.max(10.0, Math.min(41.0, s.m - evapLoss + irrigGain));

      const ecLeach = appliedAction === 2 ? -0.48 : appliedAction === 1 ? -0.11 : 0.035;
      s.ec = Math.max(1.05, Math.min(6.2, s.ec + ecLeach + (id === 'N5' ? 0.025 : 0.0)));
      s.t = Math.max(17.5, Math.min(33.0, s.t + (ambientTemp - s.t) * 0.14 - irrigGain * 0.12));
      s.ph = Math.max(5.5, Math.min(8.2, s.ph + (appliedAction === 2 ? -0.03 : 0.005) + this._gauss() * 0.01));
      s.n = Math.max(22, Math.min(85, s.n - (appliedAction === 2 ? 0.55 : 0.08) + 0.05));
      s.p = Math.max(12, Math.min(45, s.p - 0.03 + 0.02));
      s.k = Math.max(110, Math.min(230, s.k - (appliedAction === 2 ? 0.8 : 0.1) + 0.08));

      // Ruido de medición + eventual falla de sensor ("sensor_spike")
      const spikeMoist = fault === 'sensor_spike' ? 14.5 * (this.cycleId % 2 === 0 ? 1 : -0.85) : 0;
      const spikeEc = fault === 'sensor_spike' ? 2.35 : 0;

      const raw = {
        temperature_c: +(s.t + this._gauss() * 0.42).toFixed(2),
        moisture_pct: +(s.m + this._gauss() * 0.95 + spikeMoist).toFixed(2),
        ec_ds_m: +(s.ec + this._gauss() * 0.14 + spikeEc).toFixed(2),
        ph: +(s.ph + this._gauss() * 0.07).toFixed(2),
        salinity_ppt: +((s.ec + spikeEc) * 0.64 + this._gauss() * 0.06).toFixed(2),
        nitrogen_mg_kg: +(s.n + this._gauss() * 1.4).toFixed(1),
        phosphorus_mg_kg: +(s.p + this._gauss() * 0.8).toFixed(1),
        potassium_mg_kg: +(s.k + this._gauss() * 2.6).toFixed(1)
      };

      // Filtro de Kalman 1D con rechazo parcial de outliers severos
      const gain = fault === 'sensor_spike' ? 0.08 : 0.34;
      k.t = k.t + gain * (raw.temperature_c - k.t);
      k.m = k.m + gain * (raw.moisture_pct - k.m);
      k.ec = k.ec + gain * (raw.ec_ds_m - k.ec);
      k.ph = k.ph + 0.3 * (raw.ph - k.ph);
      k.n = k.n + 0.3 * (raw.nitrogen_mg_kg - k.n);
      k.p = k.p + 0.3 * (raw.phosphorus_mg_kg - k.p);
      k.k = k.k + 0.3 * (raw.potassium_mg_kg - k.k);

      const kalman = {
        temperature_c: +k.t.toFixed(2),
        moisture_pct: +k.m.toFixed(2),
        ec_ds_m: +k.ec.toFixed(2),
        ph: +k.ph.toFixed(2),
        salinity_ppt: +(k.ec * 0.64).toFixed(2),
        nitrogen_mg_kg: +k.n.toFixed(1),
        phosphorus_mg_kg: +k.p.toFixed(1),
        potassium_mg_kg: +k.k.toFixed(1)
      };

      // Índice de estrés y diagnóstico de anomalías
      const moistDeficit = Math.max(0, (23.0 - kalman.moisture_pct) / 15.0);
      const saltStress = Math.max(0, (kalman.ec_ds_m - 2.4) / 3.2);
      const stressIndex = +Math.min(1.0, Math.max(0.04, 0.52 * moistDeficit + 0.58 * saltStress)).toFixed(2);

      let anomaly = {
        is_anomaly: false,
        anomaly_type: 'none',
        severity: stressIndex > 0.45 ? 'warning' : 'normal',
        score: +(0.07 + stressIndex * 0.18).toFixed(2),
        z_score_max: +(0.75 + Math.abs(raw.moisture_pct - kalman.moisture_pct) * 0.35).toFixed(2),
        triggered_variables: [],
        description: 'Operación nominal del nodo y suelo en equilibrio dinámico.'
      };

      if (fault === 'sensor_spike') {
        anomaly = {
          is_anomaly: true,
          anomaly_type: 'hardware_fault',
          severity: 'critical',
          score: 0.89,
          z_score_max: 6.42,
          triggered_variables: ['moisture_pct', 'ec_ds_m'],
          description:
            'Residuo de innovación Kalman extremo no correlacionado físicamente. Falla espuria de transductor aislada.'
        };
      } else if (kalman.ec_ds_m > 3.95 || kalman.moisture_pct < 16.5) {
        const vars = [];
        if (kalman.ec_ds_m > 3.95) vars.push('ec_ds_m', 'salinity_ppt');
        if (kalman.moisture_pct < 16.5) vars.push('moisture_pct');
        anomaly = {
          is_anomaly: true,
          anomaly_type: 'soil_stress',
          severity: 'critical',
          score: 0.78,
          z_score_max: 3.84,
          triggered_variables: vars,
          description:
            kalman.ec_ds_m > 3.95
              ? 'Acumulación osmótica salina crítica detectada en serie filtrada (EC > 4.0 dS/m). Requiere lixiviación.'
              : 'Déficit hídrico severo en zona radicular confirmado por estimador de Kalman.'
        };
      }

      const fcMoist = +(Math.max(9.0, Math.min(41.0, kalman.moisture_pct - evapLoss * 3 + irrigGain * 0.8))).toFixed(2);
      const fcEc = +(Math.max(1.0, Math.min(6.2, kalman.ec_ds_m + ecLeach * 1.4))).toFixed(2);
      const fcStress = +Math.min(
        1.0,
        Math.max(0.04, 0.52 * Math.max(0, (23 - fcMoist) / 15) + 0.58 * Math.max(0, (fcEc - 2.4) / 3.2))
      ).toFixed(2);

      nodesOut.push({
        node_id: id,
        name: st.meta.name,
        zone_profile: st.meta.zone_profile,
        coordinates: {
          lat: st.meta.lat,
          lon: st.meta.lon,
          x_norm: st.meta.x_norm,
          z_norm: st.meta.z_norm,
          elevation_m: st.meta.elevation_m
        },
        autopilot_enabled: Boolean(this.nodeAutopilot[id]),
        raw,
        kalman,
        stress_index: stressIndex,
        anomaly,
        rl_agent: {
          recommended_action: recAction,
          recommended_label: ACTION_LABELS[recAction],
          applied_action: appliedAction,
          applied_label: ACTION_LABELS[appliedAction],
          control_source: controlSource,
          state_key: stateKey,
          q_values: qValues,
          confidence: 0.86
        },
        forecast_30m: {
          horizon_minutes: 30,
          temperature_c: +(kalman.temperature_c + 0.25).toFixed(2),
          moisture_pct: fcMoist,
          ec_ds_m: fcEc,
          ph: +(kalman.ph - (appliedAction === 2 ? 0.04 : 0.0)).toFixed(2),
          salinity_ppt: +(fcEc * 0.64).toFixed(2),
          stress_index: fcStress
        }
      });
    }

    const payload = {
      schema_version: '1.0.0',
      timestamp_utc: new Date().toISOString(),
      cycle_id: this.cycleId++,
      sampling_interval_sec: 3.0,
      site: {
        name: 'Valle Costero Agrícola - Huaral/Chancay',
        lat: -11.503806,
        lon: -77.300275,
        ambient_temp_c: +ambientTemp.toFixed(1),
        solar_irradiance_w_m2: +solar.toFixed(0),
        evapotranspiration_mm_h: et0
      },
      global_autopilot: this.globalAutopilot,
      nodes: nodesOut
    };

    return payload;
  }
}

class DigitalTwinApp {
  constructor() {
    this.selectedNodeId = 'N1';
    this.latestPayload = null;
    this.globalAutopilot = true;
    this.nodeAutopilotMap = { N1: true, N2: true, N3: true, N4: true, N5: true };

    // Estado WebSocket y reconexión exponencial
    this.ws = null;
    this.wsConnected = false;
    this.reconnectAttempts = 0;
    this.reconnectTimer = null;

    // Estado Modo Demo Local
    this.demoSimulator = new LocalDemoSimulator();
    this.demoActive = false;
    this.demoTimer = null;
    this.toastTimer = null;

    this._cacheDOM();
    this._initSubsystems();
    this._bindUIControls();
    this._renderInitialPlaceholders();

    // Iniciar conexión al backend real
    this._fetchInitialBackendState();
    this._connectWebSocket();
  }

  _cacheDOM() {
    this.dom = {
      siteName: document.getElementById('siteName'),
      siteCoords: document.getElementById('siteCoords'),
      siteAmbientTemp: document.getElementById('siteAmbientTemp'),
      siteSolarIrradiance: document.getElementById('siteSolarIrradiance'),
      siteEt0: document.getElementById('siteEt0'),
      cycleCounter: document.getElementById('cycleCounter'),
      lastTimestamp: document.getElementById('lastTimestamp'),

      wsStatusBadge: document.getElementById('wsStatusBadge'),
      wsStatusText: document.getElementById('wsStatusText'),
      btnDemoMode: document.getElementById('btnDemoMode'),
      btnDemoText: document.getElementById('btnDemoText'),

      toggleGlobalAutopilot: document.getElementById('toggleGlobalAutopilot'),
      globalAutopilotStateText: document.getElementById('globalAutopilotStateText'),

      layerButtons: Array.from(document.querySelectorAll('.layer-btn')),
      nodeChips: Array.from(document.querySelectorAll('.node-chip')),
      btnToggleWireframe: document.getElementById('btnToggleWireframe'),
      btnResetCamera: document.getElementById('btnResetCamera'),
      commandToast: document.getElementById('commandToast'),

      // Inspector de Nodo Seleccionado
      selNodeId: document.getElementById('selNodeId'),
      selNodeZone: document.getElementById('selNodeZone'),
      selNodeName: document.getElementById('selNodeName'),
      selStressValue: document.getElementById('selStressValue'),
      selNodeLatLon: document.getElementById('selNodeLatLon'),
      selNodeElev: document.getElementById('selNodeElev'),
      selNodeXZ: document.getElementById('selNodeXZ'),

      // Anomalías
      anomalyCard: document.getElementById('anomalyCard'),
      anomalyTypeBadge: document.getElementById('anomalyTypeBadge'),
      anomalyDescription: document.getElementById('anomalyDescription'),
      anomalySeverityText: document.getElementById('anomalySeverityText'),
      anomalyScoreText: document.getElementById('anomalyScoreText'),
      anomalyZScoreText: document.getElementById('anomalyZScoreText'),
      anomalyTriggeredVars: document.getElementById('anomalyTriggeredVars'),

      // Tabla Kalman
      kalmanComparisonBody: document.getElementById('kalmanComparisonBody'),

      // Agente RL y Proyección +30m
      rlControlSourceBadge: document.getElementById('rlControlSourceBadge'),
      rlRecommendedLabel: document.getElementById('rlRecommendedLabel'),
      rlAppliedLabel: document.getElementById('rlAppliedLabel'),
      rlStateKey: document.getElementById('rlStateKey'),
      rlConfidence: document.getElementById('rlConfidence'),
      qVal0: document.getElementById('qVal0'),
      qVal1: document.getElementById('qVal1'),
      qVal2: document.getElementById('qVal2'),
      qFill0: document.getElementById('qFill0'),
      qFill1: document.getElementById('qFill1'),
      qFill2: document.getElementById('qFill2'),
      qBarItems: Array.from(document.querySelectorAll('.q-bar-item')),

      fcMoisture: document.getElementById('fcMoisture'),
      fcEc: document.getElementById('fcEc'),
      fcTemp: document.getElementById('fcTemp'),
      fcPh: document.getElementById('fcPh'),
      fcSalinity: document.getElementById('fcSalinity'),
      fcStress: document.getElementById('fcStress'),

      // Controles en lazo cerrado
      toggleNodeAutopilot: document.getElementById('toggleNodeAutopilot'),
      irrigButtons: [
        document.getElementById('btnIrrig0'),
        document.getElementById('btnIrrig1'),
        document.getElementById('btnIrrig2')
      ],
      btnFaultSpike: document.getElementById('btnFaultSpike'),
      btnFaultSalinity: document.getElementById('btnFaultSalinity'),
      btnFaultClear: document.getElementById('btnFaultClear'),

      chartVariableSelect: document.getElementById('chartVariableSelect')
    };
  }

  _initSubsystems() {
    this.terrain3d = new SoilTerrain3D({
      canvas: document.getElementById('terrainCanvas'),
      labelsContainer: document.getElementById('nodeLabelsOverlay'),
      tooltipEl: document.getElementById('raycastTooltip'),
      onNodeSelect: (nodeId) => this.selectNode(nodeId, false)
    });

    this.charts = new TelemetryChartsManager({
      kalmanCanvas: document.getElementById('kalmanChart'),
      coupledCanvas: document.getElementById('coupledChart')
    });
  }

  _bindUIControls() {
    // Selección de capa 3D
    for (const btn of this.dom.layerButtons) {
      btn.addEventListener('click', () => {
        const layer = btn.dataset.layer;
        for (const b of this.dom.layerButtons) {
          b.classList.toggle('active', b === btn);
        }
        this.terrain3d.setActiveLayer(layer);

        // Sincroniza automáticamente la serie del gráfico Kalman si corresponde a una variable medida
        const directChartVars = ['moisture_pct', 'ec_ds_m', 'ph', 'temperature_c'];
        if (directChartVars.includes(layer)) {
          this.dom.chartVariableSelect.value = layer;
          this.charts.setSelectedVariable(layer);
        } else if (layer === 'npk_index') {
          this.dom.chartVariableSelect.value = 'nitrogen_mg_kg';
          this.charts.setSelectedVariable('nitrogen_mg_kg');
        }
      });
    }

    // Selector rápido de nodos N1..N5
    for (const chip of this.dom.nodeChips) {
      chip.addEventListener('click', () => {
        this.selectNode(chip.dataset.node, true);
      });
    }

    // Malla 64x64 y cámara
    this.dom.btnToggleWireframe.addEventListener('click', () => {
      const visible = this.terrain3d.toggleWireframe();
      this.dom.btnToggleWireframe.classList.toggle('active', visible);
    });

    this.dom.btnResetCamera.addEventListener('click', () => {
      this.terrain3d.resetCamera();
    });

    // Selector de variable en Gráfico 1
    this.dom.chartVariableSelect.addEventListener('change', (e) => {
      this.charts.setSelectedVariable(e.target.value);
    });

    // Modo Demo Local (Opcional)
    this.dom.btnDemoMode.addEventListener('click', () => {
      if (this.demoActive) {
        this._stopDemoMode(false);
      } else {
        this._startDemoMode();
      }
    });

    // Piloto Automático RL Global
    this.dom.toggleGlobalAutopilot.addEventListener('change', (e) => {
      const enabled = e.target.checked;
      this._updateGlobalAutopilotUI(enabled);
      this._sendControlCommand({
        command_type: 'set_global_autopilot',
        enabled
      });
    });

    // Piloto Automático RL por Nodo
    this.dom.toggleNodeAutopilot.addEventListener('change', (e) => {
      const enabled = e.target.checked;
      this.nodeAutopilotMap[this.selectedNodeId] = enabled;
      this._sendControlCommand({
        command_type: 'set_node_autopilot',
        node_id: this.selectedNodeId,
        enabled
      });
    });

    // Botones de Riego Manual (0, 1, 2)
    for (const btn of this.dom.irrigButtons) {
      btn.addEventListener('click', () => {
        const action = Number(btn.dataset.action);
        this._sendControlCommand({
          command_type: 'manual_irrigation',
          node_id: this.selectedNodeId,
          action
        });
      });
    }

    // Botones de Inyección de Perturbación Experimental
    const faultButtons = [
      this.dom.btnFaultSpike,
      this.dom.btnFaultSalinity,
      this.dom.btnFaultClear
    ];
    for (const btn of faultButtons) {
      btn.addEventListener('click', () => {
        const faultMode = btn.dataset.fault;
        this._sendControlCommand({
          command_type: 'inject_fault',
          node_id: this.selectedNodeId,
          fault_mode: faultMode
        });
      });
    }
  }

  _renderInitialPlaceholders() {
    // Rellena tabla Kalman inicial limpia antes de recibir telemetría
    this.dom.kalmanComparisonBody.innerHTML = KALMAN_TABLE_ROWS.map(
      (r) => `
      <tr>
        <td>${r.label} ${r.unit ? `<span style="color:#667d9a">(${r.unit})</span>` : ''}</td>
        <td>--</td>
        <td class="kalman-col">--</td>
        <td class="delta-low">--</td>
      </tr>`
    ).join('');
  }

  selectNode(nodeId, focusCamera = false) {
    this.selectedNodeId = nodeId;
    for (const chip of this.dom.nodeChips) {
      chip.classList.toggle('active', chip.dataset.node === nodeId);
    }

    this.terrain3d.setSelectedNode(nodeId, focusCamera);
    this.charts.setSelectedNode(nodeId);

    if (this.latestPayload) {
      this._renderInspectorForSelectedNode();
    } else {
      const fallbackMeta = DEFAULT_NODES_META.find((m) => m.node_id === nodeId);
      if (fallbackMeta) {
        this.dom.selNodeId.textContent = fallbackMeta.node_id;
        this.dom.selNodeZone.textContent = fallbackMeta.zone_profile;
        this.dom.selNodeName.textContent = fallbackMeta.name;
        this.dom.selNodeLatLon.textContent = `${fallbackMeta.lat.toFixed(6)}, ${fallbackMeta.lon.toFixed(6)}`;
        this.dom.selNodeElev.textContent = `${fallbackMeta.elevation_m.toFixed(1)} m s.n.m.`;
        this.dom.selNodeXZ.textContent = `(${fallbackMeta.x_norm.toFixed(2)}, ${fallbackMeta.z_norm.toFixed(2)})`;
      }
    }
  }

  /**
   * Consulta inicial no bloqueante a GET /api/state
   */
  async _fetchInitialBackendState() {
    try {
      const resp = await fetch(`${BACKEND_HTTP}/api/state`, { method: 'GET' });
      if (!resp.ok) return;
      const body = await resp.json();

      if (typeof body.global_autopilot === 'boolean') {
        this._updateGlobalAutopilotUI(body.global_autopilot);
      }
      if (body.node_autopilot && typeof body.node_autopilot === 'object') {
        Object.assign(this.nodeAutopilotMap, body.node_autopilot);
      }

      const candidatePayload = body.nodes
        ? body
        : body.telemetry?.nodes
        ? body.telemetry
        : body.data?.nodes
        ? body.data
        : null;

      if (candidatePayload) {
        this._onRealTelemetryReceived(candidatePayload);
      }
    } catch {
      // Silencioso: el cliente WebSocket gestionará la reconexión automática
    }
  }

  /**
   * Cliente WebSocket con reconexión exponencial automática
   */
  _connectWebSocket() {
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }

    this._setWsBadge('connecting', this.reconnectAttempts > 0 ? 'RECONECTANDO WS' : 'CONECTANDO WS');

    let socket;
    try {
      socket = new WebSocket(BACKEND_WS);
    } catch {
      this._scheduleReconnect();
      return;
    }

    this.ws = socket;

    socket.addEventListener('open', () => {
      this.wsConnected = true;
      this.reconnectAttempts = 0;
      this._setWsBadge('online', 'ENLACE WS ACTIVO');
    });

    socket.addEventListener('message', (event) => {
      try {
        const msg = JSON.parse(event.data);
        if (msg.event === 'telemetry' && msg.data) {
          this._onRealTelemetryReceived(msg.data);
        } else if (msg.event === 'control_ack' && msg.data) {
          this._handleControlAck(msg.data);
        } else if (Array.isArray(msg.nodes)) {
          this._onRealTelemetryReceived(msg);
        }
      } catch (err) {
        console.warn('Mensaje WS inválido:', err);
      }
    });

    socket.addEventListener('close', () => {
      this.wsConnected = false;
      this._scheduleReconnect();
    });

    socket.addEventListener('error', () => {
      socket.close();
    });
  }

  _scheduleReconnect() {
    if (this.reconnectTimer) return;
    const baseDelay = Math.min(15000, 1000 * Math.pow(2, this.reconnectAttempts));
    const jitter = Math.round(Math.random() * 350);
    const delay = baseDelay + jitter;
    this.reconnectAttempts++;

    const sec = (delay / 1000).toFixed(1);
    this._setWsBadge('offline', `WS OFFLINE · ${sec}s`);

    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      this._connectWebSocket();
    }, delay);
  }

  _setWsBadge(mode, text) {
    this.dom.wsStatusBadge.classList.remove('ws-online', 'ws-connecting', 'ws-offline');
    if (mode === 'online') {
      this.dom.wsStatusBadge.classList.add('ws-online');
    } else if (mode === 'connecting') {
      this.dom.wsStatusBadge.classList.add('ws-connecting');
    } else {
      this.dom.wsStatusBadge.classList.add('ws-offline');
    }
    this.dom.wsStatusText.textContent = text;
  }

  /**
   * Se invoca al recibir telemetría real desde /backend:
   * Desactiva de inmediato el Modo Demo Local si estaba encendido.
   */
  _onRealTelemetryReceived(payload) {
    if (this.demoActive) {
      this._stopDemoMode(true);
    }
    this._processTelemetryPayload(payload);
  }

  _startDemoMode() {
    if (this.demoActive) return;
    this.demoActive = true;
    this.dom.btnDemoMode.classList.add('active');
    this.dom.btnDemoText.textContent = 'Demo Local Activo';
    this._showToast('Modo Demo Local iniciado (se apagará al recibir WS real)');

    const tick = () => {
      if (!this.demoActive) return;
      const sample = this.demoSimulator.step();
      this._processTelemetryPayload(sample);
    };

    tick();
    this.demoTimer = setInterval(tick, 2500);
  }

  _stopDemoMode(autoTriggeredByRealData) {
    this.demoActive = false;
    if (this.demoTimer) {
      clearInterval(this.demoTimer);
      this.demoTimer = null;
    }
    this.dom.btnDemoMode.classList.remove('active');
    this.dom.btnDemoText.textContent = 'Modo Demo Local';

    if (autoTriggeredByRealData) {
      // Limpia el historial sintético para graficar únicamente telemetría real
      for (const hist of this.charts.historyByNode.values()) {
        hist.labels.length = 0;
        hist.appliedActions.length = 0;
        for (const k of Object.keys(hist.raw)) {
          hist.raw[k].length = 0;
          hist.kalman[k].length = 0;
        }
      }
      this._showToast('Telemetría real recibida por WS · Modo Demo desactivado');
    } else {
      this._showToast('Modo Demo Local detenido');
    }
  }

  _handleControlAck(ackData) {
    if (typeof ackData.global_autopilot === 'boolean') {
      this._updateGlobalAutopilotUI(ackData.global_autopilot);
    }
    if (ackData.node_autopilot && typeof ackData.node_autopilot === 'object') {
      Object.assign(this.nodeAutopilotMap, ackData.node_autopilot);
      if (this.selectedNodeId in this.nodeAutopilotMap) {
        this.dom.toggleNodeAutopilot.checked = Boolean(this.nodeAutopilotMap[this.selectedNodeId]);
      }
    }
  }

  /**
   * Envía comandos de control en lazo cerrado vía POST http://127.0.0.1:8080/api/control
   */
  async _sendControlCommand(commandBody) {
    // Si el Modo Demo Local está activo, refleja el lazo cerrado también localmente
    if (this.demoActive) {
      this.demoSimulator.applyControl(commandBody);
    }

    try {
      const resp = await fetch(`${BACKEND_HTTP}/api/control`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(commandBody)
      });

      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }

      const sync = await resp.json();
      if (typeof sync.global_autopilot === 'boolean') {
        this._updateGlobalAutopilotUI(sync.global_autopilot);
      }
      if (sync.node_autopilot) {
        Object.assign(this.nodeAutopilotMap, sync.node_autopilot);
      }

      this._showToast(this._formatCommandToast(commandBody, true));
    } catch {
      if (this.demoActive) {
        this._showToast(this._formatCommandToast(commandBody, false, true));
      } else {
        this._showToast(`Backend offline (127.0.0.1:8080) · Comando no entregado`);
      }
    }
  }

  _formatCommandToast(cmd, backendOk, isDemo = false) {
    const suffix = isDemo ? ' [Demo Local]' : backendOk ? ' [ACK Backend]' : '';
    if (cmd.command_type === 'set_global_autopilot') {
      return `Piloto Automático Global: ${cmd.enabled ? 'ACTIVADO' : 'MANUAL'}${suffix}`;
    }
    if (cmd.command_type === 'set_node_autopilot') {
      return `Autopiloto ${cmd.node_id}: ${cmd.enabled ? 'ON' : 'OFF'}${suffix}`;
    }
    if (cmd.command_type === 'manual_irrigation') {
      return `Comando ${cmd.node_id} → Acción ${cmd.action} (${ACTION_LABELS[cmd.action]})${suffix}`;
    }
    if (cmd.command_type === 'inject_fault') {
      return `Perturbación ${cmd.node_id} → ${cmd.fault_mode}${suffix}`;
    }
    return `Comando enviado${suffix}`;
  }

  _showToast(message) {
    const el = this.dom.commandToast;
    el.textContent = message;
    el.classList.remove('hidden');
    if (this.toastTimer) clearTimeout(this.toastTimer);
    this.toastTimer = setTimeout(() => {
      el.classList.add('hidden');
    }, 3200);
  }

  _updateGlobalAutopilotUI(enabled) {
    this.globalAutopilot = enabled;
    this.dom.toggleGlobalAutopilot.checked = enabled;
    this.dom.globalAutopilotStateText.textContent = enabled ? 'ACTIVO' : 'MANUAL';
    this.dom.globalAutopilotStateText.classList.toggle('off', !enabled);
  }

  /**
   * Procesa un ciclo completo de TelemetryPayload y actualiza barra superior, mapa 3D, chips, inspector y gráficos
   */
  _processTelemetryPayload(payload) {
    if (!payload || !Array.isArray(payload.nodes)) return;
    this.latestPayload = payload;

    // 1. Telemetría Climática y Metadatos del Sitio
    if (payload.site) {
      this.dom.siteName.textContent = payload.site.name || 'Valle Costero Agrícola - Huaral/Chancay';
      if (typeof payload.site.lat === 'number' && typeof payload.site.lon === 'number') {
        this.dom.siteCoords.textContent = `${payload.site.lat.toFixed(6)}°, ${payload.site.lon.toFixed(6)}°`;
      }
      if (typeof payload.site.ambient_temp_c === 'number') {
        this.dom.siteAmbientTemp.textContent = `${payload.site.ambient_temp_c.toFixed(1)} °C`;
      }
      if (typeof payload.site.solar_irradiance_w_m2 === 'number') {
        this.dom.siteSolarIrradiance.textContent = `${payload.site.solar_irradiance_w_m2.toFixed(0)} W/m²`;
      }
      if (typeof payload.site.evapotranspiration_mm_h === 'number') {
        this.dom.siteEt0.textContent = `${payload.site.evapotranspiration_mm_h.toFixed(2)} mm/h`;
      }
    }

    const dt = payload.sampling_interval_sec ?? 3.0;
    this.dom.cycleCounter.textContent = `#${payload.cycle_id ?? 0} · ${Number(dt).toFixed(1)}s`;

    if (payload.timestamp_utc) {
      const d = new Date(payload.timestamp_utc);
      if (!Number.isNaN(d.getTime())) {
        this.dom.lastTimestamp.textContent = d.toISOString().slice(11, 19);
      }
    }

    if (typeof payload.global_autopilot === 'boolean') {
      this._updateGlobalAutopilotUI(payload.global_autopilot);
    }

    // Actualizar estado de severidad en los botones rápidos N1..N5
    for (const node of payload.nodes) {
      this.nodeAutopilotMap[node.node_id] = Boolean(node.autopilot_enabled);
      const chip = this.dom.nodeChips.find((c) => c.dataset.node === node.node_id);
      if (chip) {
        const sev = node.anomaly?.severity || 'normal';
        const isAnom = Boolean(node.anomaly?.is_anomaly);
        chip.classList.toggle('has-warning', sev === 'warning' && !isAnom);
        chip.classList.toggle('has-critical', sev === 'critical' || isAnom);
      }
    }

    // 2. Actualizar escena WebGL 2 (IDW vertexColors + sondas 3D + ondas de riego)
    this.terrain3d.updateTelemetry(payload);

    // 3. Ingerir datos en series históricas Chart.js
    this.charts.ingestTelemetry(payload);

    // 4. Actualizar Panel Lateral del Nodo Seleccionado
    this._renderInspectorForSelectedNode();
  }

  _renderInspectorForSelectedNode() {
    if (!this.latestPayload || !Array.isArray(this.latestPayload.nodes)) return;
    const node =
      this.latestPayload.nodes.find((n) => n.node_id === this.selectedNodeId) ||
      this.latestPayload.nodes[0];
    if (!node) return;

    // 1. Encabezado del Nodo
    this.dom.selNodeId.textContent = node.node_id;
    this.dom.selNodeZone.textContent = node.zone_profile || '--';
    this.dom.selNodeName.textContent = node.name || node.node_id;

    const stress = Number(node.stress_index ?? 0);
    this.dom.selStressValue.textContent = stress.toFixed(2);
    if (stress >= 0.65) {
      this.dom.selStressValue.style.color = '#ef4444';
    } else if (stress >= 0.38) {
      this.dom.selStressValue.style.color = '#f59e0b';
    } else {
      this.dom.selStressValue.style.color = '#10b981';
    }

    if (node.coordinates) {
      this.dom.selNodeLatLon.textContent = `${node.coordinates.lat.toFixed(6)}, ${node.coordinates.lon.toFixed(6)}`;
      this.dom.selNodeElev.textContent = `${node.coordinates.elevation_m.toFixed(1)} m s.n.m.`;
      this.dom.selNodeXZ.textContent = `(${node.coordinates.x_norm.toFixed(2)}, ${node.coordinates.z_norm.toFixed(2)})`;
    }

    // 2. Diagnóstico de Anomalías IA
    const anom = node.anomaly || {};
    const anomType = anom.anomaly_type || 'none';
    this.dom.anomalyCard.classList.remove('state-hardware', 'state-stress');
    this.dom.anomalyTypeBadge.className = 'anomaly-badge';

    if (anomType === 'hardware_fault') {
      this.dom.anomalyCard.classList.add('state-hardware');
      this.dom.anomalyTypeBadge.classList.add('badge-hardware');
      this.dom.anomalyTypeBadge.textContent = 'Falla de Hardware / Sensor';
    } else if (anomType === 'soil_stress') {
      this.dom.anomalyCard.classList.add('state-stress');
      this.dom.anomalyTypeBadge.classList.add('badge-stress');
      this.dom.anomalyTypeBadge.textContent = 'Estrés Agronómico Real';
    } else {
      this.dom.anomalyTypeBadge.classList.add('badge-normal');
      this.dom.anomalyTypeBadge.textContent = 'Sin Anomalía';
    }

    this.dom.anomalyDescription.textContent =
      anom.description || 'Operación nominal del nodo y suelo en equilibrio.';
    this.dom.anomalySeverityText.textContent = String(anom.severity || 'normal').toUpperCase();
    this.dom.anomalyScoreText.textContent = Number(anom.score ?? 0).toFixed(2);
    this.dom.anomalyZScoreText.textContent = `${Number(anom.z_score_max ?? 0).toFixed(2)}σ`;
    this.dom.anomalyTriggeredVars.textContent =
      Array.isArray(anom.triggered_variables) && anom.triggered_variables.length > 0
        ? anom.triggered_variables.join(', ')
        : 'Ninguna';

    // 3. Tabla Comparativa Crudo vs. Filtro de Kalman 1D
    const raw = node.raw || {};
    const kal = node.kalman || {};
    this.dom.kalmanComparisonBody.innerHTML = KALMAN_TABLE_ROWS.map((r) => {
      const rv = Number(raw[r.key] ?? 0);
      const kv = Number(kal[r.key] ?? 0);
      const delta = rv - kv;
      const sign = delta >= 0 ? '+' : '';
      const isHighDelta = Math.abs(delta) >= r.warnDelta;
      return `
        <tr>
          <td>${r.label} ${r.unit ? `<span style="color:#667d9a">(${r.unit})</span>` : ''}</td>
          <td>${rv.toFixed(r.dec)}</td>
          <td class="kalman-col">${kv.toFixed(r.dec)}</td>
          <td class="${isHighDelta ? 'delta-high' : 'delta-low'}">${sign}${delta.toFixed(r.dec)}</td>
        </tr>
      `;
    }).join('');

    // 4. Agente RL (Q-Learning Tabular en CPU)
    const rl = node.rl_agent || {};
    const recAct = rl.recommended_action ?? 0;
    const appAct = rl.applied_action ?? 0;
    const src = rl.control_source || 'autopilot_rl';

    this.dom.rlControlSourceBadge.textContent = src;
    this.dom.rlControlSourceBadge.classList.toggle('manual', src !== 'autopilot_rl');
    this.dom.rlRecommendedLabel.textContent = `${recAct} · ${rl.recommended_label || ACTION_LABELS[recAct]}`;
    this.dom.rlAppliedLabel.textContent = `${appAct} · ${rl.applied_label || ACTION_LABELS[appAct]}`;
    this.dom.rlStateKey.textContent = rl.state_key || '---';
    this.dom.rlConfidence.textContent = `${(Number(rl.confidence ?? 0) * 100).toFixed(1)}%`;

    const qVals = Array.isArray(rl.q_values) && rl.q_values.length === 3 ? rl.q_values : [0, 0, 0];
    const qMin = Math.min(...qVals, -1.0);
    const qMax = Math.max(...qVals, 1.0);
    const qSpan = Math.max(0.001, qMax - qMin);
    const bestIdx = qVals.indexOf(Math.max(...qVals));

    const valEls = [this.dom.qVal0, this.dom.qVal1, this.dom.qVal2];
    const fillEls = [this.dom.qFill0, this.dom.qFill1, this.dom.qFill2];

    for (let i = 0; i < 3; i++) {
      const q = Number(qVals[i] ?? 0);
      valEls[i].textContent = q >= 0 ? `+${q.toFixed(2)}` : q.toFixed(2);
      const pct = Math.max(6, Math.min(100, ((q - qMin) / qSpan) * 100));
      fillEls[i].style.width = `${pct.toFixed(1)}%`;
      fillEls[i].classList.toggle('negative', q < 0);
      this.dom.qBarItems[i].classList.toggle('best-q', i === bestIdx);
    }

    // 5. Proyección +30 Minutos (Actual Kalman → +30m)
    const fc = node.forecast_30m || {};
    const fmtTrend = (curr, next, dec, unit = '') => {
      if (typeof curr !== 'number' || typeof next !== 'number') return '--';
      const diff = next - curr;
      const arrow = Math.abs(diff) < 0.02 ? '→' : diff > 0 ? '↑' : '↓';
      return `${curr.toFixed(dec)} ${arrow} ${next.toFixed(dec)}${unit}`;
    };

    this.dom.fcMoisture.textContent = fmtTrend(kal.moisture_pct, fc.moisture_pct, 1, '%');
    this.dom.fcEc.textContent = fmtTrend(kal.ec_ds_m, fc.ec_ds_m, 2, ' dS/m');
    this.dom.fcTemp.textContent = fmtTrend(kal.temperature_c, fc.temperature_c, 1, '°C');
    this.dom.fcPh.textContent = fmtTrend(kal.ph, fc.ph, 2, '');
    this.dom.fcSalinity.textContent = fmtTrend(kal.salinity_ppt, fc.salinity_ppt, 2, ' ppt');
    this.dom.fcStress.textContent = fmtTrend(node.stress_index, fc.stress_index, 2, '');

    // 6. Estado de Controles del Nodo Seleccionado
    this.dom.toggleNodeAutopilot.checked = Boolean(node.autopilot_enabled);
    this.dom.irrigButtons.forEach((btn, idx) => {
      btn.classList.toggle('active-applied', idx === appAct);
    });
  }
}

window.addEventListener('DOMContentLoaded', () => {
  window.soilTwinApp = new DigitalTwinApp();
});
