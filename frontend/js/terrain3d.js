import * as THREE from 'three';
import { OrbitControls } from 'OrbitControls';

const PLANE_SIZE = 40;
const HALF_SIZE = PLANE_SIZE / 2;
const SEGMENTS = 64;
const GRID_STRIDE = SEGMENTS + 1; // 65
const VERTEX_COUNT = GRID_STRIDE * GRID_STRIDE; // 4,225 vértices exactos
const PEDESTAL_BASE_Y = -4.6;

/**
 * Definición geoespacial base de los 5 nodos según schema_contract.md
 */
export const DEFAULT_NODES_META = [
  {
    node_id: 'N1',
    name: 'Nodo Norte - Cabecera de Riego',
    zone_profile: 'Franco-arenoso bien drenado',
    lat: -11.50315,
    lon: -77.30065,
    x_norm: -0.42,
    z_norm: -0.65,
    elevation_m: 145.4
  },
  {
    node_id: 'N2',
    name: 'Nodo Este - Terraza Media',
    zone_profile: 'Franco-limoso fértil',
    lat: -11.50352,
    lon: -77.29958,
    x_norm: 0.68,
    z_norm: -0.28,
    elevation_m: 143.8
  },
  {
    node_id: 'N3',
    name: 'Nodo Centro - Estación Matriz',
    zone_profile: 'Franco equilibrado',
    lat: -11.503806,
    lon: -77.300275,
    x_norm: 0.0,
    z_norm: 0.0,
    elevation_m: 142.2
  },
  {
    node_id: 'N4',
    name: 'Nodo Oeste - Ladera Seca',
    zone_profile: 'Arenoso de rápida infiltración',
    lat: -11.50408,
    lon: -77.30096,
    x_norm: -0.7,
    z_norm: 0.3,
    elevation_m: 144.1
  },
  {
    node_id: 'N5',
    name: 'Nodo Sur - Bajo Acumulación Salina',
    zone_profile: 'Franco-arcilloso propenso a sales',
    lat: -11.50449,
    lon: -77.30005,
    x_norm: 0.22,
    z_norm: 0.72,
    elevation_m: 139.6
  }
];

/**
 * Función topográfica compartida exacta de schema_contract.md
 * u = x_norm ∈ [-1, 1], v = z_norm ∈ [-1, 1]
 */
export function height3D(u, v) {
  return (
    -1.6 * v -
    0.55 * u +
    0.85 * Math.sin(2.1 * u) * Math.cos(1.8 * v) +
    0.45 * Math.cos(3.2 * u + 1.4 * v)
  );
}

/**
 * Configuraciones científicas de capas espaciales y escalas cromáticas continuas
 * Los colores RGB están normalizados en [0, 1] para interpolación directa sin GC.
 */
export const LAYER_CONFIGS = {
  moisture_pct: {
    key: 'moisture_pct',
    shortLabel: 'Humedad',
    title: 'Humedad Volumétrica del Suelo',
    unit: '% vol (Kalman IDW)',
    unitShort: '%',
    decimals: 1,
    min: 8.0,
    max: 42.0,
    formula: 'Interpolación espacial IDW (p=2.2) sobre 4,225 vértices · Relieve Huaral N→S',
    cssGradient: 'linear-gradient(90deg, #9a3412 0%, #eab308 28%, #10b981 56%, #06b6d4 80%, #1d4ed8 100%)',
    stops: [
      [0.0, 0.604, 0.204, 0.071],  // Seco ocre oscuro
      [0.28, 0.918, 0.702, 0.031], // Transición ámbar
      [0.56, 0.063, 0.725, 0.506], // Óptimo agronómico esmeralda
      [0.80, 0.024, 0.714, 0.831], // Húmedo cian
      [1.0, 0.114, 0.306, 0.847]   // Saturación hídrica azul profundo
    ],
    extractValue(node) {
      return node?.kalman?.moisture_pct ?? 25.0;
    }
  },
  ec_ds_m: {
    key: 'ec_ds_m',
    shortLabel: 'EC Salina',
    title: 'Conductividad Eléctrica del Extracto (EC)',
    unit: 'dS/m (Kalman IDW)',
    unitShort: 'dS/m',
    decimals: 2,
    min: 0.8,
    max: 6.0,
    formula: 'Umbral crítico salino > 4.0 dS/m · Acumulación topográfica hacia vaguada Sur (N5)',
    cssGradient: 'linear-gradient(90deg, #0d9488 0%, #22c55e 28%, #eab308 55%, #f97316 78%, #dc2626 92%, #c026d3 100%)',
    stops: [
      [0.0, 0.051, 0.580, 0.533],  // Baja salinidad teal
      [0.28, 0.133, 0.773, 0.369], // Normal verde
      [0.55, 0.918, 0.702, 0.031], // Moderada amarilla
      [0.78, 0.976, 0.451, 0.086], // Alta naranja
      [0.92, 0.863, 0.149, 0.149], // Crítica >4 dS/m rojo
      [1.0, 0.753, 0.149, 0.827]   // Hipersalina magenta
    ],
    extractValue(node) {
      return node?.kalman?.ec_ds_m ?? 2.2;
    }
  },
  ph: {
    key: 'ph',
    shortLabel: 'pH',
    title: 'Potencial de Hidrógeno Activo (pH)',
    unit: 'pH (Kalman IDW)',
    unitShort: '',
    decimals: 2,
    min: 5.2,
    max: 8.5,
    formula: 'Rango óptimo de asimilación radicular: 6.4 – 7.2 · Interpolación IDW',
    cssGradient: 'linear-gradient(90deg, #ea580c 0%, #eab308 26%, #10b981 52%, #38bdf8 78%, #8b5cf6 100%)',
    stops: [
      [0.0, 0.918, 0.345, 0.047],  // Ácido naranja
      [0.26, 0.918, 0.702, 0.031], // Ligeramente ácido
      [0.52, 0.063, 0.725, 0.506], // Neutro óptimo esmeralda
      [0.78, 0.220, 0.741, 0.973], // Ligeramente alcalino
      [1.0, 0.545, 0.361, 0.965]   // Alcalino violeta
    ],
    extractValue(node) {
      return node?.kalman?.ph ?? 6.8;
    }
  },
  npk_index: {
    key: 'npk_index',
    shortLabel: 'Índice NPK',
    title: 'Índice Ponderado de Macronutrientes NPK',
    unit: 'mg/kg pond. (Kalman)',
    unitShort: 'mg/kg',
    decimals: 1,
    min: 25.0,
    max: 95.0,
    formula: 'NPK_idx = 0.45·N + 0.35·P + 0.20·K (mg/kg) · Fertilidad disponible en rizosfera',
    cssGradient: 'linear-gradient(90deg, #7c2d12 0%, #d97706 30%, #84cc16 62%, #10b981 85%, #06b6d4 100%)',
    stops: [
      [0.0, 0.486, 0.176, 0.071],  // Deficiencia severa marrón
      [0.30, 0.851, 0.467, 0.024], // Bajo ámbar
      [0.62, 0.518, 0.800, 0.086], // Medio lima
      [0.85, 0.063, 0.725, 0.506], // Alto esmeralda
      [1.0, 0.024, 0.714, 0.831]   // Rico cian-verde
    ],
    extractValue(node) {
      const k = node?.kalman;
      if (!k) return 60.0;
      return 0.45 * k.nitrogen_mg_kg + 0.35 * k.phosphorus_mg_kg + 0.2 * k.potassium_mg_kg;
    }
  },
  temperature_c: {
    key: 'temperature_c',
    shortLabel: 'Temp. Suelo',
    title: 'Temperatura Subsuperficial del Suelo',
    unit: '°C (Kalman IDW)',
    unitShort: '°C',
    decimals: 1,
    min: 16.0,
    max: 34.0,
    formula: 'Balance radiativo acoplado a irradiancia solar y humedad superficial',
    cssGradient: 'linear-gradient(90deg, #2563eb 0%, #06b6d4 28%, #10b981 54%, #f59e0b 80%, #ef4444 100%)',
    stops: [
      [0.0, 0.145, 0.388, 0.922],  // Fresco azul
      [0.28, 0.024, 0.714, 0.831], // Templado cian
      [0.54, 0.063, 0.725, 0.506], // Nominal verde
      [0.80, 0.961, 0.620, 0.043], // Cálido ámbar
      [1.0, 0.937, 0.267, 0.267]   // Estrés térmico rojo
    ],
    extractValue(node) {
      return node?.kalman?.temperature_c ?? 23.5;
    }
  },
  stress_index: {
    key: 'stress_index',
    shortLabel: 'Estrés',
    title: 'Índice Integrado de Estrés Hídrico-Salino',
    unit: 'adimensional [0–1]',
    unitShort: '',
    decimals: 2,
    min: 0.0,
    max: 1.0,
    formula: 'Función de costo agronómico combinada (déficit hídrico + presión osmótica EC + T°)',
    cssGradient: 'linear-gradient(90deg, #059669 0%, #10b981 30%, #eab308 58%, #f97316 80%, #dc2626 100%)',
    stops: [
      [0.0, 0.020, 0.588, 0.412],  // Óptimo sin estrés
      [0.30, 0.063, 0.725, 0.506], // Bajo
      [0.58, 0.918, 0.702, 0.031], // Alerta preventiva
      [0.80, 0.976, 0.451, 0.086], // Estrés severo
      [1.0, 0.863, 0.149, 0.149]   // Crítico
    ],
    extractValue(node) {
      return node?.stress_index ?? 0.25;
    }
  }
};

/**
 * Escribe el color interpolado directamente en outBuffer[offset..offset+2] sin crear objetos
 */
function sampleStopsIntoBuffer(stops, normVal, outBuffer, offset) {
  const t = normVal < 0 ? 0 : normVal > 1 ? 1 : normVal;
  const lastIdx = stops.length - 1;

  for (let s = 0; s < lastIdx; s++) {
    const s0 = stops[s];
    const s1 = stops[s + 1];
    if (t >= s0[0] && t <= s1[0]) {
      const span = s1[0] - s0[0] || 1e-6;
      const localT = (t - s0[0]) / span;
      // Ligero realce gamma para iluminación PBR sin perder fidelidad cromática
      outBuffer[offset] = s0[1] + (s1[1] - s0[1]) * localT;
      outBuffer[offset + 1] = s0[2] + (s1[2] - s0[2]) * localT;
      outBuffer[offset + 2] = s0[3] + (s1[3] - s0[3]) * localT;
      return;
    }
  }

  const end = stops[lastIdx];
  outBuffer[offset] = end[1];
  outBuffer[offset + 1] = end[2];
  outBuffer[offset + 2] = end[3];
}

/**
 * Crea un sprite de texto nítido para puntos cardinales del bloque geológico
 */
function createCompassSprite(letter, subtext, colorHex) {
  const c = document.createElement('canvas');
  c.width = 160;
  c.height = 80;
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);

  ctx.fillStyle = 'rgba(8, 15, 28, 0.82)';
  ctx.strokeStyle = colorHex;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.roundRect(10, 10, 140, 60, 10);
  ctx.fill();
  ctx.stroke();

  ctx.font = '700 24px "JetBrains Mono", monospace';
  ctx.fillStyle = colorHex;
  ctx.textAlign = 'center';
  ctx.fillText(letter, 80, 40);

  ctx.font = '500 13px "Inter", sans-serif';
  ctx.fillStyle = '#97adc9';
  ctx.fillText(subtext, 80, 60);

  const tex = new THREE.CanvasTexture(c);
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(3.4, 1.7, 1);
  return sprite;
}

export class SoilTerrain3D {
  constructor({ canvas, labelsContainer, tooltipEl, onNodeSelect }) {
    this.canvas = canvas;
    this.labelsContainer = labelsContainer;
    this.tooltipEl = tooltipEl;
    this.onNodeSelect = onNodeSelect;

    this.activeLayer = 'moisture_pct';
    this.selectedNodeId = 'N1';
    this.hoveredNodeId = null;
    this.nodesTelemetry = new Map();

    // Buffers preasignados (Cero GC Churn por frame)
    this.vertexU = new Float32Array(VERTEX_COUNT);
    this.vertexV = new Float32Array(VERTEX_COUNT);
    this.currentColors = new Float32Array(VERTEX_COUNT * 3);
    this.targetColors = new Float32Array(VERTEX_COUNT * 3);
    this.idwWeights = new Float32Array(VERTEX_COUNT * 5);
    this.nodeScalarValues = new Float32Array(5);
    this.cachedNodeCoords = new Float32Array(10); // [u0,v0, u1,v1, ...]
    this.colorsConverged = false;

    // Vectores reutilizables para Raycaster, cámara y proyección 2D
    this.pointerNDC = new THREE.Vector2(-99, -99);
    this.pointerClient = { x: 0, y: 0, inside: false };
    this.projVec = new THREE.Vector3();
    this.desiredCameraTarget = new THREE.Vector3(0, -0.4, 0);
    this.isFocusingTarget = false;

    // Contadores FPS
    this.frameCount = 0;
    this.lastFpsCheck = performance.now();
    this.fpsEl = document.getElementById('fpsCounter');
    this.webglLabelEl = document.getElementById('webglVersionLabel');

    // Referencias DOM del Tooltip
    this.ttRefs = {
      id: document.getElementById('ttNodeId'),
      badge: document.getElementById('ttSeverityBadge'),
      name: document.getElementById('ttNodeName'),
      layerLabel: document.getElementById('ttLayerLabel'),
      layerVal: document.getElementById('ttLayerValue'),
      secondary: document.getElementById('ttSecondaryValue'),
      action: document.getElementById('ttActionLabel')
    };

    this._initRendererAndScene();
    this._buildTerrainAndGeologicalBlock();
    this._buildNodeStations();
    this._precomputeIDWWeights(DEFAULT_NODES_META);
    this._seedInitialColors();
    this._bindEvents();
    this.updateLegendDOM();

    this.clock = new THREE.Clock();
    this._animate = this._animate.bind(this);
    requestAnimationFrame(this._animate);
  }

  _initRendererAndScene() {
    // Contexto explícito WebGL 2 de alto rendimiento (RTX 3050 4GB VRAM)
    const gl2 = this.canvas.getContext('webgl2', {
      antialias: true,
      powerPreference: 'high-performance'
    });

    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      context: gl2 || undefined,
      antialias: true,
      powerPreference: 'high-performance'
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;

    if (this.webglLabelEl) {
      this.webglLabelEl.textContent = this.renderer.capabilities.isWebGL2
        ? 'WebGL 2.0 (GPU)'
        : 'WebGL 1.0';
    }

    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.FogExp2(0x060b13, 0.0085);

    const rect = this.canvas.parentElement.getBoundingClientRect();
    const width = Math.max(rect.width, 320);
    const height = Math.max(rect.height, 280);
    this.renderer.setSize(width, height, false);

    this.camera = new THREE.PerspectiveCamera(42, width / height, 0.5, 220);
    this.camera.position.set(25, 22, 31);

    this.controls = new OrbitControls(this.camera, this.canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.065;
    this.controls.maxPolarAngle = Math.PI * 0.475;
    this.controls.minDistance = 14;
    this.controls.maxDistance = 78;
    this.controls.target.set(0, -0.4, 0);

    // Iluminación científica balanceada para resaltar topografía y vertexColors
    const hemiLight = new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.92);
    this.scene.add(hemiLight);

    const sunLight = new THREE.DirectionalLight(0xfff7ed, 1.15);
    sunLight.position.set(-18, 32, -16);
    this.scene.add(sunLight);

    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.38);
    rimLight.position.set(24, 14, 24);
    this.scene.add(rimLight);

    // Grilla científica de referencia en la base del pedestal
    const baseGrid = new THREE.GridHelper(54, 27, 0x1e3a5f, 0x0f2138);
    baseGrid.position.y = PEDESTAL_BASE_Y - 0.04;
    this.scene.add(baseGrid);

    this.raycaster = new THREE.Raycaster();
  }

  _buildTerrainAndGeologicalBlock() {
    // 1. Malla principal exactamente 64×64 segmentos (4,225 vértices)
    this.terrainGeo = new THREE.PlaneGeometry(PLANE_SIZE, PLANE_SIZE, SEGMENTS, SEGMENTS);
    this.terrainGeo.rotateX(-Math.PI / 2);

    const posAttr = this.terrainGeo.attributes.position;
    for (let i = 0; i < VERTEX_COUNT; i++) {
      const x = posAttr.getX(i);
      const z = posAttr.getZ(i);
      const u = x / HALF_SIZE;
      const v = z / HALF_SIZE;
      this.vertexU[i] = u;
      this.vertexV[i] = v;
      posAttr.setY(i, height3D(u, v));
    }
    this.terrainGeo.computeVertexNormals();

    this.colorAttr = new THREE.BufferAttribute(this.currentColors, 3);
    this.colorAttr.setUsage(THREE.DynamicDrawUsage);
    this.terrainGeo.setAttribute('color', this.colorAttr);

    const terrainMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.76,
      metalness: 0.06,
      flatShading: false
    });

    this.terrainMesh = new THREE.Mesh(this.terrainGeo, terrainMat);
    this.scene.add(this.terrainMesh);

    // 2. Superposición de malla científica 64×64 sutil
    const wireMat = new THREE.MeshBasicMaterial({
      color: 0xdbeafe,
      wireframe: true,
      transparent: true,
      opacity: 0.085,
      depthWrite: false
    });
    this.wireframeMesh = new THREE.Mesh(this.terrainGeo, wireMat);
    this.wireframeMesh.position.y = 0.016;
    this.scene.add(this.wireframeMesh);

    // 3. Curvas de nivel topográficas discretas sobre la superficie
    this._buildContourLines(posAttr);

    // 4. Faldón / Pedestal Geológico Estratigráfico 3D
    this._buildGeologicalPedestal(posAttr);

    // 5. Puntos cardinales de orientación agronómica
    const northSprite = createCompassSprite('NORTE', 'Cabecera 145m', '#38bdf8');
    northSprite.position.set(0, height3D(0, -1) + 2.0, -HALF_SIZE - 2.2);
    this.scene.add(northSprite);

    const southSprite = createCompassSprite('SUR', 'Drenaje 139m', '#f59e0b');
    southSprite.position.set(0, height3D(0, 1) + 2.0, HALF_SIZE + 2.2);
    this.scene.add(southSprite);

    const eastSprite = createCompassSprite('ESTE', '+X (200m)', '#64748b');
    eastSprite.position.set(HALF_SIZE + 2.4, height3D(1, 0) + 1.8, 0);
    this.scene.add(eastSprite);

    const westSprite = createCompassSprite('OESTE', '-X (0m)', '#64748b');
    westSprite.position.set(-HALF_SIZE - 2.4, height3D(-1, 0) + 1.8, 0);
    this.scene.add(westSprite);
  }

  _buildContourLines(posAttr) {
    // Extrae segmentos de isolíneas de elevación mediante marching squares ligero una sola vez
    const levels = [-2.2, -1.6, -1.0, -0.4, 0.2, 0.8, 1.4, 2.0];
    const lineCoords = [];

    const getVertex = (row, col) => {
      const idx = row * GRID_STRIDE + col;
      return [posAttr.getX(idx), posAttr.getY(idx) + 0.028, posAttr.getZ(idx)];
    };

    const interpEdge = (pA, pB, level) => {
      const dy = pB[1] - pA[1];
      if (Math.abs(dy) < 1e-6) return null;
      const t = (level - pA[1]) / dy;
      if (t < 0 || t > 1) return null;
      return [
        pA[0] + (pB[0] - pA[0]) * t,
        level + 0.028,
        pA[2] + (pB[2] - pA[2]) * t
      ];
    };

    for (let lvlIdx = 0; lvlIdx < levels.length; lvlIdx++) {
      const lvl = levels[lvlIdx];
      for (let r = 0; r < SEGMENTS; r++) {
        for (let c = 0; c < SEGMENTS; c++) {
          const p0 = getVertex(r, c);
          const p1 = getVertex(r, c + 1);
          const p2 = getVertex(r + 1, c + 1);
          const p3 = getVertex(r + 1, c);

          const hits = [];
          const e0 = interpEdge(p0, p1, lvl);
          const e1 = interpEdge(p1, p2, lvl);
          const e2 = interpEdge(p2, p3, lvl);
          const e3 = interpEdge(p3, p0, lvl);
          if (e0) hits.push(e0);
          if (e1) hits.push(e1);
          if (e2) hits.push(e2);
          if (e3) hits.push(e3);

          if (hits.length >= 2) {
            lineCoords.push(
              hits[0][0], hits[0][1], hits[0][2],
              hits[1][0], hits[1][1], hits[1][2]
            );
          }
        }
      }
    }

    if (lineCoords.length > 0) {
      const contourGeo = new THREE.BufferGeometry();
      contourGeo.setAttribute('position', new THREE.Float32BufferAttribute(lineCoords, 3));
      const contourMat = new THREE.LineBasicMaterial({
        color: 0xf8fafc,
        transparent: true,
        opacity: 0.16
      });
      this.contourLines = new THREE.LineSegments(contourGeo, contourMat);
      this.scene.add(this.contourLines);
    }
  }

  _buildGeologicalPedestal(posAttr) {
    // Construye las 4 caras laterales estratificadas conectando el borde de 65 vértices a PEDESTAL_BASE_Y
    const positions = [];
    const colors = [];

    const topSoilColor = [0.22, 0.17, 0.13];
    const subSoilColor = [0.13, 0.11, 0.10];
    const bedRockColor = [0.07, 0.09, 0.13];

    const addQuadStrip = (indicesList, flipWinding) => {
      for (let k = 0; k < indicesList.length - 1; k++) {
        const i0 = indicesList[k];
        const i1 = indicesList[k + 1];

        const x0 = posAttr.getX(i0);
        const y0 = posAttr.getY(i0);
        const z0 = posAttr.getZ(i0);

        const x1 = posAttr.getX(i1);
        const y1 = posAttr.getY(i1);
        const z1 = posAttr.getZ(i1);

        const midY0 = y0 - (y0 - PEDESTAL_BASE_Y) * 0.42;
        const midY1 = y1 - (y1 - PEDESTAL_BASE_Y) * 0.42;

        const pushTri = (ax, ay, az, ac, bx, by, bz, bc, cx, cy, cz, cc) => {
          if (flipWinding) {
            positions.push(ax, ay, az, cx, cy, cz, bx, by, bz);
            colors.push(...ac, ...cc, ...bc);
          } else {
            positions.push(ax, ay, az, bx, by, bz, cx, cy, cz);
            colors.push(...ac, ...bc, ...cc);
          }
        };

        // Horizonte superior (Franco aluvial)
        pushTri(x0, y0, z0, topSoilColor, x1, y1, z1, topSoilColor, x0, midY0, z0, subSoilColor);
        pushTri(x1, y1, z1, topSoilColor, x1, midY1, z1, subSoilColor, x0, midY0, z0, subSoilColor);

        // Horizonte inferior (Grava costera matriz)
        pushTri(x0, midY0, z0, subSoilColor, x1, midY1, z1, subSoilColor, x0, PEDESTAL_BASE_Y, z0, bedRockColor);
        pushTri(x1, midY1, z1, subSoilColor, x1, PEDESTAL_BASE_Y, z1, bedRockColor, x0, PEDESTAL_BASE_Y, z0, bedRockColor);
      }
    };

    const northEdge = [];
    const southEdge = [];
    const westEdge = [];
    const eastEdge = [];

    for (let c = 0; c < GRID_STRIDE; c++) {
      northEdge.push(c); // fila 0 (z = -20)
      southEdge.push(SEGMENTS * GRID_STRIDE + c); // fila 64 (z = +20)
    }
    for (let r = 0; r < GRID_STRIDE; r++) {
      westEdge.push(r * GRID_STRIDE); // col 0 (x = -20)
      eastEdge.push(r * GRID_STRIDE + SEGMENTS); // col 64 (x = +20)
    }

    addQuadStrip(southEdge, false);
    addQuadStrip(northEdge, true);
    addQuadStrip(eastEdge, true);
    addQuadStrip(westEdge, false);

    const skirtGeo = new THREE.BufferGeometry();
    skirtGeo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    skirtGeo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    skirtGeo.computeVertexNormals();

    const skirtMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.9,
      metalness: 0.08,
      side: THREE.DoubleSide
    });
    this.skirtMesh = new THREE.Mesh(skirtGeo, skirtMat);
    this.scene.add(this.skirtMesh);

    // Placa inferior de laboratorio
    const slabGeo = new THREE.BoxGeometry(PLANE_SIZE + 0.35, 0.32, PLANE_SIZE + 0.35);
    const slabMat = new THREE.MeshStandardMaterial({
      color: 0x0b1526,
      roughness: 0.5,
      metalness: 0.4
    });
    const slabMesh = new THREE.Mesh(slabGeo, slabMat);
    slabMesh.position.y = PEDESTAL_BASE_Y - 0.16;
    this.scene.add(slabMesh);

    // Borde perimetral luminoso sutil en la base del bloque
    const edgeFrameGeo = new THREE.EdgesGeometry(slabGeo);
    const edgeFrameMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.35
    });
    const edgeFrame = new THREE.LineSegments(edgeFrameGeo, edgeFrameMat);
    edgeFrame.position.copy(slabMesh.position);
    this.scene.add(edgeFrame);
  }

  _buildNodeStations() {
    this.nodeVisuals = new Map();
    this.hitMeshes = [];

    // Geometrías compartidas entre las 5 estaciones para mínimo consumo de VRAM
    const collarGeo = new THREE.CylinderGeometry(0.62, 0.78, 0.22, 20);
    const mastGeo = new THREE.CylinderGeometry(0.08, 0.11, 2.35, 12);
    const headGeo = new THREE.CylinderGeometry(0.28, 0.24, 0.42, 16);
    const solarGeo = new THREE.BoxGeometry(0.85, 0.05, 0.58);
    const beaconGeo = new THREE.SphereGeometry(0.22, 16, 16);
    const haloGeo = new THREE.RingGeometry(0.82, 1.18, 32);
    haloGeo.rotateX(-Math.PI / 2);

    const selectRingGeo = new THREE.RingGeometry(1.36, 1.56, 36);
    selectRingGeo.rotateX(-Math.PI / 2);

    const waveRingGeo = new THREE.RingGeometry(0.65, 0.86, 36);
    waveRingGeo.rotateX(-Math.PI / 2);

    const waterFluxGeo = new THREE.CylinderGeometry(0.55, 1.25, 2.1, 24, 1, true);
    const hitGeo = new THREE.CylinderGeometry(1.5, 1.5, 4.4, 12);

    const metalMat = new THREE.MeshStandardMaterial({
      color: 0xcbd5e1,
      roughness: 0.35,
      metalness: 0.72
    });
    const darkHousingMat = new THREE.MeshStandardMaterial({
      color: 0x0f172a,
      roughness: 0.45,
      metalness: 0.55
    });
    const solarMat = new THREE.MeshStandardMaterial({
      color: 0x1d4ed8,
      emissive: 0x0b2559,
      roughness: 0.25,
      metalness: 0.65
    });
    const hitMat = new THREE.MeshBasicMaterial({ visible: false });

    for (const meta of DEFAULT_NODES_META) {
      const group = new THREE.Group();
      const worldX = meta.x_norm * HALF_SIZE;
      const worldZ = meta.z_norm * HALF_SIZE;
      const worldY = height3D(meta.x_norm, meta.z_norm);
      group.position.set(worldX, worldY, worldZ);

      const collar = new THREE.Mesh(collarGeo, darkHousingMat);
      collar.position.y = 0.1;
      group.add(collar);

      const mast = new THREE.Mesh(mastGeo, metalMat);
      mast.position.y = 1.25;
      group.add(mast);

      const solarPanel = new THREE.Mesh(solarGeo, solarMat);
      solarPanel.position.set(0, 1.75, -0.25);
      solarPanel.rotation.x = -0.42;
      group.add(solarPanel);

      const sensorHead = new THREE.Mesh(headGeo, darkHousingMat);
      sensorHead.position.y = 2.45;
      group.add(sensorHead);

      const beaconMat = new THREE.MeshStandardMaterial({
        color: 0x10b981,
        emissive: 0x10b981,
        emissiveIntensity: 1.2,
        roughness: 0.2
      });
      const beacon = new THREE.Mesh(beaconGeo, beaconMat);
      beacon.position.y = 2.82;
      group.add(beacon);

      const haloMat = new THREE.MeshBasicMaterial({
        color: 0x10b981,
        transparent: true,
        opacity: 0.55,
        side: THREE.DoubleSide,
        depthWrite: false
      });
      const halo = new THREE.Mesh(haloGeo, haloMat);
      halo.position.y = 0.12;
      group.add(halo);

      const selectMat = new THREE.MeshBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.9,
        side: THREE.DoubleSide,
        depthWrite: false
      });
      const selectRing = new THREE.Mesh(selectRingGeo, selectMat);
      selectRing.position.y = 0.16;
      selectRing.visible = meta.node_id === this.selectedNodeId;
      group.add(selectRing);

      // Ondas concéntricas de riego activo (3 anillos animados por nodo)
      const irrigationWaves = [];
      for (let w = 0; w < 3; w++) {
        const wMat = new THREE.MeshBasicMaterial({
          color: 0x38bdf8,
          transparent: true,
          opacity: 0,
          side: THREE.DoubleSide,
          depthWrite: false
        });
        const wMesh = new THREE.Mesh(waveRingGeo, wMat);
        wMesh.position.y = 0.15;
        wMesh.visible = false;
        group.add(wMesh);
        irrigationWaves.push({ mesh: wMesh, mat: wMat, phaseOffset: w / 3 });
      }

      // Columna traslúcida de flujo hídrico / lavado salino
      const fluxMat = new THREE.MeshBasicMaterial({
        color: 0x00e5ff,
        transparent: true,
        opacity: 0,
        side: THREE.DoubleSide,
        depthWrite: false
      });
      const fluxCone = new THREE.Mesh(waterFluxGeo, fluxMat);
      fluxCone.position.y = 1.05;
      fluxCone.visible = false;
      group.add(fluxCone);

      // Cilindro invisible para Raycaster preciso
      const hitMesh = new THREE.Mesh(hitGeo, hitMat);
      hitMesh.position.y = 1.7;
      hitMesh.userData.nodeId = meta.node_id;
      group.add(hitMesh);
      this.hitMeshes.push(hitMesh);

      this.scene.add(group);

      // Etiqueta 2D proyectada
      const labelEl = document.createElement('div');
      labelEl.className = 'node-label-3d';
      if (meta.node_id === this.selectedNodeId) labelEl.classList.add('selected');
      labelEl.innerHTML = `<span class="nid">${meta.node_id}</span> <span class="nval">--</span><span class="irrig-tag"></span>`;
      this.labelsContainer.appendChild(labelEl);

      this.nodeVisuals.set(meta.node_id, {
        meta,
        group,
        beaconMat,
        haloMat,
        halo,
        selectRing,
        irrigationWaves,
        fluxCone,
        fluxMat,
        labelEl,
        labelValSpan: labelEl.querySelector('.nval'),
        labelIrrigSpan: labelEl.querySelector('.irrig-tag'),
        severity: 'normal',
        anomalyType: 'none',
        appliedAction: 0
      });
    }
  }

  _precomputeIDWWeights(nodesList) {
    // Precalcula los pesos normalizados Inverse Distance Weighting (p = 2.2) sobre los 4,225 vértices
    const power = 2.2;
    const eps = 0.0004;

    for (let k = 0; k < 5; k++) {
      const n = nodesList[k];
      const u = n.coordinates ? n.coordinates.x_norm : n.x_norm;
      const v = n.coordinates ? n.coordinates.z_norm : n.z_norm;
      this.cachedNodeCoords[k * 2] = u;
      this.cachedNodeCoords[k * 2 + 1] = v;
    }

    for (let i = 0; i < VERTEX_COUNT; i++) {
      const vu = this.vertexU[i];
      const vv = this.vertexV[i];
      let weightSum = 0;
      const baseOffset = i * 5;

      for (let k = 0; k < 5; k++) {
        const du = vu - this.cachedNodeCoords[k * 2];
        const dv = vv - this.cachedNodeCoords[k * 2 + 1];
        const distSq = du * du + dv * dv + eps;
        const w = 1.0 / Math.pow(distSq, power * 0.5);
        this.idwWeights[baseOffset + k] = w;
        weightSum += w;
      }

      const invSum = 1.0 / weightSum;
      for (let k = 0; k < 5; k++) {
        this.idwWeights[baseOffset + k] *= invSum;
      }
    }
  }

  _seedInitialColors() {
    // Colores base iniciales coherentes antes del primer paquete WebSocket
    const defaultMoist = [27.0, 24.5, 26.0, 18.5, 31.5];
    const cfg = LAYER_CONFIGS[this.activeLayer];
    const span = cfg.max - cfg.min;

    for (let i = 0; i < VERTEX_COUNT; i++) {
      const base = i * 5;
      let interp = 0;
      for (let k = 0; k < 5; k++) {
        interp += this.idwWeights[base + k] * defaultMoist[k];
      }
      const norm = (interp - cfg.min) / span;
      sampleStopsIntoBuffer(cfg.stops, norm, this.currentColors, i * 3);
      sampleStopsIntoBuffer(cfg.stops, norm, this.targetColors, i * 3);
    }
    this.colorAttr.needsUpdate = true;
    this.colorsConverged = true;
  }

  _recomputeTargetVertexColors() {
    if (this.nodesTelemetry.size === 0) return;

    const cfg = LAYER_CONFIGS[this.activeLayer] || LAYER_CONFIGS.moisture_pct;
    const orderedIds = ['N1', 'N2', 'N3', 'N4', 'N5'];
    let coordsChanged = false;

    for (let k = 0; k < 5; k++) {
      const node = this.nodesTelemetry.get(orderedIds[k]);
      this.nodeScalarValues[k] = node ? cfg.extractValue(node) : (cfg.min + cfg.max) * 0.5;
      if (node && node.coordinates) {
        if (
          Math.abs(node.coordinates.x_norm - this.cachedNodeCoords[k * 2]) > 1e-4 ||
          Math.abs(node.coordinates.z_norm - this.cachedNodeCoords[k * 2 + 1]) > 1e-4
        ) {
          coordsChanged = true;
        }
      }
    }

    if (coordsChanged) {
      const list = orderedIds.map((id, idx) => this.nodesTelemetry.get(id) || DEFAULT_NODES_META[idx]);
      this._precomputeIDWWeights(list);
    }

    const min = cfg.min;
    const invSpan = 1.0 / (cfg.max - cfg.min || 1);
    const stops = cfg.stops;

    for (let i = 0; i < VERTEX_COUNT; i++) {
      const wBase = i * 5;
      const val =
        this.idwWeights[wBase] * this.nodeScalarValues[0] +
        this.idwWeights[wBase + 1] * this.nodeScalarValues[1] +
        this.idwWeights[wBase + 2] * this.nodeScalarValues[2] +
        this.idwWeights[wBase + 3] * this.nodeScalarValues[3] +
        this.idwWeights[wBase + 4] * this.nodeScalarValues[4];

      const norm = (val - min) * invSpan;
      sampleStopsIntoBuffer(stops, norm, this.targetColors, i * 3);
    }

    this.colorsConverged = false;
    this._refreshNodeOverlayLabels();
  }

  _refreshNodeOverlayLabels() {
    const cfg = LAYER_CONFIGS[this.activeLayer] || LAYER_CONFIGS.moisture_pct;
    for (const [nodeId, vis] of this.nodeVisuals.entries()) {
      const node = this.nodesTelemetry.get(nodeId);
      if (!node) continue;

      const val = cfg.extractValue(node);
      const unitStr = cfg.unitShort ? ` ${cfg.unitShort}` : '';
      vis.labelValSpan.textContent = `${val.toFixed(cfg.decimals)}${unitStr}`;

      const act = node.rl_agent?.applied_action ?? 0;
      if (act === 1) {
        vis.labelIrrigSpan.textContent = '💧R1';
      } else if (act === 2) {
        vis.labelIrrigSpan.textContent = '🌊R2';
      } else {
        vis.labelIrrigSpan.textContent = '';
      }
    }
  }

  /**
   * Actualiza los 5 nodos y la superficie IDW con un nuevo TelemetryPayload
   */
  updateTelemetry(payload) {
    if (!payload || !Array.isArray(payload.nodes)) return;

    for (const node of payload.nodes) {
      this.nodesTelemetry.set(node.node_id, node);
      const vis = this.nodeVisuals.get(node.node_id);
      if (!vis) continue;

      // Posición exacta sobre la malla si cambiara
      if (node.coordinates) {
        const wx = node.coordinates.x_norm * HALF_SIZE;
        const wz = node.coordinates.z_norm * HALF_SIZE;
        const wy = height3D(node.coordinates.x_norm, node.coordinates.z_norm);
        vis.group.position.set(wx, wy, wz);
      }

      const severity = node.anomaly?.severity || 'normal';
      const anomalyType = node.anomaly?.anomaly_type || 'none';
      const isAnomaly = Boolean(node.anomaly?.is_anomaly);
      const appliedAction = node.rl_agent?.applied_action ?? 0;

      vis.severity = severity;
      vis.anomalyType = anomalyType;
      vis.appliedAction = appliedAction;

      // Color del halo y baliza según estado
      let statusHex = 0x10b981; // Esmeralda nominal
      if (anomalyType === 'hardware_fault') {
        statusHex = 0xe879f9; // Magenta falla de sensor
      } else if (severity === 'critical' || isAnomaly) {
        statusHex = 0xef4444; // Carmesí crítico
      } else if (severity === 'warning') {
        statusHex = 0xf59e0b; // Ámbar preventivo
      }

      vis.beaconMat.color.setHex(statusHex);
      vis.beaconMat.emissive.setHex(statusHex);
      vis.haloMat.color.setHex(statusHex);

      vis.labelEl.classList.toggle('status-warning', severity === 'warning');
      vis.labelEl.classList.toggle('status-critical', severity === 'critical' || isAnomaly);

      // Configurar visibilidad de efectos de riego activo
      const isIrrigating = appliedAction === 1 || appliedAction === 2;
      const waterHex = appliedAction === 2 ? 0x00e5ff : 0x38bdf8;
      vis.fluxCone.visible = isIrrigating;
      vis.fluxMat.color.setHex(waterHex);
      for (const w of vis.irrigationWaves) {
        w.mesh.visible = isIrrigating;
        w.mat.color.setHex(waterHex);
      }
    }

    this._recomputeTargetVertexColors();
    if (this.hoveredNodeId && this.pointerClient.inside) {
      this._populateTooltip(this.hoveredNodeId);
    }
  }

  setActiveLayer(layerKey) {
    if (!LAYER_CONFIGS[layerKey]) return;
    this.activeLayer = layerKey;
    this.updateLegendDOM();
    this._recomputeTargetVertexColors();
    if (this.hoveredNodeId && this.pointerClient.inside) {
      this._populateTooltip(this.hoveredNodeId);
    }
  }

  updateLegendDOM() {
    const cfg = LAYER_CONFIGS[this.activeLayer];
    const titleEl = document.getElementById('legendTitle');
    const unitEl = document.getElementById('legendUnit');
    const barEl = document.getElementById('legendGradientBar');
    const ticksEl = document.getElementById('legendTicks');
    const formulaEl = document.getElementById('legendFormula');

    if (titleEl) titleEl.textContent = cfg.title;
    if (unitEl) unitEl.textContent = cfg.unit;
    if (barEl) barEl.style.background = cfg.cssGradient;
    if (formulaEl) formulaEl.textContent = cfg.formula;

    if (ticksEl) {
      const spans = ticksEl.querySelectorAll('span');
      const step = (cfg.max - cfg.min) / 4;
      spans.forEach((sp, idx) => {
        const v = cfg.min + step * idx;
        sp.textContent = v.toFixed(cfg.decimals);
      });
    }
  }

  setSelectedNode(nodeId, smoothFocus = false) {
    if (!this.nodeVisuals.has(nodeId)) return;
    this.selectedNodeId = nodeId;

    for (const [id, vis] of this.nodeVisuals.entries()) {
      const isSel = id === nodeId;
      vis.selectRing.visible = isSel;
      vis.labelEl.classList.toggle('selected', isSel);
    }

    if (smoothFocus) {
      const vis = this.nodeVisuals.get(nodeId);
      // Desplaza suavemente el foco orbital ligeramente hacia el nodo sin perder contexto de parcela
      this.desiredCameraTarget.set(
        vis.group.position.x * 0.45,
        vis.group.position.y * 0.35,
        vis.group.position.z * 0.45
      );
      this.isFocusingTarget = true;
    }
  }

  toggleWireframe() {
    this.wireframeMesh.visible = !this.wireframeMesh.visible;
    return this.wireframeMesh.visible;
  }

  resetCamera() {
    this.desiredCameraTarget.set(0, -0.4, 0);
    this.camera.position.set(25, 22, 31);
    this.controls.target.set(0, -0.4, 0);
    this.isFocusingTarget = false;
    this.controls.update();
  }

  _bindEvents() {
    const updatePointer = (ev) => {
      const rect = this.canvas.getBoundingClientRect();
      this.pointerNDC.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      this.pointerNDC.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
      this.pointerClient.x = ev.clientX - rect.left;
      this.pointerClient.y = ev.clientY - rect.top;
      this.pointerClient.inside = true;
    };

    this.canvas.addEventListener('pointermove', (ev) => {
      updatePointer(ev);
      this._performRaycastHover();
    });

    this.canvas.addEventListener('pointerleave', () => {
      this.pointerClient.inside = false;
      this.hoveredNodeId = null;
      this.canvas.style.cursor = 'grab';
      this.tooltipEl.classList.add('hidden');
    });

    // Distinguir clic limpio de arrastre orbital
    let downX = 0;
    let downY = 0;
    this.canvas.addEventListener('pointerdown', (ev) => {
      downX = ev.clientX;
      downY = ev.clientY;
      this.isFocusingTarget = false;
    });

    this.canvas.addEventListener('pointerup', (ev) => {
      const dist = Math.hypot(ev.clientX - downX, ev.clientY - downY);
      if (dist > 6) return;
      updatePointer(ev);
      this.raycaster.setFromCamera(this.pointerNDC, this.camera);
      const hits = this.raycaster.intersectObjects(this.hitMeshes, false);
      if (hits.length > 0) {
        const clickedId = hits[0].object.userData.nodeId;
        if (clickedId) {
          this.setSelectedNode(clickedId, true);
          if (typeof this.onNodeSelect === 'function') {
            this.onNodeSelect(clickedId);
          }
        }
      }
    });

    const resizeObserver = new ResizeObserver(() => this._handleResize());
    resizeObserver.observe(this.canvas.parentElement);
    window.addEventListener('resize', () => this._handleResize());
  }

  _performRaycastHover() {
    this.raycaster.setFromCamera(this.pointerNDC, this.camera);
    const hits = this.raycaster.intersectObjects(this.hitMeshes, false);

    if (hits.length > 0) {
      const nodeId = hits[0].object.userData.nodeId;
      this.hoveredNodeId = nodeId;
      this.canvas.style.cursor = 'pointer';
      this._populateTooltip(nodeId);
      this._positionTooltip();
      this.tooltipEl.classList.remove('hidden');
    } else {
      this.hoveredNodeId = null;
      this.canvas.style.cursor = 'grab';
      this.tooltipEl.classList.add('hidden');
    }
  }

  _populateTooltip(nodeId) {
    const vis = this.nodeVisuals.get(nodeId);
    const node = this.nodesTelemetry.get(nodeId);
    const cfg = LAYER_CONFIGS[this.activeLayer];

    this.ttRefs.id.textContent = nodeId;
    this.ttRefs.name.textContent = node?.name || vis?.meta?.name || nodeId;

    const sev = node?.anomaly?.severity || 'normal';
    const anomType = node?.anomaly?.anomaly_type || 'none';
    this.ttRefs.badge.className = 'tt-status';
    if (sev === 'critical' || anomType !== 'none') {
      this.ttRefs.badge.classList.add('critical');
      this.ttRefs.badge.textContent = anomType === 'hardware_fault' ? 'FALLA HW' : 'CRÍTICO';
    } else if (sev === 'warning') {
      this.ttRefs.badge.classList.add('warning');
      this.ttRefs.badge.textContent = 'ALERTA';
    } else {
      this.ttRefs.badge.textContent = 'NOMINAL';
    }

    this.ttRefs.layerLabel.textContent = `${cfg.shortLabel} (Kalman):`;
    if (node) {
      const val = cfg.extractValue(node);
      const u = cfg.unitShort ? ` ${cfg.unitShort}` : '';
      this.ttRefs.layerVal.textContent = `${val.toFixed(cfg.decimals)}${u}`;
      this.ttRefs.secondary.textContent = `${node.kalman.ec_ds_m.toFixed(2)} dS/m · S=${node.stress_index.toFixed(2)}`;
      this.ttRefs.action.textContent = `${node.rl_agent.applied_action}: ${node.rl_agent.applied_label}`;
    } else {
      this.ttRefs.layerVal.textContent = 'Sin datos';
      this.ttRefs.secondary.textContent = '--';
      this.ttRefs.action.textContent = 'Esperando WS';
    }
  }

  _positionTooltip() {
    const pad = 16;
    const parentW = this.canvas.clientWidth;
    const parentH = this.canvas.clientHeight;
    let left = this.pointerClient.x + pad;
    let top = this.pointerClient.y + pad;

    if (left + 235 > parentW) left = this.pointerClient.x - 230;
    if (top + 130 > parentH) top = this.pointerClient.y - 125;

    this.tooltipEl.style.left = `${Math.max(8, left)}px`;
    this.tooltipEl.style.top = `${Math.max(8, top)}px`;
  }

  _handleResize() {
    const parent = this.canvas.parentElement;
    if (!parent) return;
    const width = Math.max(parent.clientWidth, 200);
    const height = Math.max(parent.clientHeight, 200);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(width, height, false);
  }

  _animate() {
    requestAnimationFrame(this._animate);

    const dt = Math.min(this.clock.getDelta(), 0.1);
    const elapsed = this.clock.elapsedTime;

    // 1. Interpolación temporal suave de vertexColors en GPU sin asignaciones de memoria
    if (!this.colorsConverged) {
      const lerpAlpha = Math.min(1.0, dt * 5.5);
      let maxDelta = 0;
      const len = VERTEX_COUNT * 3;
      for (let i = 0; i < len; i++) {
        const diff = this.targetColors[i] - this.currentColors[i];
        const absDiff = diff < 0 ? -diff : diff;
        if (absDiff > maxDelta) maxDelta = absDiff;
        this.currentColors[i] += diff * lerpAlpha;
      }
      this.colorAttr.needsUpdate = true;
      if (maxDelta < 0.0015) {
        this.colorsConverged = true;
      }
    }

    // 2. Transición suave de foco orbital al seleccionar un nodo
    if (this.isFocusingTarget) {
      this.controls.target.lerp(this.desiredCameraTarget, Math.min(1, dt * 4.5));
      if (this.controls.target.distanceToSquared(this.desiredCameraTarget) < 0.002) {
        this.isFocusingTarget = false;
      }
    }

    this.controls.update();

    // 3. Animación de sondas IoT, alertas, ondas de riego activo y etiquetas 2D proyectadas
    const width = this.canvas.clientWidth;
    const height = this.canvas.clientHeight;

    for (const [nodeId, vis] of this.nodeVisuals.entries()) {
      // Pulso de alerta o estado en el halo basal
      if (vis.anomalyType === 'hardware_fault') {
        const strobe = 0.45 + 0.5 * Math.abs(Math.sin(elapsed * 8.0));
        vis.beaconMat.emissiveIntensity = 1.0 + strobe * 1.4;
        vis.haloMat.opacity = 0.35 + strobe * 0.55;
      } else if (vis.severity === 'critical') {
        const pulse = 0.5 + 0.5 * Math.sin(elapsed * 5.0);
        vis.beaconMat.emissiveIntensity = 1.1 + pulse * 1.1;
        vis.haloMat.opacity = 0.4 + pulse * 0.45;
      } else {
        const calm = 0.5 + 0.5 * Math.sin(elapsed * 2.2);
        vis.beaconMat.emissiveIntensity = 0.85 + calm * 0.45;
        vis.haloMat.opacity = 0.35 + calm * 0.2;
      }

      // Anillo selector del nodo activo
      if (nodeId === this.selectedNodeId) {
        const sScale = 1.0 + 0.06 * Math.sin(elapsed * 3.6);
        vis.selectRing.scale.set(sScale, sScale, 1);
      }

      // Ondas concéntricas de riego activo (acción 1: ligero, acción 2: lavado salino profundo)
      if (vis.appliedAction === 1 || vis.appliedAction === 2) {
        const speed = vis.appliedAction === 2 ? 1.15 : 0.65;
        const maxRadiusScale = vis.appliedAction === 2 ? 3.3 : 2.2;

        for (let w = 0; w < vis.irrigationWaves.length; w++) {
          const wave = vis.irrigationWaves[w];
          const phase = (elapsed * speed + wave.phaseOffset) % 1.0;
          const rScale = 0.8 + phase * maxRadiusScale;
          wave.mesh.scale.set(rScale, rScale, 1);
          wave.mat.opacity = (1.0 - phase) * (vis.appliedAction === 2 ? 0.78 : 0.52);
        }

        vis.fluxMat.opacity =
          (vis.appliedAction === 2 ? 0.24 : 0.13) + 0.06 * Math.sin(elapsed * 6.0);
      }

      // Proyección de coordenada 3D de la cima de la estación a etiqueta 2D
      this.projVec.copy(vis.group.position);
      this.projVec.y += 3.35;
      this.projVec.project(this.camera);

      if (this.projVec.z > 1.0) {
        vis.labelEl.style.display = 'none';
      } else {
        vis.labelEl.style.display = 'block';
        const sx = (this.projVec.x * 0.5 + 0.5) * width;
        const sy = (-this.projVec.y * 0.5 + 0.5) * height;
        vis.labelEl.style.transform = `translate3d(${sx.toFixed(1)}px, ${sy.toFixed(1)}px, 0) translate(-50%, -100%)`;
      }
    }

    this.renderer.render(this.scene, this.camera);

    // 4. Medidor de FPS cada 600 ms
    this.frameCount++;
    const now = performance.now();
    if (now - this.lastFpsCheck >= 600) {
      const fps = Math.round((this.frameCount * 1000) / (now - this.lastFpsCheck));
      if (this.fpsEl) this.fpsEl.textContent = String(fps);
      this.frameCount = 0;
      this.lastFpsCheck = now;
    }
  }
}
