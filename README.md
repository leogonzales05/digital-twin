# Gemelo Digital Ciberfísico de Suelos Agrícolas (Arquitectura de Microservicios)
**Valle Costero de Huaral / Chancay, Perú — Coordenadas Centrales: `-11.503806, -77.300275` (~142 m s.n.m.)**

Prototipo funcional de tesis de ingeniería con **arquitectura de microservicios desacoplados** para el monitoreo espacial 3D, filtrado estocástico óptimo (Kalman 1D), diagnóstico híbrido de anomalías (`IsolationForest` + Z-Score adaptativo) y control autónomo de riego y lixiviación salina en lazo cerrado mediante Aprendizaje por Refuerzo (*Q-Learning* tabular).

---

## 1. Perfil de Particionamiento de Hardware (Windows · 16 GB RAM · NVIDIA RTX 3050 4 GB VRAM)

Para evitar contención de VRAM y *stuttering* gráfico en una GPU de 4 GB, los servicios aplican **aislamiento estricto de recursos**:

| Recurso de Hardware | Microservicio / Módulo | Configuración Técnica Aplicada |
| :--- | :--- | :--- |
| **CPU + RAM Sistema (16 GB)** | `/ai-service` (Python · `:8090`) | `CUDA_VISIBLE_DEVICES="-1"`, `DEVICE="cpu"`, `OMP_NUM_THREADS="1"`. Entrena `IsolationForest(n_jobs=1)` y tabla `Q-Learning` (`60 × 3`, 2,500 episodios) **una sola vez por arranque** (~178 ms) y atiende lotes HTTP/1.1 Keep-Alive en ~1–2 ms de inferencia pura. |
| **CPU + RAM Sistema (16 GB)** | `/data-engine` (Python · Cliente `Δt = 3.0 s`) | `CUDA_VISIBLE_DEVICES="-1"`, sin dependencias de ML (`numpy` + `requests`). Ejecuta simulación física acoplada de 5 nodos, 40 filtros de Kalman 1D, arbitraje de válvulas con prioridad manual y proyección `+30 min`. |
| **CPU + RAM Sistema (16 GB)** | `/backend` (Rust · `:8080`) | Servidor asíncrono nativo `axum 0.7` + `tokio` sin *Garbage Collector*, `Arc<RwLock<AppState>>` y difusión WebSocket `tokio::sync::broadcast` (cap. 256). |
| **GPU NVIDIA RTX 3050 (4 GB VRAM 100% dedicados)** | `/frontend` (Three.js WebGL 2 · `:5500`) | Contexto explícito `webgl2` (`antialias: true`, `powerPreference: "high-performance"`), `setPixelRatio(Math.min(devicePixelRatio, 2))`, malla `64×64` (`4,225` vértices) y `Float32Array` preasignados para `vertexColors` IDW. |

---

## 2. Arquitectura de Microservicios y Diagrama de Flujo

```text
                                     API HTTP/JSON Interna (Keep-Alive)
┌────────────────────────────────────┐  POST /internal/v1/evaluate-batch   ┌────────────────────────────────────┐
│     /data-engine (Python CPU)      │  (1 lote/ciclo: 5 nodos + cycle_id) │     /ai-service (Python CPU)       │
│ • Reloj cycle_id (Δt = 3.0 s)      ├────────────────────────────────────►│ • Puerto interno: 127.0.0.1:8090   │
│ • Física acoplada (5 nodos)        │                                     │ • Entrena 1 vez por arranque:      │
│ • 40 Filtros de Kalman 1D          │◄────────────────────────────────────┤   - IsolationForest (n_jobs=1)     │
│ • Valida response.cycle_id         │  200 OK: decisions[N1..N5]          │   - Ventanas Z-Score (maxlen=24)   │
│ • Prioridad Manual y Fallback IA   │  (anomaly + rl_recommendation)      │   - Q-Learning Tabular (60 × 3)    │
│ • Proyección física +30 min        │  [Si falla/vence: omite decisión    │ • GET /health                      │
└─────────┬────────────────▲─────────┘   automática y conserva manual]     └────────────────────────────────────┘
          │                │
          │ POST           │ 200 OK (ControlSyncResponse:
          │ /api/telemetry │ global_autopilot, node_autopilot,
          │ (cada 3.0 s)   │ pending_commands drenados atómicamente)
          ▼                │
┌─────────┴────────────────┴────────────────────────────────────────────────────────────────────────────────────┐
│                           /backend (Microservicio Público en Rust · Axum 0.7 · :8080)                         │
│ • Interfaz pública: POST /api/telemetry | POST /api/control | GET /api/control | GET /api/state | GET /health │
│ • Bus en tiempo real: GET /ws (tokio::sync::broadcast -> eventos "telemetry" y "control_ack")                 │
└──────────────────────────┬───────────────────────────────────────────────▲────────────────────────────────────┘
                           │ WebSocket ws://127.0.0.1:8080/ws              │ POST http://127.0.0.1:8080/api/control
                           ▼ (stream en vivo)                              │ (Riego manual, Autopiloto RL, Fallas)
┌──────────────────────────────────────────────────────────────────────────┴────────────────────────────────────┐
│                      /frontend (Dashboard Científico 3D · Three.js WebGL 2 + Chart.js · :5500)                │
│ • Malla topográfica 64×64 con interpolación espacial IDW en vertexColors y 5 sondas THREE.Raycaster           │
│ • Inspector Crudo vs. Kalman, valores Q, serie histórica, doble eje Humedad-EC y Modo Demo Local preservado   │
└───────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

### Propiedad de Estado (*State Ownership*) y Contratos
- **`/data-engine`** posee el reloj `cycle_id`, el estado físico verdadero de los 5 nodos, las covarianzas de los 40 filtros de Kalman y el estado de actuación de electroválvulas (`manual_overrides`).
- **`/ai-service`** posee exclusivamente el modelo `IsolationForest`, las ventanas móviles Z-score (`maxlen=24`) y la tabla `Q` (`60 × 3`). No conoce coordenadas, clima ni estado de válvulas: recibe únicamente `{cycle_id, nodes: [{node_id, raw, kalman, innovations_z}]}` y devuelve `{cycle_id, decisions: [{node_id, anomaly, rl_recommendation}]}`.
- **`/backend`** posee el último snapshot público `TelemetryPayload`, las banderas autoritativas `global_autopilot` / `node_autopilot`, la cola transaccional `pending_commands` y el bus WebSocket `/ws`.
- **`/frontend`** posee la escena WebGL 2, el historial visual de 30 ciclos y el simulador opcional de **Modo Demo Local**.

La especificación completa del contrato interno y público se encuentra en [`schema_contract.md`](./schema_contract.md) y [`telemetry_schema.json`](./telemetry_schema.json).

---

## 3. Puertos y Variables de Entorno

| Servicio | Puerto por Defecto | Variable de Entorno | Valor por Defecto | Descripción |
| :--- | :--- | :--- | :--- | :--- |
| `/ai-service` | `8090` | `AI_SERVICE_HOST` | `127.0.0.1` | Interfaz de red local para la API interna de IA/RL. |
| `/ai-service` | `8090` | `AI_SERVICE_PORT` | `8090` | Puerto TCP del microservicio de diagnóstico y política RL. |
| `/ai-service` | — | `AI_WINDOW_SIZE` | `24` | Tamaño de ventana móvil por nodo para Z-score adaptativo. |
| `/ai-service` | — | `AI_RL_EPISODES` | `2500` | Episodios de entrenamiento Q-Learning offline al iniciar. |
| `/ai-service` | — | `AI_RANDOM_SEED` | `42` | Semilla reproducible de entrenamiento al arranque. |
| `/data-engine` | Cliente | `AI_SERVICE_URL` | `http://127.0.0.1:8090` | URL base del microservicio `/ai-service`. |
| `/data-engine` | Cliente | `AI_SERVICE_TIMEOUT_SEC` | `0.75` | Tiempo máximo de espera por lote IA antes de omitir decisión automática. |
| `/data-engine` | Cliente | `BACKEND_URL` | `http://127.0.0.1:8080` | URL base del backend público en Rust. |
| `/backend` | `8080` | `RUST_LOG` | `soil_digital_twin_backend=info,tower_http=info` | Nivel de trazas estructuradas de Axum/Tokio. |
| `/frontend` | `5500` | — | `http://127.0.0.1:5500` | Servidor HTTP estático del dashboard 3D. |

---

## 4. Estructura del Repositorio

```text
digital-twin/
├── schema_contract.md            # Contrato público e interno (/internal/v1/evaluate-batch) y propiedad de estado
├── telemetry_schema.json         # Esquema JSON formal de endpoints públicos, internos y enumeraciones
├── README.md                     # Guía de arquitectura de microservicios y operación en Windows
├── ai-service/                   # Microservicio Python persistente de Anomalías y RL en CPU (:8090)
│   ├── requirements.txt          # numpy, scikit-learn (independiente de requests y del simulador)
│   ├── config.py                 # Lectura de variables de entorno, argumentos CLI y constantes de dominio
│   ├── models.py                 # IsolationForest + Z-Score + Q-Learning Tabular entrenados al arranque
│   └── main.py                   # Servidor HTTP/1.1 Keep-Alive multihilo (/internal/v1/evaluate-batch, /health)
├── data-engine/                  # Motor Físico, Filtros de Kalman 1D y Actuación en CPU (Δt = 3.0 s)
│   ├── requirements.txt          # numpy, requests (sin scikit-learn)
│   ├── physics_model.py          # Física acoplada Humedad ↔ EC, pH, Salinidad, NPK y proyección +30m
│   ├── kalman_filter.py          # Banco de 40 Filtros de Kalman 1D con compuerta ante fallas HW
│   ├── ai_client.py              # Cliente HTTP interno por lote con verificación estricta de cycle_id y fallback
│   └── main.py                   # Bucle cerrado de simulación, arbitraje manual/RL y envío de telemetría
├── backend/                      # Microservicio público en tiempo real en Rust (:8080)
│   ├── Cargo.toml                # axum 0.7, tokio, serde, tower-http
│   └── src/
│       ├── main.rs               # Endpoints REST (/api/telemetry, /api/control, /api/state) y WebSocket (/ws)
│       └── models.rs             # Modelos tipados Serde
└── frontend/                     # Dashboard científico 3D oscuro en Three.js WebGL 2 (:5500)
    ├── index.html                # UI científica, importmap Three.js y Chart.js CDN
    ├── styles.css                # Tema oscuro de instrumentación
    └── js/
        ├── terrain3d.js          # Escena WebGL 2, malla 64×64, IDW vertexColors y Raycaster
        ├── charts.js             # Series en vivo Crudo vs. Kalman y acoplamiento Humedad vs. EC
        └── app.js                # Cliente WebSocket, control REST y Modo Demo Local
```

---

## 5. Despliegue Nativo en Windows PowerShell

### Paso 0 — Preparación de entornos virtuales Python (una sola vez)

Cada microservicio Python cuenta con su propio `requirements.txt` independiente:

```powershell
# 1. Entorno virtual del microservicio IA/RL (/ai-service)
cd d:\ARCHIVOS\Projects\digital-twin\ai-service
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
deactivate

# 2. Entorno virtual del motor físico y Kalman (/data-engine)
cd d:\ARCHIVOS\Projects\digital-twin\data-engine
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
deactivate

cd d:\ARCHIVOS\Projects\digital-twin
```

*(Nota: si ya tenías creado `data-engine\.venv` con `numpy`, `scikit-learn` y `requests`, también puedes ejecutar `/ai-service` directamente con `..\data-engine\.venv\Scripts\python.exe main.py` sin descargar paquetes adicionales).*

---

### Opción A (Recomendada para Defensa de Tesis) — Cuatro Terminales PowerShell Visibles

#### Terminal 1 — Backend Público en Tiempo Real (`/backend` · `127.0.0.1:8080`)
```powershell
cd d:\ARCHIVOS\Projects\digital-twin\backend
cargo run --release
```

#### Terminal 2 — Microservicio Persistente de IA y Política RL (`/ai-service` · `127.0.0.1:8090`)
```powershell
cd d:\ARCHIVOS\Projects\digital-twin\ai-service
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:AI_SERVICE_HOST = "127.0.0.1"
$env:AI_SERVICE_PORT = "8090"
$py = if (Test-Path ".\.venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "..\data-engine\.venv\Scripts\python.exe" }
& $py main.py
```

#### Terminal 3 — Motor Físico, Filtros de Kalman y Actuación (`/data-engine` · ciclo `3.0 s`)
```powershell
cd d:\ARCHIVOS\Projects\digital-twin\data-engine
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:BACKEND_URL = "http://127.0.0.1:8080"
$env:AI_SERVICE_URL = "http://127.0.0.1:8090"
$env:AI_SERVICE_TIMEOUT_SEC = "0.75"
.\.venv\Scripts\python.exe main.py
```

#### Terminal 4 — Dashboard Científico 3D (`/frontend` · `127.0.0.1:5500`)
```powershell
cd d:\ARCHIVOS\Projects\digital-twin
python -m http.server 5500 --bind 127.0.0.1 --directory frontend
```

Abre en el navegador: **`http://127.0.0.1:5500`**

---

### Opción B — Lanzamiento Automático de los 4 Servicios en Paralelo (Un Solo Bloque PowerShell)

```powershell
cd d:\ARCHIVOS\Projects\digital-twin

# 1. Backend Público Rust (:8080)
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location 'd:\ARCHIVOS\Projects\digital-twin\backend'; cargo run --release"

# 2. Microservicio Persistente IA/RL en CPU (:8090)
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location 'd:\ARCHIVOS\Projects\digital-twin\ai-service'; `$env:CUDA_VISIBLE_DEVICES='-1'; `$env:AI_SERVICE_PORT='8090'; `$py = if (Test-Path '.\.venv\Scripts\python.exe') { '.\.venv\Scripts\python.exe' } else { '..\data-engine\.venv\Scripts\python.exe' }; & `$py main.py"

# 3. Motor Físico + Kalman en CPU (ciclo 3.0 s)
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location 'd:\ARCHIVOS\Projects\digital-twin\data-engine'; `$env:CUDA_VISIBLE_DEVICES='-1'; `$env:BACKEND_URL='http://127.0.0.1:8080'; `$env:AI_SERVICE_URL='http://127.0.0.1:8090'; `$env:AI_SERVICE_TIMEOUT_SEC='0.75'; .\.venv\Scripts\python.exe main.py"

# 4. Servidor Estático Frontend 3D (:5500)
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location 'd:\ARCHIVOS\Projects\digital-twin'; python -m http.server 5500 --bind 127.0.0.1 --directory frontend"

Start-Process "http://127.0.0.1:5500"
```

---

## 6. Protocolo de Verificación Funcional y Tolerancia a Fallos

1. **Verificar salud independiente de `/backend` y `/ai-service`:**
   ```powershell
   Invoke-RestMethod -Uri "http://127.0.0.1:8080/health" -Method Get
   Invoke-RestMethod -Uri "http://127.0.0.1:8090/health" -Method Get
   ```

2. **Riego Manual en `N5` (`action = 2` — Lavado Salino Profundo):**
   ```powershell
   Invoke-RestMethod -Uri "http://127.0.0.1:8080/api/control" -Method Post -ContentType "application/json" -Body '{"command_type":"manual_irrigation","node_id":"N5","action":2}'
   ```

3. **Diferenciación Falla de Hardware (`sensor_spike` en `N4`) vs. Estrés Real (`salinity_shock` en `N5`):**
   ```powershell
   Invoke-RestMethod -Uri "http://127.0.0.1:8080/api/control" -Method Post -ContentType "application/json" -Body '{"command_type":"inject_fault","node_id":"N4","fault_mode":"sensor_spike"}'
   Invoke-RestMethod -Uri "http://127.0.0.1:8080/api/control" -Method Post -ContentType "application/json" -Body '{"command_type":"inject_fault","node_id":"N5","fault_mode":"salinity_shock"}'
   ```

4. **Prueba de Resiliencia y Recuperación en Caliente de `/ai-service`:**
   - En la **Terminal 2 (`/ai-service`)**, presiona `Ctrl + C` para detener el servicio de IA durante la simulación.
   - Observa en la **Terminal 3 (`/data-engine`)** y en el visor 3D que la simulación física y el WebSocket continúan cada `3.0 s`, las nuevas decisiones automáticas se omiten (`control_source = "ai_unavailable_hold"`) registrando el motivo, y cualquier comando de **riego manual** sigue aplicándose con prioridad (`"manual_override"`).
   - Vuelve a ejecutar `& $py main.py` en la **Terminal 2**: `/ai-service` reentrena sus modelos en ~180 ms y en el siguiente ciclo `/data-engine` reanuda automáticamente `"autopilot_rl"` validando el `cycle_id` vigente.
