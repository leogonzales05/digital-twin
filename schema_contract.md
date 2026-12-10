# Contrato de Arquitectura de Microservicios e Interfaces JSON Estrictas (`schema_contract.md`)

**Proyecto:** Gemelo Digital Ciberfísico de Suelos Agrícolas — Valle Costero de Huaral/Chancay, Perú  
**Ubicación Geográfica Central:** Latitud `-11.503806`, Longitud `-77.300275` (Altitud base ~142 m s.n.m.)

Este documento constituye la fuente única de verdad (*Single Source of Truth*) para los **cuatro componentes independientes** de la arquitectura de microservicios:
1. `/data-engine` (Python 3.9+ en CPU — Simulación Física Acoplada, Banco de 40 Filtros de Kalman 1D, Arbitraje de Actuación y Proyección Física +30 min).
2. `/ai-service` (Microservicio Python Persistente en CPU — Diagnóstico Híbrido `IsolationForest` + Z-Score Adaptativo y Política Autónoma `Q-Learning` Tabular, entrenados una sola vez al arranque).
3. `/backend` (Microservicio Público en Tiempo Real en Rust — `axum` v0.7+, `tokio`, `serde`, `tower-http` CORS y `tokio::sync::broadcast`).
4. `/frontend` (Cliente Visual 3D en HTML5 + Vanilla JS ES Modules + Three.js WebGL 2 + Chart.js CDN, con Modo Demo Local preservado).

---

## 1. Topología de Red, Puertos y Variables de Entorno

| Servicio | Directorio | Host / Puerto por Defecto | Rol y Visibilidad | Variables de Entorno |
| :--- | :--- | :--- | :--- | :--- |
| **Microservicio IA / RL** | `/ai-service` | `127.0.0.1:8090` | API HTTP/JSON **interna** persistente (`device="cpu"`) | `AI_SERVICE_HOST` (`127.0.0.1`), `AI_SERVICE_PORT` (`8090`), `AI_WINDOW_SIZE` (`24`), `AI_RL_EPISODES` (`2500`), `AI_RANDOM_SEED` (`42`), `CUDA_VISIBLE_DEVICES` (`-1`) |
| **Motor Físico + Kalman** | `/data-engine` | Cliente HTTP saliente (`Δt = 3.0 s`) | Orquestador de planta física (`device="cpu"`): consume `/ai-service` y publica a `/backend` | `AI_SERVICE_URL` (`http://127.0.0.1:8090`), `AI_SERVICE_TIMEOUT_SEC` (`0.75`), `BACKEND_URL` (`http://127.0.0.1:8080`), `CUDA_VISIBLE_DEVICES` (`-1`) |
| **Backend Tiempo Real** | `/backend` | `127.0.0.1:8080` (`0.0.0.0:8080`) | Interfaz **pública** REST + WebSocket (`ws://127.0.0.1:8080/ws`) | `RUST_LOG` (`soil_digital_twin_backend=info,tower_http=info`) |
| **Frontend Científico 3D** | `/frontend` | `127.0.0.1:5500` | Dashboard WebGL 2 estático (`http://127.0.0.1:5500`) | — |

---

## 2. Matriz de Propiedad de Estado (*State Ownership*) y Datos en Tránsito

Cada servicio es dueño exclusivo de su propio estado en memoria (sin memoria compartida ni acoplamiento de archivos):

| Dominio / Estado | Servicio Propietario | Ciclo de Vida | ¿Cruza alguna API? |
| :--- | :--- | :--- | :--- |
| **Reloj de ciclo (`cycle_id`) y clima del sitio (`site`)** | `/data-engine` | Incrementa cada `3.0 s` | `cycle_id` cruza a `/ai-service` (para correlación estricta) y a `/backend`; `site` solo cruza a `/backend`. |
| **Estado físico verdadero de los 5 nodos (`NodePhysicalState`, masa salina, fallas activas)** | `/data-engine` | Continuo en memoria por ciclo | **Nunca sale** en crudo interno; solo se exponen las lecturas simuladas de sensor `raw` y la proyección `forecast_30m`. |
| **Covarianzas y estados de los 40 Filtros de Kalman 1D (`x_est`, `p_cov`)** | `/data-engine` | Continuo en memoria por ciclo | `kalman` cruza a `/ai-service` y `/backend`; `innovations_z` cruza **únicamente** a `/ai-service`; `p_cov` nunca sale de `/data-engine`. |
| **Modelo `IsolationForest`, escaladores nominales y ventanas móviles Z-score (`history[node][var]`)** | `/ai-service` | `IsolationForest` se entrena **1 vez al arranque**; la ventana móvil (`maxlen=24`) evoluciona por petición | El modelo y la ventana nunca salen; solo cruza el dictamen `anomaly` hacia `/data-engine`. |
| **Tabla `Q` de Reinforcement Learning (`60 × 3`)** | `/ai-service` | Se entrena **1 vez al arranque** (2,500 episodios CPU) y permanece inmutable (`epsilon=0.0`) | Solo cruza `rl_recommendation` (`recommended_action`, `recommended_label`, `state_key`, `q_values`, `confidence`) hacia `/data-engine`. |
| **Arbitraje de válvulas aplicadas (`applied_action`, `manual_overrides` de 3 ciclos)** | `/data-engine` | Evaluado en cada ciclo con prioridad de control manual sobre RL | El resultado consolidado `rl_agent` (`recommended_*` + `applied_*` + `control_source`) cruza hacia `/backend`. |
| **Configuración autoritativa `global_autopilot`, `node_autopilot` y cola `pending_commands`** | `/backend` (Rust) | Persistente en `Arc<RwLock<AppState>>`; `pending_commands` se drena atómicamente en `POST /api/telemetry` | Cruza desde `/frontend` vía `POST /api/control` hacia `/backend`, y desde `/backend` hacia `/data-engine` en `ControlSyncResponse`. |
| **Snapshot público `latest_telemetry` y bus WebSocket** | `/backend` (Rust) | Sobrescrito cada ciclo y difundido por `tokio::sync::broadcast` | Cruza hacia `/frontend` vía `GET /ws` y `GET /api/state`. |
| **Buffers GPU WebGL 2 (`Float32Array` IDW) e historial de 30 puntos Chart.js** | `/frontend` | En memoria del navegador | Nunca sale del cliente. |

---

## 3. Definición Geoespacial de los 5 Nodos IoT

El terreno simulado cubre una parcela agrícola costera de **200 m × 200 m** centrada en `(-11.503806, -77.300275)`.  
Las coordenadas normalizadas `x_norm` y `z_norm` pertenecen al rango `[-1.0, 1.0]` y mapean directamente al plano 3D de Three.js (64×64 segmentos; si el plano mide `W × D` unidades 3D, `posX = x_norm * (W / 2)` y `posZ = z_norm * (D / 2)`).

| `node_id` | `name` | `zone_profile` | `lat` | `lon` | `x_norm` | `z_norm` | `elevation_m` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `"N1"` | `"Nodo Norte - Cabecera de Riego"` | Franco-arenoso bien drenado | `-11.503150` | `-77.300650` | `-0.42` | `-0.65` | `145.4` |
| `"N2"` | `"Nodo Este - Terraza Media"` | Franco-limoso fértil | `-11.503520` | `-77.299580` | `0.68` | `-0.28` | `143.8` |
| `"N3"` | `"Nodo Centro - Estación Matriz"` | Franco equilibrado | `-11.503806` | `-77.300275` | `0.00` | `0.00` | `142.2` |
| `"N4"` | `"Nodo Oeste - Ladera Seca"` | Arenoso de rápida infiltración | `-11.504080` | `-77.300960` | `-0.70` | `0.30` | `144.1` |
| `"N5"` | `"Nodo Sur - Bajo Acumulación Salina"` | Franco-arcilloso propenso a sales | `-11.504490` | `-77.300050` | `0.22` | `0.72` | `139.6` |

### Función Topográfica Compartida (Altura Normalizada de Malla)
```text
height_3d(u, v) = -1.6 * v - 0.55 * u + 0.85 * sin(2.1 * u) * cos(1.8 * v) + 0.45 * cos(3.2 * u + 1.4 * v)
```

---

## 4. Contrato HTTP/JSON Interno (`/data-engine` ↔ `/ai-service`)

### 4.1 `POST /internal/v1/evaluate-batch`
- **Emisor:** `/data-engine` una vez por ciclo (`Δt = 3.0 s`), enviando **los 5 nodos en una sola solicitud**.
- **Principio de minimización de datos:** Solo viajan `cycle_id` y, por cada nodo, `node_id`, `raw`, `kalman` e `innovations_z` (los únicos vectores requeridos por `HybridAnomalyDetector` y `TabularSoilRLAgent`). No viajan coordenadas, nombres de perfil, clima del sitio, proyecciones `+30m` ni estado de válvulas/autopiloto.
- **Timeout y Tolerancia a Fallos en `/data-engine`:**
  - Configurado mediante `AI_SERVICE_URL` (por defecto `http://127.0.0.1:8090`) y `AI_SERVICE_TIMEOUT_SEC` (por defecto `0.75` s).
  - Antes de aplicar cualquier recomendación, `/data-engine` comprueba estrictamente que `response.cycle_id == request.cycle_id` y que estén presentes las decisiones válidas de los 5 nodos. Si `response.cycle_id != request.cycle_id`, la respuesta se **descarta por vencida/desfasada** (`stale_cycle_mismatch`).
  - Si `/ai-service` está caído, excede `AI_SERVICE_TIMEOUT_SEC`, devuelve error HTTP o un `cycle_id` distinto, `/data-engine` **continúa simulando física + Kalman y publicando telemetría a `/backend`**, conserva intacto el control manual (`manual_override` / `manual_hold`), **omite la nueva decisión automática de ese ciclo** (`applied_action = 0`, `control_source = "ai_unavailable_hold"`) y registra el motivo exacto. Al recuperarse `/ai-service`, reanuda automáticamente `"autopilot_rl"` con los datos del ciclo vigente.

#### Request Body (`AiBatchEvaluationRequest`):
```json
{
  "schema_version": "1.0.0",
  "cycle_id": 42,
  "timestamp_utc": "2026-12-07T17:30:00.120Z",
  "nodes": [
    {
      "node_id": "N1",
      "raw": {
        "temperature_c": 23.84,
        "moisture_pct": 26.12,
        "ec_ds_m": 2.48,
        "ph": 6.82,
        "salinity_ppt": 1.59,
        "nitrogen_mg_kg": 44.2,
        "phosphorus_mg_kg": 21.7,
        "potassium_mg_kg": 168.5
      },
      "kalman": {
        "temperature_c": 23.61,
        "moisture_pct": 26.85,
        "ec_ds_m": 2.41,
        "ph": 6.79,
        "salinity_ppt": 1.54,
        "nitrogen_mg_kg": 44.8,
        "phosphorus_mg_kg": 21.9,
        "potassium_mg_kg": 169.1
      },
      "innovations_z": {
        "temperature_c": 0.412,
        "moisture_pct": -0.318,
        "ec_ds_m": 0.285,
        "ph": 0.14,
        "salinity_ppt": 0.221,
        "nitrogen_mg_kg": -0.195,
        "phosphorus_mg_kg": -0.112,
        "potassium_mg_kg": -0.088
      }
    }
  ]
}
```

#### Response Body (`200 OK` — `AiBatchEvaluationResponse`):
```json
{
  "schema_version": "1.0.0",
  "service": "soil-digital-twin-ai-service",
  "cycle_id": 42,
  "evaluated_at_utc": "2026-12-07T17:30:00.123Z",
  "inference_time_ms": 1.38,
  "decisions": [
    {
      "node_id": "N1",
      "anomaly": {
        "is_anomaly": false,
        "anomaly_type": "none",
        "severity": "normal",
        "score": 0.08,
        "z_score_max": 0.94,
        "triggered_variables": [],
        "description": "Operación nominal del nodo y suelo en equilibrio."
      },
      "rl_recommendation": {
        "recommended_action": 0,
        "recommended_label": "Mantener",
        "state_key": "M_OPT|EC_MOD|T_MOD",
        "q_values": [1.84, 0.62, -0.45],
        "confidence": 0.82
      }
    }
  ]
}
```

### 4.2 `GET /health` (en `/ai-service`)
Devuelve el estado operativo, dispositivo (`"cpu"`), latencia de entrenamiento inicial y contador de lotes evaluados:
```json
{
  "status": "healthy",
  "service": "soil-digital-twin-ai-service",
  "device": "cpu",
  "models_ready": true,
  "startup_ms": 179.5,
  "batches_evaluated": 42
}
```

---

## 5. Endpoints Públicos del Backend (`/backend` en Rust)

*(Preservados al 100% sin cambios disruptivos para compatibilidad total con `/frontend` y clientes externos).*

### 5.1 `POST /api/telemetry`
- **Emisor:** `/data-engine` cada 3 segundos.
- **Acción en Backend:**
  1. Valida y deserializa `TelemetryPayload`.
  2. Actualiza el último snapshot en `Arc<RwLock<AppState>>`.
  3. Difunde `WsEnvelope` con `"event": "telemetry"` por `tokio::sync::broadcast`.
  4. Drena atómicamente `pending_commands` y responde `200 OK` con `ControlSyncResponse`.

#### Request Body (`TelemetryPayload`):
```json
{
  "schema_version": "1.0.0",
  "timestamp_utc": "2026-12-03T15:15:00.123Z",
  "cycle_id": 42,
  "sampling_interval_sec": 3.0,
  "site": {
    "name": "Valle Costero Agrícola - Huaral/Chancay",
    "lat": -11.503806,
    "lon": -77.300275,
    "ambient_temp_c": 24.6,
    "solar_irradiance_w_m2": 685.0,
    "evapotranspiration_mm_h": 0.42
  },
  "global_autopilot": true,
  "nodes": [
    {
      "node_id": "N1",
      "name": "Nodo Norte - Cabecera de Riego",
      "zone_profile": "Franco-arenoso bien drenado",
      "coordinates": {
        "lat": -11.503150,
        "lon": -77.300650,
        "x_norm": -0.42,
        "z_norm": -0.65,
        "elevation_m": 145.4
      },
      "autopilot_enabled": true,
      "raw": {
        "temperature_c": 23.84,
        "moisture_pct": 26.12,
        "ec_ds_m": 2.48,
        "ph": 6.82,
        "salinity_ppt": 1.59,
        "nitrogen_mg_kg": 44.2,
        "phosphorus_mg_kg": 21.7,
        "potassium_mg_kg": 168.5
      },
      "kalman": {
        "temperature_c": 23.61,
        "moisture_pct": 26.85,
        "ec_ds_m": 2.41,
        "ph": 6.79,
        "salinity_ppt": 1.54,
        "nitrogen_mg_kg": 44.8,
        "phosphorus_mg_kg": 21.9,
        "potassium_mg_kg": 169.1
      },
      "stress_index": 0.28,
      "anomaly": {
        "is_anomaly": false,
        "anomaly_type": "none",
        "severity": "normal",
        "score": 0.08,
        "z_score_max": 0.94,
        "triggered_variables": [],
        "description": "Operación nominal del nodo y suelo en equilibrio."
      },
      "rl_agent": {
        "recommended_action": 0,
        "recommended_label": "Mantener",
        "applied_action": 0,
        "applied_label": "Mantener",
        "control_source": "autopilot_rl",
        "state_key": "M_OPT|EC_MOD|T_MOD",
        "q_values": [1.84, 0.62, -0.45],
        "confidence": 0.82
      },
      "forecast_30m": {
        "horizon_minutes": 30,
        "temperature_c": 23.95,
        "moisture_pct": 25.40,
        "ec_ds_m": 2.55,
        "ph": 6.78,
        "salinity_ppt": 1.63,
        "stress_index": 0.33
      }
    }
  ]
}
```

#### Response Body de `POST /api/telemetry` (`ControlSyncResponse`):
```json
{
  "status": "ok",
  "global_autopilot": true,
  "node_autopilot": {
    "N1": true,
    "N2": true,
    "N3": true,
    "N4": true,
    "N5": true
  },
  "pending_commands": [
    {
      "command_id": "cmd-1733238900120-1",
      "command_type": "manual_irrigation",
      "node_id": "N5",
      "action": 2,
      "issued_at_utc": "2026-12-03T15:15:01.000Z"
    }
  ]
}
```

### 5.2 `POST /api/control`
Soporta los cuatro comandos de control:
- `"manual_irrigation"`: `{"command_type": "manual_irrigation", "node_id": "N5", "action": 2}` (`action ∈ {0, 1, 2}`)
- `"set_global_autopilot"`: `{"command_type": "set_global_autopilot", "enabled": false}`
- `"set_node_autopilot"`: `{"command_type": "set_node_autopilot", "node_id": "N3", "enabled": true}`
- `"inject_fault"`: `{"command_type": "inject_fault", "node_id": "N4", "fault_mode": "sensor_spike"}` (`fault_mode ∈ {"sensor_spike", "salinity_shock", "clear"}`)

### 5.3 `GET /api/control`, `GET /api/state`, `GET /health` y `GET /ws`
- `GET /api/control`: Estado actual de control sin drenar `pending_commands`.
- `GET /api/state`: Último `TelemetryPayload` enriquecido con `status`, `global_autopilot` y `node_autopilot` (o `"waiting_for_telemetry"`).
- `GET /health`: `{"status": "healthy", "service": "soil-digital-twin-backend"}`.
- `GET /ws`: Canal WebSocket en tiempo real con mensajes `WsEnvelope` (`"telemetry"` y `"control_ack"`).

---

## 6. Enumeraciones y Reglas Estrictas de Dominio

1. **Códigos de Acción RL / Control (`action`, `recommended_action`, `applied_action`):**
   - `0` → `"Mantener"`
   - `1` → `"Riego ligero"`
   - `2` → `"Riego profundo de lavado salino"`
2. **Tipos de Anomalía (`anomaly.anomaly_type`):**
   - `"none"` | `"hardware_fault"` | `"soil_stress"`
3. **Severidad (`anomaly.severity`):**
   - `"normal"` | `"warning"` | `"critical"`
4. **Fuente de Control (`rl_agent.control_source`):**
   - `"autopilot_rl"` → Decisión vigente aplicada desde `/ai-service` con `cycle_id` verificado.
   - `"manual_override"` → Comando manual activo (prioridad máxima, conservado incluso si `/ai-service` está caído).
   - `"manual_hold"` → Piloto automático desactivado manual/globalmente (`applied_action = 0`).
   - `"ai_unavailable_hold"` → Piloto automático activo pero `/ai-service` no disponible, fuera de tiempo o con `cycle_id` vencido; se omite la nueva decisión automática del ciclo manteniendo válvula segura en `0`.
5. **Restricción de Hardware (`CPU-Only` en `/data-engine` y `/ai-service`):**
   - Ejecución estricta en CPU (`CUDA_VISIBLE_DEVICES="-1"`, `device="cpu"`, `n_jobs=1`), reservando los 4 GB de VRAM de la NVIDIA RTX 3050 exclusivamente para el renderizado WebGL 2 en `/frontend`.
