use std::collections::BTreeMap;
use serde::{Deserialize, Serialize};

/// Payload maestro emitido por `/data-engine` cada 3.0 segundos hacia `POST /api/telemetry`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetryPayload {
    pub schema_version: String,
    pub timestamp_utc: String,
    pub cycle_id: u64,
    pub sampling_interval_sec: f64,
    pub site: SiteTelemetry,
    pub global_autopilot: bool,
    pub nodes: Vec<NodeTelemetry>,
}

/// Condiciones ambientales instantáneas y ubicación geográfica central del valle costero.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SiteTelemetry {
    pub name: String,
    pub lat: f64,
    pub lon: f64,
    pub ambient_temp_c: f64,
    pub solar_irradiance_w_m2: f64,
    pub evapotranspiration_mm_h: f64,
}

/// Estado ciberfísico integral de un nodo IoT (`N1`..`N5`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeTelemetry {
    pub node_id: String,
    pub name: String,
    pub zone_profile: String,
    pub coordinates: NodeCoordinates,
    pub autopilot_enabled: bool,
    pub raw: SensorReadings,
    pub kalman: SensorReadings,
    pub stress_index: f64,
    pub anomaly: AnomalyReport,
    pub rl_agent: RlAgentReport,
    pub forecast_30m: Forecast30m,
}

/// Coordenadas geográficas reales y coordenadas normalizadas `[-1.0, 1.0]` para la malla 3D.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeCoordinates {
    pub lat: f64,
    pub lon: f64,
    pub x_norm: f64,
    pub z_norm: f64,
    pub elevation_m: f64,
}

/// Vector de 8 variables fisicoquímicas del suelo (compartido por lecturas `raw` y `kalman`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SensorReadings {
    pub temperature_c: f64,
    pub moisture_pct: f64,
    pub ec_ds_m: f64,
    pub ph: f64,
    pub salinity_ppt: f64,
    pub nitrogen_mg_kg: f64,
    pub phosphorus_mg_kg: f64,
    pub potassium_mg_kg: f64,
}

/// Diagnóstico del detector híbrido (`IsolationForest` + innovación Kalman + Z-Score).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnomalyReport {
    pub is_anomaly: bool,
    pub anomaly_type: String,
    pub severity: String,
    pub score: f64,
    pub z_score_max: f64,
    pub triggered_variables: Vec<String>,
    pub description: String,
}

/// Decisión y valores Q del agente Q-Learning tabular ejecutado en CPU.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RlAgentReport {
    pub recommended_action: u8,
    pub recommended_label: String,
    pub applied_action: u8,
    pub applied_label: String,
    pub control_source: String,
    pub state_key: String,
    pub q_values: Vec<f64>,
    pub confidence: f64,
}

/// Proyección determinista acoplada a +30 minutos desde el estado estimado por Kalman.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Forecast30m {
    pub horizon_minutes: u32,
    pub temperature_c: f64,
    pub moisture_pct: f64,
    pub ec_ds_m: f64,
    pub ph: f64,
    pub salinity_ppt: f64,
    pub stress_index: f64,
}

/// Solicitud entrante en `POST /api/control` para lazo cerrado o validación experimental.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControlCommandRequest {
    pub command_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub node_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub action: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fault_mode: Option<String>,
}

/// Comando encolado en memoria y drenado atómicamente por `/data-engine` al reportar telemetría.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingCommand {
    pub command_id: String,
    pub command_type: String,
    pub node_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub action: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fault_mode: Option<String>,
    pub issued_at_utc: String,
}

/// Respuesta de sincronización de control devuelta en `POST /api/telemetry`, `POST /api/control` y `GET /api/control`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControlSyncResponse {
    pub status: String,
    pub global_autopilot: bool,
    pub node_autopilot: BTreeMap<String, bool>,
    pub pending_commands: Vec<PendingCommand>,
}

/// Datos emitidos por WebSocket bajo el evento `"control_ack"`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControlAckData {
    pub global_autopilot: bool,
    pub node_autopilot: BTreeMap<String, bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_command: Option<ControlCommandRequest>,
}

/// Envoltura estándar de todos los eventos transmitidos por `ws://127.0.0.1:8080/ws`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WsEnvelope<T> {
    pub event: String,
    pub data: T,
}

/// Respuesta JSON de salud operativa en `GET /health`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    pub service: String,
}

/// Respuesta uniforme de error de validación HTTP (`400 Bad Request`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiErrorResponse {
    pub status: String,
    pub message: String,
}
