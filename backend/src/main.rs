mod models;

use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    extract::{
        ws::{Message, WebSocket},
        State, WebSocketUpgrade,
    },
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Value};
use tokio::{
    net::TcpListener,
    sync::{broadcast, RwLock},
};
use tower_http::{cors::CorsLayer, trace::TraceLayer};
use tracing_subscriber::EnvFilter;

use crate::models::{
    ApiErrorResponse, ControlAckData, ControlCommandRequest, ControlSyncResponse, HealthResponse,
    PendingCommand, TelemetryPayload, WsEnvelope,
};

const NODE_IDS: [&str; 5] = ["N1", "N2", "N3", "N4", "N5"];
const BROADCAST_CAPACITY: usize = 256;

static COMMAND_SEQ: AtomicU64 = AtomicU64::new(1);

/// Estado mutable protegido por `RwLock` en memoria para cierre de lazo ciberfísico.
#[derive(Debug)]
struct AppState {
    latest_telemetry: Option<TelemetryPayload>,
    global_autopilot: bool,
    node_autopilot: BTreeMap<String, bool>,
    pending_commands: Vec<PendingCommand>,
}

impl AppState {
    fn new() -> Self {
        let mut node_autopilot = BTreeMap::new();
        for id in NODE_IDS {
            node_autopilot.insert(id.to_string(), true);
        }

        Self {
            latest_telemetry: None,
            global_autopilot: true,
            node_autopilot,
            pending_commands: Vec::new(),
        }
    }
}

/// Contexto compartido inyectado en todos los handlers de Axum.
#[derive(Clone)]
struct SharedAppContext {
    state: Arc<RwLock<AppState>>,
    tx: broadcast::Sender<String>,
}

#[tokio::main]
async fn main() {
    let env_filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("soil_digital_twin_backend=info,tower_http=info"));

    tracing_subscriber::fmt()
        .with_env_filter(env_filter)
        .with_target(false)
        .init();

    let (tx, _rx) = broadcast::channel::<String>(BROADCAST_CAPACITY);
    let context = SharedAppContext {
        state: Arc::new(RwLock::new(AppState::new())),
        tx,
    };

    let app = Router::new()
        .route("/api/telemetry", post(post_telemetry))
        .route("/api/control", post(post_control).get(get_control))
        .route("/api/state", get(get_state))
        .route("/health", get(get_health))
        .route("/ws", get(ws_upgrade_handler))
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(context);

    let bind_addr = "0.0.0.0:8080";
    let listener = TcpListener::bind(bind_addr)
        .await
        .expect("No se pudo enlazar el socket TCP en 0.0.0.0:8080");

    tracing::info!(
        "Backend Gemelo Digital de Suelos activo en http://{} (Local: http://127.0.0.1:8080 | WS: ws://127.0.0.1:8080/ws)",
        bind_addr
    );

    axum::serve(listener, app)
        .await
        .expect("Fallo crítico durante la ejecución de axum::serve");
}

/// `POST /api/telemetry`
/// Recibe el ciclo desde `/data-engine`, sincroniza banderas vigentes de piloto automático,
/// actualiza el último snapshot, retransmite por WebSocket y drena atómicamente `pending_commands`.
async fn post_telemetry(
    State(ctx): State<SharedAppContext>,
    Json(mut payload): Json<TelemetryPayload>,
) -> Json<ControlSyncResponse> {
    let (sync_response, ws_message) = {
        let mut guard = ctx.state.write().await;

        // Mantiene consistencia inmediata de banderas de control frente a cambios entre ciclos
        payload.global_autopilot = guard.global_autopilot;
        for node in &mut payload.nodes {
            if let Some(&ap_enabled) = guard.node_autopilot.get(&node.node_id) {
                node.autopilot_enabled = ap_enabled;
            }
        }

        let envelope = WsEnvelope {
            event: "telemetry".to_string(),
            data: &payload,
        };
        let serialized_ws = serde_json::to_string(&envelope).ok();

        guard.latest_telemetry = Some(payload);

        let drained_commands: Vec<PendingCommand> = std::mem::take(&mut guard.pending_commands);
        let response = ControlSyncResponse {
            status: "ok".to_string(),
            global_autopilot: guard.global_autopilot,
            node_autopilot: guard.node_autopilot.clone(),
            pending_commands: drained_commands,
        };

        (response, serialized_ws)
    };

    if let Some(json_text) = ws_message {
        // Si no hay suscriptores WebSocket conectados aún, `send` retorna Err sin afectar el flujo
        let _ = ctx.tx.send(json_text);
    }

    Json(sync_response)
}

/// `POST /api/control`
/// Valida y procesa comandos de lazo cerrado (`manual_irrigation`, `set_global_autopilot`,
/// `set_node_autopilot`, `inject_fault`), encola cuando aplica y difunde `control_ack`.
async fn post_control(
    State(ctx): State<SharedAppContext>,
    Json(req): Json<ControlCommandRequest>,
) -> Result<Json<ControlSyncResponse>, (StatusCode, Json<ApiErrorResponse>)> {
    let cmd_type = req.command_type.trim().to_ascii_lowercase();

    let (sync_response, ack_ws_json) = {
        let mut guard = ctx.state.write().await;

        let normalized_last_cmd: ControlCommandRequest = match cmd_type.as_str() {
            "manual_irrigation" => {
                let raw_node = req
                    .node_id
                    .as_deref()
                    .map(str::trim)
                    .unwrap_or("")
                    .to_ascii_uppercase();
                if !guard.node_autopilot.contains_key(&raw_node) {
                    return Err(bad_request(format!(
                        "node_id inválido o ausente '{}'. Valores permitidos: N1..N5.",
                        raw_node
                    )));
                }

                let action = match req.action {
                    Some(a) if a <= 2 => a,
                    Some(a) => {
                        return Err(bad_request(format!(
                            "Código action={} fuera de rango. Valores permitidos: 0, 1 o 2.",
                            a
                        )));
                    }
                    None => {
                        return Err(bad_request(
                            "El comando 'manual_irrigation' requiere el campo numérico 'action' (0, 1 o 2).",
                        ));
                    }
                };

                let (cmd_id, issued_at) = generate_command_metadata();
                guard.pending_commands.push(PendingCommand {
                    command_id: cmd_id,
                    command_type: "manual_irrigation".to_string(),
                    node_id: raw_node.clone(),
                    action: Some(action),
                    fault_mode: None,
                    issued_at_utc: issued_at,
                });

                tracing::info!(
                    "Comando encolado: manual_irrigation en nodo {} -> action={}",
                    raw_node,
                    action
                );

                ControlCommandRequest {
                    command_type: "manual_irrigation".to_string(),
                    node_id: Some(raw_node),
                    action: Some(action),
                    enabled: None,
                    fault_mode: None,
                }
            }

            "set_global_autopilot" => {
                let enabled = req.enabled.ok_or_else(|| {
                    bad_request(
                        "El comando 'set_global_autopilot' requiere el campo booleano 'enabled'.",
                    )
                })?;

                guard.global_autopilot = enabled;
                if let Some(ref mut latest) = guard.latest_telemetry {
                    latest.global_autopilot = enabled;
                }

                tracing::info!("Piloto automático RL global actualizado -> enabled={}", enabled);

                ControlCommandRequest {
                    command_type: "set_global_autopilot".to_string(),
                    node_id: None,
                    action: None,
                    enabled: Some(enabled),
                    fault_mode: None,
                }
            }

            "set_node_autopilot" => {
                let raw_node = req
                    .node_id
                    .as_deref()
                    .map(str::trim)
                    .unwrap_or("")
                    .to_ascii_uppercase();
                if !guard.node_autopilot.contains_key(&raw_node) {
                    return Err(bad_request(format!(
                        "node_id inválido o ausente '{}'. Valores permitidos: N1..N5.",
                        raw_node
                    )));
                }

                let enabled = req.enabled.ok_or_else(|| {
                    bad_request(
                        "El comando 'set_node_autopilot' requiere el campo booleano 'enabled'.",
                    )
                })?;

                guard.node_autopilot.insert(raw_node.clone(), enabled);
                if let Some(ref mut latest) = guard.latest_telemetry {
                    for node in &mut latest.nodes {
                        if node.node_id == raw_node {
                            node.autopilot_enabled = enabled;
                        }
                    }
                }

                tracing::info!(
                    "Piloto automático RL por nodo actualizado -> {}={}",
                    raw_node,
                    enabled
                );

                ControlCommandRequest {
                    command_type: "set_node_autopilot".to_string(),
                    node_id: Some(raw_node),
                    action: None,
                    enabled: Some(enabled),
                    fault_mode: None,
                }
            }

            "inject_fault" => {
                let raw_node = req
                    .node_id
                    .as_deref()
                    .map(str::trim)
                    .unwrap_or("")
                    .to_ascii_uppercase();
                if !guard.node_autopilot.contains_key(&raw_node) {
                    return Err(bad_request(format!(
                        "node_id inválido o ausente '{}'. Valores permitidos: N1..N5.",
                        raw_node
                    )));
                }

                let raw_fault = req
                    .fault_mode
                    .as_deref()
                    .map(str::trim)
                    .unwrap_or("")
                    .to_ascii_lowercase();

                if !matches!(
                    raw_fault.as_str(),
                    "sensor_spike" | "salinity_shock" | "clear"
                ) {
                    return Err(bad_request(format!(
                        "fault_mode inválido '{}'. Valores permitidos: 'sensor_spike', 'salinity_shock', 'clear'.",
                        raw_fault
                    )));
                }

                let (cmd_id, issued_at) = generate_command_metadata();
                guard.pending_commands.push(PendingCommand {
                    command_id: cmd_id,
                    command_type: "inject_fault".to_string(),
                    node_id: raw_node.clone(),
                    action: None,
                    fault_mode: Some(raw_fault.clone()),
                    issued_at_utc: issued_at,
                });

                tracing::info!(
                    "Perturbación experimental encolada: inject_fault en nodo {} -> {}",
                    raw_node,
                    raw_fault
                );

                ControlCommandRequest {
                    command_type: "inject_fault".to_string(),
                    node_id: Some(raw_node),
                    action: None,
                    enabled: None,
                    fault_mode: Some(raw_fault),
                }
            }

            other => {
                return Err(bad_request(format!(
                    "command_type desconocido '{}'. Operaciones soportadas: 'manual_irrigation', 'set_global_autopilot', 'set_node_autopilot', 'inject_fault'.",
                    other
                )));
            }
        };

        let ack_envelope = WsEnvelope {
            event: "control_ack".to_string(),
            data: ControlAckData {
                global_autopilot: guard.global_autopilot,
                node_autopilot: guard.node_autopilot.clone(),
                last_command: Some(normalized_last_cmd),
            },
        };
        let serialized_ack = serde_json::to_string(&ack_envelope).ok();

        let response = ControlSyncResponse {
            status: "ok".to_string(),
            global_autopilot: guard.global_autopilot,
            node_autopilot: guard.node_autopilot.clone(),
            pending_commands: guard.pending_commands.clone(),
        };

        (response, serialized_ack)
    };

    if let Some(json_text) = ack_ws_json {
        let _ = ctx.tx.send(json_text);
    }

    Ok(Json(sync_response))
}

/// `GET /api/control`
/// Consulta no destructiva del estado actual de control sin drenar `pending_commands`.
async fn get_control(State(ctx): State<SharedAppContext>) -> Json<ControlSyncResponse> {
    let guard = ctx.state.read().await;
    Json(ControlSyncResponse {
        status: "ok".to_string(),
        global_autopilot: guard.global_autopilot,
        node_autopilot: guard.node_autopilot.clone(),
        pending_commands: guard.pending_commands.clone(),
    })
}

/// `GET /api/state`
/// Devuelve el último `TelemetryPayload` disponible junto con `global_autopilot` y `node_autopilot`
/// (o `{"status": "waiting_for_telemetry", ...}` con `200 OK` si aún no llega el primer ciclo).
async fn get_state(State(ctx): State<SharedAppContext>) -> Json<Value> {
    let guard = ctx.state.read().await;

    if let Some(ref telemetry) = guard.latest_telemetry {
        if let Ok(Value::Object(mut map)) = serde_json::to_value(telemetry) {
            map.insert("status".to_string(), json!("ok"));
            map.insert("global_autopilot".to_string(), json!(guard.global_autopilot));
            map.insert("node_autopilot".to_string(), json!(guard.node_autopilot));
            return Json(Value::Object(map));
        }
    }

    Json(json!({
        "status": "waiting_for_telemetry",
        "global_autopilot": guard.global_autopilot,
        "node_autopilot": guard.node_autopilot,
    }))
}

/// `GET /health`
/// Endpoint de verificación de salud operativa del servicio Rust.
async fn get_health() -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "healthy".to_string(),
        service: "soil-digital-twin-backend".to_string(),
    })
}

/// `GET /ws`
/// Actualiza la conexión HTTP a WebSocket en tiempo real.
async fn ws_upgrade_handler(
    ws: WebSocketUpgrade,
    State(ctx): State<SharedAppContext>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_ws_session(socket, ctx))
}

/// Gestiona el ciclo de vida de un cliente WebSocket conectado:
/// 1. Envía snapshot inmediato `"telemetry"` (si existe) + `"control_ack"` inicial.
/// 2. Retransmite el flujo `broadcast::Receiver` tolerando `RecvError::Lagged`.
/// 3. Responde a tramas `Ping` con `Pong` y cierra limpiamente ante `Close` o desconexión.
async fn handle_ws_session(mut socket: WebSocket, ctx: SharedAppContext) {
    let mut rx = ctx.tx.subscribe();

    let (initial_telemetry_json, initial_control_json) = {
        let guard = ctx.state.read().await;

        let telemetry_msg = guard.latest_telemetry.as_ref().and_then(|payload| {
            let env = WsEnvelope {
                event: "telemetry".to_string(),
                data: payload,
            };
            serde_json::to_string(&env).ok()
        });

        let control_env = WsEnvelope {
            event: "control_ack".to_string(),
            data: ControlAckData {
                global_autopilot: guard.global_autopilot,
                node_autopilot: guard.node_autopilot.clone(),
                last_command: None,
            },
        };
        let control_msg = serde_json::to_string(&control_env).ok();

        (telemetry_msg, control_msg)
    };

    if let Some(telemetry_text) = initial_telemetry_json {
        if socket.send(Message::Text(telemetry_text)).await.is_err() {
            return;
        }
    }

    if let Some(control_text) = initial_control_json {
        if socket.send(Message::Text(control_text)).await.is_err() {
            return;
        }
    }

    loop {
        tokio::select! {
            broadcast_event = rx.recv() => {
                match broadcast_event {
                    Ok(json_text) => {
                        if socket.send(Message::Text(json_text)).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(skipped)) => {
                        tracing::warn!(
                            "Suscriptor WebSocket rezagado: se descartaron {} mensajes antiguos del buffer circular",
                            skipped
                        );
                        continue;
                    }
                    Err(broadcast::error::RecvError::Closed) => {
                        break;
                    }
                }
            }
            incoming = socket.recv() => {
                match incoming {
                    Some(Ok(Message::Ping(ping_bytes))) => {
                        if socket.send(Message::Pong(ping_bytes)).await.is_err() {
                            break;
                        }
                    }
                    Some(Ok(Message::Close(_))) | None => {
                        break;
                    }
                    Some(Ok(Message::Text(_))) | Some(Ok(Message::Binary(_))) | Some(Ok(Message::Pong(_))) => {}
                    Some(Err(err)) => {
                        tracing::debug!("Conexión WebSocket finalizada: {}", err);
                        break;
                    }
                }
            }
        }
    }
}

fn bad_request(msg: impl Into<String>) -> (StatusCode, Json<ApiErrorResponse>) {
    (
        StatusCode::BAD_REQUEST,
        Json(ApiErrorResponse {
            status: "error".to_string(),
            message: msg.into(),
        }),
    )
}

/// Genera `(command_id, issued_at_utc)` sin dependencias externas, en formato ISO-8601 UTC milisegundos.
fn generate_command_metadata() -> (String, String) {
    let duration = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();

    let total_millis = duration.as_millis() as u64;
    let seq = COMMAND_SEQ.fetch_add(1, Ordering::Relaxed);
    let command_id = format!("cmd-{}-{}", total_millis, seq);

    let total_secs = duration.as_secs();
    let millis = duration.subsec_millis();
    let issued_at_utc = format_utc_iso8601(total_secs, millis);

    (command_id, issued_at_utc)
}

/// Convierte segundos Unix + milisegundos a `YYYY-MM-DDTHH:MM:SS.mmmZ` (algoritmo civil de Hinnant).
fn format_utc_iso8601(unix_secs: u64, millis: u32) -> String {
    let days = (unix_secs / 86_400) as i64;
    let secs_of_day = unix_secs % 86_400;

    let hour = secs_of_day / 3_600;
    let minute = (secs_of_day % 3_600) / 60;
    let second = secs_of_day % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { y + 1 } else { y };

    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}Z",
        year, month, day, hour, minute, second, millis
    )
}
