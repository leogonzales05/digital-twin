from __future__ import annotations

import argparse
import os
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional, Tuple

# Restricción estricta de hardware: 100% CPU (cero uso de CUDA/VRAM)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import requests

from ai_client import (
    DEFAULT_AI_SERVICE_TIMEOUT_SEC,
    DEFAULT_AI_SERVICE_URL,
    AiBatchCallResult,
    InternalAiServiceClient,
)
from kalman_filter import MultiNodeKalmanBank
from physics_model import (
    ACTION_LABELS,
    NODE_PROFILES,
    SAMPLING_INTERVAL_SEC,
    CoastalSoilPhysicsSimulator,
    compute_stress_index,
)

DEVICE: str = "cpu"
SCHEMA_VERSION: str = "1.0.0"
DEFAULT_BACKEND_URL: str = "http://127.0.0.1:8080"
MANUAL_OVERRIDE_CYCLES: int = 3  # 3 ciclos × 3.0 s = 9.0 s de ventana efectiva visible


def _configure_utf8_console() -> None:
    """Garantiza salida limpia UTF-8 en consolas Windows PowerShell / CMD."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


@dataclass
class ManualOverrideState:
    """Ventana temporal activa de un comando de riego manual recibido desde el backend."""

    action: int
    remaining_cycles: int
    command_id: str = ""


class CyberPhysicalDataEngine:
    """
    Motor de Planta Física, Estimación de Kalman y Actuación (`/data-engine`).
    En la arquitectura de microservicios posee exclusivamente:
      1. Simulación física acoplada de los 5 nodos costeros Huaral/Chancay (Δt = 3.0 s).
      2. Banco de 40 Filtros de Kalman 1D con protección ante fallas de hardware.
      3. Cliente HTTP interno por lote hacia `/ai-service` con validación estricta de `cycle_id`.
      4. Arbitraje de válvulas en lazo cerrado conservando prioridad manual y tolerancia a fallos de IA.
      5. Publicación resiliente de `TelemetryPayload` hacia `POST /api/telemetry` en `/backend` (Rust).
    """

    def __init__(
        self,
        backend_base_url: str = DEFAULT_BACKEND_URL,
        ai_service_url: str = DEFAULT_AI_SERVICE_URL,
        ai_timeout_sec: float = DEFAULT_AI_SERVICE_TIMEOUT_SEC,
    ) -> None:
        self.backend_base_url = backend_base_url.rstrip("/")
        self.telemetry_url = f"{self.backend_base_url}/api/telemetry"
        self.control_url = f"{self.backend_base_url}/api/control"

        t0 = time.perf_counter()
        self.physics = CoastalSoilPhysicsSimulator(seed=2026)
        self.kalman_bank = MultiNodeKalmanBank(initial_states=self.physics.get_initial_clean_states())
        self.ai_client = InternalAiServiceClient(
            base_url=ai_service_url,
            timeout_sec=ai_timeout_sec,
        )
        self.startup_ms = (time.perf_counter() - t0) * 1000.0

        self.session = requests.Session()
        if "127.0.0.1" in self.backend_base_url or "localhost" in self.backend_base_url:
            self.session.trust_env = False
        self.session.headers.update({"Content-Type": "application/json", "Accept": "application/json"})

        self.cycle_id: int = 0
        self.global_autopilot: bool = True
        self.node_autopilot: Dict[str, bool] = {p.node_id: True for p in NODE_PROFILES}
        self.manual_overrides: Dict[str, ManualOverrideState] = {}
        self.active_valve_actions: Dict[str, int] = {p.node_id: 0 for p in NODE_PROFILES}
        self.seen_command_ids: Deque[str] = deque(maxlen=256)
        self.backend_online: bool = False
        self.last_ai_result: Optional[AiBatchCallResult] = None

    @staticmethod
    def _utc_timestamp_iso() -> str:
        now = datetime.now(timezone.utc)
        return now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

    def sync_initial_control_state(self) -> None:
        """
        Consulta inicial no destructiva a `GET /api/control` si el backend ya está activo.
        Si el backend aún está compilando/arrancando, continúa sin bloquear la simulación.
        """
        try:
            resp = self.session.get(self.control_url, timeout=1.2)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict):
                    self._apply_control_sync_payload(data, apply_pending_commands=False)
                    self.backend_online = True
        except requests.RequestException:
            self.backend_online = False
        except ValueError:
            pass

    def _apply_control_sync_payload(
        self,
        sync_data: Dict[str, Any],
        apply_pending_commands: bool = True,
    ) -> List[str]:
        """
        Actualiza banderas `global_autopilot`, `node_autopilot` y procesa `pending_commands`
        drenados por el backend (`manual_irrigation`, `inject_fault`, cambios de piloto automático).
        """
        events_logged: List[str] = []

        if "global_autopilot" in sync_data and isinstance(sync_data["global_autopilot"], bool):
            new_global = bool(sync_data["global_autopilot"])
            if new_global != self.global_autopilot:
                events_logged.append(f"global_autopilot={new_global}")
            self.global_autopilot = new_global

        node_ap = sync_data.get("node_autopilot")
        if isinstance(node_ap, dict):
            for nid, enabled in node_ap.items():
                if nid in self.node_autopilot and isinstance(enabled, bool):
                    if self.node_autopilot[nid] != enabled:
                        events_logged.append(f"autopilot[{nid}]={enabled}")
                    self.node_autopilot[nid] = enabled

        if not apply_pending_commands:
            return events_logged

        pending = sync_data.get("pending_commands")
        if not isinstance(pending, list):
            return events_logged

        for cmd in pending:
            if not isinstance(cmd, dict):
                continue

            cmd_id = str(cmd.get("command_id", "") or "")
            if cmd_id and cmd_id in self.seen_command_ids:
                continue
            if cmd_id:
                self.seen_command_ids.append(cmd_id)

            cmd_type = str(cmd.get("command_type", "") or "").strip().lower()
            node_id = str(cmd.get("node_id", "") or "").strip()

            fault_mode = cmd.get("fault_mode")
            if cmd_type == "inject_fault" or (isinstance(fault_mode, str) and fault_mode.strip()):
                mode_str = str(fault_mode or "clear").strip()
                if self.physics.inject_fault(node_id, mode_str):
                    events_logged.append(f"inject_fault[{node_id}]={mode_str}")
                continue

            if cmd_type == "set_global_autopilot" and "enabled" in cmd:
                self.global_autopilot = bool(cmd["enabled"])
                events_logged.append(f"set_global_autopilot={self.global_autopilot}")
                continue

            if cmd_type == "set_node_autopilot" and node_id in self.node_autopilot and "enabled" in cmd:
                self.node_autopilot[node_id] = bool(cmd["enabled"])
                events_logged.append(f"set_node_autopilot[{node_id}]={self.node_autopilot[node_id]}")
                continue

            if node_id in self.node_autopilot and cmd.get("action") is not None:
                try:
                    act_code = int(cmd["action"])
                except (TypeError, ValueError):
                    continue
                if act_code in ACTION_LABELS:
                    self.manual_overrides[node_id] = ManualOverrideState(
                        action=act_code,
                        remaining_cycles=MANUAL_OVERRIDE_CYCLES,
                        command_id=cmd_id,
                    )
                    self.active_valve_actions[node_id] = act_code
                    events_logged.append(
                        f"manual_override[{node_id}]=action:{act_code} ({ACTION_LABELS[act_code]}, {MANUAL_OVERRIDE_CYCLES} ciclos)"
                    )

        return events_logged

    @staticmethod
    def _build_degraded_anomaly_report(cycle_id: int, reason: str) -> Dict[str, Any]:
        """Reporte compatible con `TelemetryPayload` cuando `/ai-service` no responde o es descartado."""
        return {
            "is_anomaly": False,
            "anomaly_type": "none",
            "severity": "normal",
            "score": 0.0,
            "z_score_max": 0.0,
            "triggered_variables": [],
            "description": (
                f"Diagnóstico IA omitido en ciclo #{cycle_id} ({reason}). "
                f"Simulación física, Kalman y control manual operativos."
            ),
        }

    def build_cycle_telemetry(self) -> Dict[str, Any]:
        """
        Ejecuta un ciclo ciberfísico completo:
          1. Física acoplada de los 5 nodos -> 2. Filtrado de Kalman 1D ->
          3. Solicitud HTTP batch única a `/ai-service` con verificación de `cycle_id` ->
          4. Arbitraje de control (prioridad manual + omisión segura si IA falla) ->
          5. Proyección determinista +30 min y empaquetado `TelemetryPayload`.
        """
        self.cycle_id += 1
        cycle_timestamp = self._utc_timestamp_iso()

        # Garantiza aplicación inmediata de overrides manuales vigentes
        for nid, ov in list(self.manual_overrides.items()):
            if ov.remaining_cycles > 0:
                self.active_valve_actions[nid] = ov.action

        # 1. Paso del modelo físico acoplado con las electroválvulas vigentes
        site_env, raw_by_node = self.physics.step(self.active_valve_actions)

        # 2. Filtrado de Kalman 1D para los 5 nodos y armado del lote mínimo para `/ai-service`
        kalman_by_node: Dict[str, Dict[str, float]] = {}
        ai_nodes_batch: List[Dict[str, Any]] = []

        for profile in NODE_PROFILES:
            nid = profile.node_id
            raw_reading = raw_by_node[nid]
            kalman_reading, innovations_z = self.kalman_bank.update_node(nid, raw_reading)
            kalman_by_node[nid] = kalman_reading
            ai_nodes_batch.append(
                {
                    "node_id": nid,
                    "raw": raw_reading,
                    "kalman": kalman_reading,
                    "innovations_z": innovations_z,
                }
            )

        # 3. Evaluación remota en una sola solicitud HTTP/JSON con verificación de `cycle_id`
        ai_result = self.ai_client.evaluate_cycle_batch(
            cycle_id=self.cycle_id,
            timestamp_utc=cycle_timestamp,
            nodes_batch=ai_nodes_batch,
        )
        self.last_ai_result = ai_result

        nodes_payload: List[Dict[str, Any]] = []
        next_valve_actions: Dict[str, int] = {}

        for profile in NODE_PROFILES:
            nid = profile.node_id
            raw_reading = raw_by_node[nid]
            kalman_reading = kalman_by_node[nid]

            stress_idx = compute_stress_index(
                moisture_pct=kalman_reading["moisture_pct"],
                ec_ds_m=kalman_reading["ec_ds_m"],
                temperature_c=kalman_reading["temperature_c"],
            )

            if ai_result.ok:
                node_decision = ai_result.decisions_by_node[nid]
                anomaly_info = node_decision["anomaly"]
                rl_rec = node_decision["rl_recommendation"]
                rec_action = int(rl_rec["recommended_action"])
                rec_label = str(rl_rec["recommended_label"])
                state_key = str(rl_rec["state_key"])
                q_values = rl_rec["q_values"]
                confidence = float(rl_rec["confidence"])
            else:
                anomaly_info = self._build_degraded_anomaly_report(self.cycle_id, ai_result.reason)
                rec_action = 0
                rec_label = ACTION_LABELS[0]
                state_key = "AI_UNAVAILABLE"
                q_values = [0.0, 0.0, 0.0]
                confidence = 0.0

            # 4. Arbitraje de control en lazo cerrado (prioridad absoluta al control manual)
            override = self.manual_overrides.get(nid)
            node_ap_enabled = bool(self.node_autopilot.get(nid, True))

            if override is not None and override.remaining_cycles > 0:
                applied_action = override.action
                control_source = "manual_override"
                override.remaining_cycles -= 1
                if override.remaining_cycles <= 0:
                    del self.manual_overrides[nid]
            elif not (self.global_autopilot and node_ap_enabled):
                applied_action = 0
                control_source = "manual_hold"
            elif ai_result.ok:
                applied_action = rec_action
                control_source = "autopilot_rl"
            else:
                # Si `/ai-service` falló o devolvió un ciclo vencido, se omite la nueva decisión automática
                applied_action = 0
                control_source = "ai_unavailable_hold"

            applied_label = ACTION_LABELS[applied_action]
            next_valve_actions[nid] = applied_action

            rl_agent_block: Dict[str, Any] = {
                "recommended_action": rec_action,
                "recommended_label": rec_label,
                "applied_action": applied_action,
                "applied_label": applied_label,
                "control_source": control_source,
                "state_key": state_key,
                "q_values": q_values,
                "confidence": confidence,
            }

            forecast_block = self.physics.forecast_node_30m(nid, base_estimate=kalman_reading)

            node_entry: Dict[str, Any] = {
                "node_id": profile.node_id,
                "name": profile.name,
                "zone_profile": profile.zone_profile,
                "coordinates": {
                    "lat": profile.lat,
                    "lon": profile.lon,
                    "x_norm": profile.x_norm,
                    "z_norm": profile.z_norm,
                    "elevation_m": profile.elevation_m,
                },
                "autopilot_enabled": node_ap_enabled,
                "raw": raw_reading,
                "kalman": kalman_reading,
                "stress_index": stress_idx,
                "anomaly": anomaly_info,
                "rl_agent": rl_agent_block,
                "forecast_30m": forecast_block,
            }
            nodes_payload.append(node_entry)

        self.active_valve_actions = next_valve_actions

        payload: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "timestamp_utc": cycle_timestamp,
            "cycle_id": self.cycle_id,
            "sampling_interval_sec": SAMPLING_INTERVAL_SEC,
            "site": site_env.to_dict(),
            "global_autopilot": self.global_autopilot,
            "nodes": nodes_payload,
        }
        return payload

    def transmit_telemetry(self, payload: Dict[str, Any]) -> Tuple[bool, str, List[str]]:
        """
        Envía `TelemetryPayload` mediante `POST /api/telemetry` con timeout corto (2.0 s)
        y procesa atómicamente el `ControlSyncResponse` retornado por el servidor Rust.
        """
        try:
            resp = self.session.post(self.telemetry_url, json=payload, timeout=2.0)
            if resp.status_code == 200:
                was_offline = not self.backend_online
                self.backend_online = True
                events: List[str] = []
                try:
                    sync_json = resp.json()
                    if isinstance(sync_json, dict):
                        events = self._apply_control_sync_payload(sync_json, apply_pending_commands=True)
                except ValueError:
                    pass
                status_msg = "RECONECTADO OK (200)" if was_offline else "SYNC OK (200)"
                return True, status_msg, events
            self.backend_online = False
            return False, f"HTTP {resp.status_code}", []
        except requests.ConnectionError:
            self.backend_online = False
            return False, "ESPERANDO BACKEND (127.0.0.1:8080 offline/iniciando)", []
        except requests.Timeout:
            self.backend_online = False
            return False, "TIMEOUT (>2.0s)", []
        except requests.RequestException as exc:
            self.backend_online = False
            return False, f"RED ERROR ({exc.__class__.__name__})", []

    def print_cycle_summary(
        self,
        payload: Dict[str, Any],
        tx_ok: bool,
        tx_status: str,
        control_events: List[str],
    ) -> None:
        """Imprime en consola un tablero compacto del estado ciberfísico y del enlace con `/ai-service`."""
        site = payload["site"]
        ap_badge = "ON" if payload["global_autopilot"] else "OFF"
        tx_badge = "[OK]" if tx_ok else "[RETRY]"
        ai_res = self.last_ai_result

        if ai_res is not None and ai_res.ok:
            ai_badge = f"AI:OK ({ai_res.latency_ms:.1f}ms)"
        elif ai_res is not None:
            ai_badge = f"AI:OMITIDO [{ai_res.reason}]"
        else:
            ai_badge = "AI:INIT"

        print(
            f"\n=== Ciclo #{payload['cycle_id']:04d} | {payload['timestamp_utc']} | "
            f"Amb: {site['ambient_temp_c']:.1f}°C, Irrad: {site['solar_irradiance_w_m2']:.0f} W/m², "
            f"ET: {site['evapotranspiration_mm_h']:.2f} mm/h | GlobalRL: {ap_badge} | {ai_badge} | {tx_badge} {tx_status} ==="
        )
        if ai_res is not None and not ai_res.ok:
            tag = "DECISIÓN VENCIDA DESCARTADA" if ai_res.is_stale_discard else "DECISIÓN AUTOMÁTICA OMITIDA"
            print(
                f"  [WARN][ai-client] {tag} en ciclo #{payload['cycle_id']:04d} — "
                f"motivo: {ai_res.reason}. Simulación física, Kalman y control manual continúan activos."
            )
        elif ai_res is not None and ai_res.recovered_this_cycle:
            print(
                f"  [INFO][ai-client] Servicio /ai-service RECUPERADO en ciclo #{payload['cycle_id']:04d}; "
                f"decisiones automáticas reanudadas con datos vigentes."
            )

        for node in payload["nodes"]:
            nid = node["node_id"]
            raw = node["raw"]
            kal = node["kalman"]
            anom = node["anomaly"]
            rl = node["rl_agent"]
            anom_tag = (
                f"{anom['anomaly_type'].upper()}({anom['severity']})"
                if anom["is_anomaly"]
                else "nominal"
            )
            print(
                f"  [{nid}] Hum(raw/kal): {raw['moisture_pct']:5.2f}%/{kal['moisture_pct']:5.2f}% | "
                f"EC: {kal['ec_ds_m']:4.2f} dS/m | T: {kal['temperature_c']:5.2f}°C | "
                f"Stress: {node['stress_index']:4.2f} | Anom: {anom_tag:<22} | "
                f"Acción: {rl['applied_action']} ({rl['applied_label']}) [{rl['control_source']}]"
            )
        if control_events:
            print(f"  >> Comandos recibidos desde Backend: {' ; '.join(control_events)}")
        sys.stdout.flush()

    def run_forever(self, max_cycles: Optional[int] = None) -> None:
        """Ejecuta el bucle principal temporizado exactamente cada `3.0` segundos."""
        print("=" * 98)
        print(" GEMELO DIGITAL CIBERFÍSICO DE SUELOS AGRÍCOLAS — MOTOR FÍSICO Y KALMAN (/data-engine)")
        print(f" Sitio: {SITE_INFO_LINE()} | Dispositivo: {DEVICE.upper()} (CUDA deshabilitado)")
        print(f" Inicialización Física + 40 Filtros Kalman completada en {self.startup_ms:.2f} ms")
        print(
            f" Microservicio IA/RL: {self.ai_client.evaluate_url} "
            f"(timeout={self.ai_client.timeout_sec:.2f} s)"
        )
        print(f" Destino Telemetría:  {self.telemetry_url} (intervalo objetivo: {SAMPLING_INTERVAL_SEC:.1f} s)")
        print("=" * 98)
        sys.stdout.flush()

        self.sync_initial_control_state()

        try:
            while True:
                loop_start = time.monotonic()

                payload = self.build_cycle_telemetry()
                tx_ok, tx_status, control_events = self.transmit_telemetry(payload)
                self.print_cycle_summary(payload, tx_ok, tx_status, control_events)

                if max_cycles is not None and self.cycle_id >= max_cycles:
                    break

                elapsed = time.monotonic() - loop_start
                sleep_sec = max(0.0, SAMPLING_INTERVAL_SEC - elapsed)
                if sleep_sec > 0.0:
                    time.sleep(sleep_sec)
        except KeyboardInterrupt:
            print("\n[data-engine] Detención limpia solicitada por el usuario (Ctrl+C).")


def SITE_INFO_LINE() -> str:
    return "Valle Costero Huaral/Chancay (-11.503806, -77.300275) | 5 Nodos IoT"


def _load_ai_timeout_from_env() -> float:
    raw = os.environ.get("AI_SERVICE_TIMEOUT_SEC", str(DEFAULT_AI_SERVICE_TIMEOUT_SEC)).strip()
    try:
        return max(0.05, float(raw))
    except ValueError:
        return DEFAULT_AI_SERVICE_TIMEOUT_SEC


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Motor Físico y Filtro de Kalman en CPU para Gemelo Digital de Suelos (cliente de /ai-service y /backend)."
    )
    parser.add_argument(
        "--backend-url",
        default=os.environ.get("BACKEND_URL", DEFAULT_BACKEND_URL),
        help="URL base del servidor público Rust Axum (env: BACKEND_URL, por defecto: http://127.0.0.1:8080)",
    )
    parser.add_argument(
        "--ai-service-url",
        default=os.environ.get("AI_SERVICE_URL", DEFAULT_AI_SERVICE_URL),
        help="URL base del microservicio interno IA/RL (env: AI_SERVICE_URL, por defecto: http://127.0.0.1:8090)",
    )
    parser.add_argument(
        "--ai-timeout-sec",
        type=float,
        default=_load_ai_timeout_from_env(),
        help="Timeout HTTP hacia /ai-service en segundos (env: AI_SERVICE_TIMEOUT_SEC, por defecto: 0.75)",
    )
    parser.add_argument(
        "--cycles",
        type=int,
        default=None,
        help="Número opcional de ciclos a ejecutar antes de terminar (por defecto: continuo).",
    )
    return parser.parse_args()


def main() -> None:
    _configure_utf8_console()
    args = parse_args()
    engine = CyberPhysicalDataEngine(
        backend_base_url=args.backend_url,
        ai_service_url=args.ai_service_url,
        ai_timeout_sec=args.ai_timeout_sec,
    )
    engine.run_forever(max_cycles=args.cycles)


if __name__ == "__main__":
    main()
