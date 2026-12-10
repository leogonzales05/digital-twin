from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List

import requests

from physics_model import ACTION_LABELS

SCHEMA_VERSION: str = "1.0.0"
DEFAULT_AI_SERVICE_URL: str = "http://127.0.0.1:8090"
DEFAULT_AI_SERVICE_TIMEOUT_SEC: float = 0.75


@dataclass
class AiBatchCallResult:
    """Resultado tipado y auditado de una consulta por lote a `/ai-service`."""

    ok: bool
    cycle_id: int
    reason: str
    latency_ms: float
    decisions_by_node: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    is_stale_discard: bool = False
    recovered_this_cycle: bool = False


class InternalAiServiceClient:
    """
    Cliente HTTP/JSON interno de `/data-engine` hacia `/ai-service`.
    - Envía los 5 nodos en una única petición `POST /internal/v1/evaluate-batch` por ciclo,
      transmitiendo exclusivamente `{node_id, raw, kalman, innovations_z}`.
    - Verifica estrictamente que `response.cycle_id == request.cycle_id` antes de aceptar decisiones.
    - Gestiona timeouts y caídas sin interrumpir la simulación física ni el control manual.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_AI_SERVICE_URL,
        timeout_sec: float = DEFAULT_AI_SERVICE_TIMEOUT_SEC,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.evaluate_url = f"{self.base_url}/internal/v1/evaluate-batch"
        self.health_url = f"{self.base_url}/health"
        self.timeout_sec = max(0.05, float(timeout_sec))

        self.session = requests.Session()
        if "127.0.0.1" in self.base_url or "localhost" in self.base_url:
            self.session.trust_env = False
        self.session.headers.update(
            {
                "Content-Type": "application/json",
                "Accept": "application/json",
            }
        )

        self.ai_online: bool = False
        self.ever_connected: bool = False
        self.consecutive_failures: int = 0
        self.discarded_stale_decisions: int = 0

    def _mark_failure(
        self,
        cycle_id: int,
        reason: str,
        latency_ms: float,
        is_stale: bool = False,
    ) -> AiBatchCallResult:
        self.ai_online = False
        self.consecutive_failures += 1
        if is_stale:
            self.discarded_stale_decisions += 1
        return AiBatchCallResult(
            ok=False,
            cycle_id=cycle_id,
            reason=reason,
            latency_ms=round(latency_ms, 3),
            decisions_by_node={},
            is_stale_discard=is_stale,
            recovered_this_cycle=False,
        )

    def validate_and_extract_decisions(
        self,
        response_data: Any,
        expected_cycle_id: int,
        expected_node_ids: Iterable[str],
        latency_ms: float,
    ) -> AiBatchCallResult:
        """
        Comprueba integridad del contrato interno y coincidencia exacta de `cycle_id`.
        Descarta cualquier decisión vencida o incompleta.
        """
        if not isinstance(response_data, dict):
            return self._mark_failure(
                expected_cycle_id,
                "ai_invalid_json_root",
                latency_ms,
            )

        resp_cycle_id = response_data.get("cycle_id")
        if (
            isinstance(resp_cycle_id, bool)
            or not isinstance(resp_cycle_id, int)
            or resp_cycle_id != expected_cycle_id
        ):
            return self._mark_failure(
                expected_cycle_id,
                f"stale_cycle_mismatch(expected={expected_cycle_id},got={resp_cycle_id})",
                latency_ms,
                is_stale=True,
            )

        decisions_raw = response_data.get("decisions")
        if not isinstance(decisions_raw, list):
            return self._mark_failure(
                expected_cycle_id,
                "ai_missing_decisions_list",
                latency_ms,
            )

        parsed_by_node: Dict[str, Dict[str, Any]] = {}
        for entry in decisions_raw:
            if not isinstance(entry, dict):
                continue
            nid = str(entry.get("node_id", "") or "").strip()
            anom = entry.get("anomaly")
            rl_rec = entry.get("rl_recommendation")
            if not nid or not isinstance(anom, dict) or not isinstance(rl_rec, dict):
                return self._mark_failure(
                    expected_cycle_id,
                    f"ai_malformed_node_decision({nid or 'unknown'})",
                    latency_ms,
                )

            rec_act = rl_rec.get("recommended_action")
            if isinstance(rec_act, bool) or not isinstance(rec_act, int) or rec_act not in ACTION_LABELS:
                return self._mark_failure(
                    expected_cycle_id,
                    f"ai_invalid_action({nid}:{rec_act})",
                    latency_ms,
                )

            parsed_by_node[nid] = {
                "anomaly": anom,
                "rl_recommendation": rl_rec,
            }

        missing = [nid for nid in expected_node_ids if nid not in parsed_by_node]
        if missing:
            return self._mark_failure(
                expected_cycle_id,
                f"ai_incomplete_batch_nodes(missing={','.join(missing)})",
                latency_ms,
            )

        recovered = self.ever_connected and (not self.ai_online) and self.consecutive_failures > 0
        self.ai_online = True
        self.ever_connected = True
        self.consecutive_failures = 0

        return AiBatchCallResult(
            ok=True,
            cycle_id=expected_cycle_id,
            reason="ok",
            latency_ms=round(latency_ms, 3),
            decisions_by_node=parsed_by_node,
            is_stale_discard=False,
            recovered_this_cycle=recovered,
        )

    def evaluate_cycle_batch(
        self,
        cycle_id: int,
        timestamp_utc: str,
        nodes_batch: List[Dict[str, Any]],
    ) -> AiBatchCallResult:
        """
        Envía los 5 nodos en una sola solicitud HTTP POST a `/ai-service` y valida la respuesta.
        """
        request_payload: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "cycle_id": cycle_id,
            "timestamp_utc": timestamp_utc,
            "nodes": nodes_batch,
        }
        expected_ids = [str(n["node_id"]) for n in nodes_batch]

        t0 = time.perf_counter()
        try:
            resp = self.session.post(
                self.evaluate_url,
                json=request_payload,
                timeout=self.timeout_sec,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
        except requests.Timeout:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return self._mark_failure(
                cycle_id,
                f"ai_timeout(>{self.timeout_sec:.2f}s)",
                latency_ms,
            )
        except requests.ConnectionError:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return self._mark_failure(
                cycle_id,
                "ai_service_unreachable",
                latency_ms,
            )
        except requests.RequestException as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return self._mark_failure(
                cycle_id,
                f"ai_request_error({exc.__class__.__name__})",
                latency_ms,
            )

        if resp.status_code != 200:
            return self._mark_failure(
                cycle_id,
                f"ai_http_{resp.status_code}",
                latency_ms,
            )

        try:
            resp_json = resp.json()
        except ValueError:
            return self._mark_failure(
                cycle_id,
                "ai_invalid_json_decode",
                latency_ms,
            )

        return self.validate_and_extract_decisions(
            response_data=resp_json,
            expected_cycle_id=cycle_id,
            expected_node_ids=expected_ids,
            latency_ms=latency_ms,
        )
