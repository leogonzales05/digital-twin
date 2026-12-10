from __future__ import annotations

import os

# Ejecución estricta en CPU antes de importar bibliotecas numéricas
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import signal
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict
from urllib.parse import urlparse

from config import DEVICE, SERVICE_NAME, AiServiceConfig, load_config_from_cli_and_env
from models import AiInferenceRuntime


def _configure_utf8_console() -> None:
    """Garantiza salida limpia UTF-8 en consolas Windows PowerShell / CMD."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


class PersistentAiHttpServer(ThreadingHTTPServer):
    """Servidor HTTP/1.1 multihilo persistente con reutilización limpia de sockets."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        runtime: AiInferenceRuntime,
        config: AiServiceConfig,
    ) -> None:
        super().__init__(server_address, handler_cls)
        self.runtime = runtime
        self.config = config

    def handle_error(self, request: object, client_address: tuple[str, int]) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError)):
            # Cierre normal de socket Keep-Alive o cancelación por timeout desde /data-engine en Windows
            return
        super().handle_error(request, client_address)


class AiServiceRequestHandler(BaseHTTPRequestHandler):
    """Manejador HTTP/1.1 con soporte Keep-Alive para baja latencia entre ciclos."""

    protocol_version = "HTTP/1.1"

    def _send_json(self, status_code: int, payload: Dict[str, Any]) -> bool:
        raw_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw_bytes)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(raw_bytes)
            return True
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            # El cliente cerró el socket tras expirar su timeout; no contaminar consola con traza
            return False

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        server: PersistentAiHttpServer = self.server  # type: ignore[assignment]

        if parsed.path == "/health":
            self._send_json(HTTPStatus.OK, server.runtime.health_snapshot())
            return

        self._send_json(
            HTTPStatus.NOT_FOUND,
            {
                "status": "error",
                "message": f"Ruta GET no encontrada: '{parsed.path}'. Use GET /health o POST /internal/v1/evaluate-batch.",
            },
        )

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        server: PersistentAiHttpServer = self.server  # type: ignore[assignment]

        if parsed.path != "/internal/v1/evaluate-batch":
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {
                    "status": "error",
                    "message": f"Ruta POST no encontrada: '{parsed.path}'. Use POST /internal/v1/evaluate-batch.",
                },
            )
            return

        content_length_hdr = self.headers.get("Content-Length")
        if content_length_hdr is None:
            self._send_json(
                HTTPStatus.LENGTH_REQUIRED,
                {"status": "error", "message": "Cabecera Content-Length requerida."},
            )
            return

        try:
            content_length = int(content_length_hdr)
            if content_length <= 0 or content_length > 1_048_576:
                raise ValueError("Tamaño de cuerpo fuera de rango permitido.")
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"status": "error", "message": str(exc)})
            return

        body_bytes = self.rfile.read(content_length)
        try:
            request_data = json.loads(body_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"status": "error", "message": f"JSON inválido: {exc}"},
            )
            return

        try:
            response_data = server.runtime.evaluate_batch(request_data)
        except ValueError as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"status": "error", "message": str(exc)},
            )
            return
        except Exception as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"status": "error", "message": f"Error interno de inferencia: {exc.__class__.__name__}"},
            )
            return

        self._send_json(HTTPStatus.OK, response_data)

        if not server.config.quiet_requests:
            anomalies = [
                f"{d['node_id']}:{d['anomaly']['anomaly_type']}"
                for d in response_data["decisions"]
                if d["anomaly"]["is_anomaly"]
            ]
            anom_summary = ", ".join(anomalies) if anomalies else "nominal"
            actions_summary = " ".join(
                f"{d['node_id']}->{d['rl_recommendation']['recommended_action']}"
                for d in response_data["decisions"]
            )
            print(
                f"[ai-service] ciclo=#{response_data['cycle_id']:04d} | "
                f"nodos={len(response_data['decisions'])} | "
                f"latencia={response_data['inference_time_ms']:.2f} ms | "
                f"anom=[{anom_summary}] | RL=[{actions_summary}]"
            )
            sys.stdout.flush()

    def log_message(self, format: str, *args: object) -> None:
        # Suprime el log HTTP estándar de BaseHTTPRequestHandler para mantener trazas limpias por ciclo
        return


def main() -> None:
    _configure_utf8_console()
    config = load_config_from_cli_and_env()
    runtime = AiInferenceRuntime(
        window_size=config.window_size,
        rl_episodes=config.rl_episodes,
        random_seed=config.random_seed,
    )

    httpd = PersistentAiHttpServer(
        (config.host, config.port),
        AiServiceRequestHandler,
        runtime=runtime,
        config=config,
    )

    def _request_shutdown(signum: int, _frame: object) -> None:
        print(f"\n[ai-service] Señal {signum} recibida; cerrando servidor HTTP limpiamente...")
        sys.stdout.flush()
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _request_shutdown)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _request_shutdown)

    print("=" * 96)
    print(f" MICROSERVICIO PERSISTENTE DE IA Y POLÍTICA RL (/ai-service · {SERVICE_NAME})")
    print(f" Dispositivo: {DEVICE.upper()} (CUDA_VISIBLE_DEVICES=-1, n_jobs=1) | Semilla: {config.random_seed}")
    print(
        f" Modelos entrenados una vez al arranque en {runtime.startup_ms:.1f} ms "
        f"(IsolationForest + Q-Learning {config.rl_episodes} episodios, ventana Z={config.window_size})"
    )
    print(
        f" Escuchando en http://{config.host}:{config.port} "
        f"(POST /internal/v1/evaluate-batch | GET /health)"
    )
    print("=" * 96)
    sys.stdout.flush()

    try:
        httpd.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        print("[ai-service] Servicio detenido.")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
