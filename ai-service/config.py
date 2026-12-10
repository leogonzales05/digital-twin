from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Dict, Tuple

DEVICE: str = "cpu"
SCHEMA_VERSION: str = "1.0.0"
SERVICE_NAME: str = "soil-digital-twin-ai-service"

NODE_IDS: Tuple[str, ...] = ("N1", "N2", "N3", "N4", "N5")

VARIABLES: Tuple[str, ...] = (
    "temperature_c",
    "moisture_pct",
    "ec_ds_m",
    "ph",
    "salinity_ppt",
    "nitrogen_mg_kg",
    "phosphorus_mg_kg",
    "potassium_mg_kg",
)

ACTION_LABELS: Dict[int, str] = {
    0: "Mantener",
    1: "Riego ligero",
    2: "Riego profundo de lavado salino",
}

# Desviaciones estándar nominales de ruido de transductor para normalización Z-score
SENSOR_NOISE_STD: Dict[str, float] = {
    "temperature_c": 0.20,
    "moisture_pct": 0.52,
    "ec_ds_m": 0.065,
    "ph": 0.035,
    "salinity_ppt": 0.042,
    "nitrogen_mg_kg": 0.60,
    "phosphorus_mg_kg": 0.32,
    "potassium_mg_kg": 1.35,
}


@dataclass(frozen=True)
class AiServiceConfig:
    """Configuración del microservicio persistente `/ai-service` vía entorno y CLI."""

    host: str
    port: int
    window_size: int
    rl_episodes: int
    random_seed: int
    quiet_requests: bool


def load_config_from_cli_and_env() -> AiServiceConfig:
    default_host = os.environ.get("AI_SERVICE_HOST", "127.0.0.1").strip() or "127.0.0.1"
    default_port = int(os.environ.get("AI_SERVICE_PORT", "8090"))
    default_window = int(os.environ.get("AI_WINDOW_SIZE", "24"))
    default_episodes = int(os.environ.get("AI_RL_EPISODES", "2500"))
    default_seed = int(os.environ.get("AI_RANDOM_SEED", "42"))
    default_quiet = os.environ.get("AI_QUIET_REQUESTS", "0").strip().lower() in ("1", "true", "yes")

    parser = argparse.ArgumentParser(
        description="Microservicio persistente de Diagnóstico de Anomalías y Política RL Q-Learning en CPU."
    )
    parser.add_argument(
        "--host",
        default=default_host,
        help="Host de enlace HTTP interno (env: AI_SERVICE_HOST, por defecto: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=default_port,
        help="Puerto HTTP interno (env: AI_SERVICE_PORT, por defecto: 8090)",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=default_window,
        help="Tamaño de ventana móvil adaptativa Z-score por nodo (env: AI_WINDOW_SIZE, por defecto: 24)",
    )
    parser.add_argument(
        "--rl-episodes",
        type=int,
        default=default_episodes,
        help="Episodios de entrenamiento Q-Learning al arranque (env: AI_RL_EPISODES, por defecto: 2500)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=default_seed,
        help="Semilla determinista de entrenamiento al arranque (env: AI_RANDOM_SEED, por defecto: 42)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        default=default_quiet,
        help="Reduce logs por ciclo en consola (env: AI_QUIET_REQUESTS=1)",
    )

    args = parser.parse_args()
    return AiServiceConfig(
        host=str(args.host),
        port=int(args.port),
        window_size=max(6, int(args.window_size)),
        rl_episodes=max(100, int(args.rl_episodes)),
        random_seed=int(args.seed),
        quiet_requests=bool(args.quiet),
    )
