from __future__ import annotations

import os
import random
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Tuple

# Ejecución estricta 100% en CPU: deja libres los 4 GB de VRAM de la RTX 3050 para WebGL 2
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from sklearn.ensemble import IsolationForest

from config import (
    ACTION_LABELS,
    DEVICE,
    NODE_IDS,
    SCHEMA_VERSION,
    SENSOR_NOISE_STD,
    SERVICE_NAME,
    VARIABLES,
)

MOISTURE_LABELS: Tuple[str, ...] = ("M_CRIT", "M_LOW", "M_OPT", "M_HIGH", "M_SAT")
EC_LABELS: Tuple[str, ...] = ("EC_LOW", "EC_MOD", "EC_HIGH", "EC_CRIT")
TEMP_LABELS: Tuple[str, ...] = ("T_COOL", "T_MOD", "T_WARM")


class HybridAnomalyDetector:
    """
    Detector híbrido de anomalías ejecutado íntegramente en CPU (`n_jobs=1`):
    1. `IsolationForest` entrenado una vez por arranque sobre distribuciones nominales multivariadas
       del valle costero Huaral/Chancay para capturar estados edáficos fuera de equilibrio.
    2. Estimador Z-score adaptativo sobre ventanas móviles e innovación normalizada de Kalman
       para aislar fallas abruptas de hardware (`hardware_fault`) frente a estrés real del suelo (`soil_stress`).
    """

    def __init__(self, window_size: int = 24, random_state: int = 42) -> None:
        self.window_size = window_size
        self.random_state = random_state
        self._lock = threading.Lock()
        self.history: Dict[str, Dict[str, Deque[float]]] = {
            nid: {v: deque(maxlen=window_size) for v in VARIABLES}
            for nid in NODE_IDS
        }

        self.feature_mean: np.ndarray = np.zeros(len(VARIABLES), dtype=np.float64)
        self.feature_std: np.ndarray = np.ones(len(VARIABLES), dtype=np.float64)
        self.iforest = IsolationForest(
            n_estimators=100,
            contamination=0.06,
            random_state=random_state,
            n_jobs=1,
        )
        self._fit_nominal_coastal_manifold()

    def _fit_nominal_coastal_manifold(self) -> None:
        """
        Genera 900 observaciones sintéticas nominales físicamente acopladas del valle costero
        y entrena IsolationForest en CPU una sola vez al arranque (<0.2 s).
        """
        rng = np.random.default_rng(self.random_state)
        n_samples = 900

        moisture = rng.uniform(18.5, 36.5, size=n_samples)
        ec = np.clip(rng.normal(2.35, 0.42, size=n_samples) + 0.025 * (28.0 - moisture), 1.15, 3.55)
        salinity = np.clip(0.64 * ec + rng.normal(0.0, 0.05, size=n_samples), 0.70, 2.35)
        temp = np.clip(rng.normal(23.4, 2.6, size=n_samples) - 0.06 * (moisture - 27.0), 16.5, 30.8)
        ph = np.clip(6.88 + 0.10 * (ec - 2.2) + rng.normal(0.0, 0.16, size=n_samples), 6.25, 7.68)
        nitrogen = np.clip(rng.normal(45.5, 6.8, size=n_samples), 28.0, 68.0)
        phosphorus = np.clip(rng.normal(22.4, 3.6, size=n_samples), 13.5, 34.0)
        potassium = np.clip(rng.normal(174.0, 18.5, size=n_samples), 125.0, 225.0)

        x_nominal = np.column_stack([temp, moisture, ec, ph, salinity, nitrogen, phosphorus, potassium])
        self.feature_mean = np.mean(x_nominal, axis=0)
        self.feature_std = np.maximum(np.std(x_nominal, axis=0), 1e-6)
        x_scaled = (x_nominal - self.feature_mean) / self.feature_std
        self.iforest.fit(x_scaled)

    def _vectorize_scaled(self, reading: Dict[str, float]) -> np.ndarray:
        vec = np.array([float(reading[v]) for v in VARIABLES], dtype=np.float64)
        return ((vec - self.feature_mean) / self.feature_std).reshape(1, -1)

    def evaluate(
        self,
        node_id: str,
        raw: Dict[str, float],
        kalman: Dict[str, float],
        innovations_z: Dict[str, float],
    ) -> Dict[str, object]:
        """
        Evalúa la lectura cruda, el estado filtrado por Kalman y el residuo de innovación,
        devolviendo el objeto `anomaly` exacto requerido por `schema_contract.md`.
        """
        with self._lock:
            if node_id not in self.history:
                self.history[node_id] = {v: deque(maxlen=self.window_size) for v in VARIABLES}
            node_hist = self.history[node_id]

            # 1. Cálculo de Z-scores por canal (divergencia raw vs kalman, innovación y ventana adaptativa)
            channel_hw_z: Dict[str, float] = {}
            channel_window_z: Dict[str, float] = {}

            for var in VARIABLES:
                r_val = float(raw[var])
                k_val = float(kalman[var])
                sigma_sensor = SENSOR_NOISE_STD[var]

                div_z = abs(r_val - k_val) / max(1e-6, sigma_sensor)
                innov_abs = abs(float(innovations_z.get(var, 0.0)))

                hist_q = node_hist[var]
                if len(hist_q) >= 6:
                    arr = np.fromiter(hist_q, dtype=np.float64, count=len(hist_q))
                    med = float(np.median(arr))
                    mad_std = float(np.median(np.abs(arr - med)) * 1.4826)
                    eff_std = max(float(np.std(arr)), mad_std, sigma_sensor * 1.15)
                    win_z = abs(r_val - float(np.mean(arr))) / eff_std
                else:
                    win_z = div_z

                channel_hw_z[var] = max(div_z, innov_abs * 0.92)
                channel_window_z[var] = max(div_z, win_z * 0.85, innov_abs * 0.90)

            z_score_max = float(max(channel_window_z.values()))

            # Verificación de acoplamiento físico EC <-> Salinidad en lectura cruda
            stoich_mismatch = abs(float(raw["salinity_ppt"]) - 0.64 * float(raw["ec_ds_m"]))
            physical_bounds_fault: List[str] = []
            if not (2.0 <= float(raw["temperature_c"]) <= 50.0):
                physical_bounds_fault.append("temperature_c")
            if not (3.0 <= float(raw["moisture_pct"]) <= 60.0):
                physical_bounds_fault.append("moisture_pct")
            if not (0.15 <= float(raw["ec_ds_m"]) <= 12.0):
                physical_bounds_fault.append("ec_ds_m")
            if not (4.5 <= float(raw["ph"]) <= 9.4):
                physical_bounds_fault.append("ph")

            # Canales donde `raw` diverge abruptamente del estado físico filtrado `kalman`
            divergent_hw_vars = [
                var
                for var in VARIABLES
                if (abs(float(raw[var]) - float(kalman[var])) / SENSOR_NOISE_STD[var]) >= 3.85
                or var in physical_bounds_fault
            ]
            if stoich_mismatch > 0.45 and "ec_ds_m" not in divergent_hw_vars and channel_hw_z["ec_ds_m"] > 3.5:
                divergent_hw_vars.append("ec_ds_m")

            # Actualizamos ventana histórica con el valor filtrado si hubo glitch de hardware
            is_hw_fault = len(divergent_hw_vars) > 0
            for var in VARIABLES:
                clean_ref = float(kalman[var]) if var in divergent_hw_vars else float(raw[var])
                node_hist[var].append(clean_ref)

            # Caso 1: Falla de Hardware / Sensor (`hardware_fault`)
            if is_hw_fault:
                max_hw_z = max(channel_hw_z[v] for v in divergent_hw_vars)
                z_out = max(z_score_max, max_hw_z)
                severity = "critical" if z_out >= 7.5 or len(physical_bounds_fault) > 0 else "warning"
                norm_score = min(0.99, max(0.55, 0.42 + 0.055 * z_out))
                vars_str = ", ".join(divergent_hw_vars)
                return {
                    "is_anomaly": True,
                    "anomaly_type": "hardware_fault",
                    "severity": severity,
                    "score": round(norm_score, 2),
                    "z_score_max": round(z_out, 2),
                    "triggered_variables": divergent_hw_vars,
                    "description": (
                        f"Falla de hardware detectada en [{vars_str}]: pico espurio crudo vs. Kalman "
                        f"(Z={z_out:.2f}). Filtro de Kalman amortiguó el outlier protegiendo el control."
                    ),
                }

            # 2. Inferencia IsolationForest sobre estado edáfico filtrado (`kalman`)
            x_kalman_scaled = self._vectorize_scaled(kalman)
            if_decision = float(self.iforest.decision_function(x_kalman_scaled)[0])
            if_pred = int(self.iforest.predict(x_kalman_scaled)[0])
            if_anomaly_score = float(min(1.0, max(0.0, 0.50 - if_decision * 2.1)))

        # 3. Evaluación biofísica de estrés real del suelo sobre `kalman`
        k_moist = float(kalman["moisture_pct"])
        k_ec = float(kalman["ec_ds_m"])
        k_temp = float(kalman["temperature_c"])
        k_ph = float(kalman["ph"])
        k_sal = float(kalman["salinity_ppt"])

        stress_vars: List[str] = []
        reasons: List[str] = []
        is_critical_stress = False

        if k_moist < 16.0:
            stress_vars.append("moisture_pct")
            if k_moist <= 13.0:
                is_critical_stress = True
                reasons.append(f"déficit hídrico severo ({k_moist:.1f}%)")
            else:
                reasons.append(f"estrés hídrico por secamiento ({k_moist:.1f}%)")
        elif k_moist > 43.0:
            stress_vars.append("moisture_pct")
            reasons.append(f"saturación hídrica excesiva ({k_moist:.1f}%)")

        if k_ec > 3.75:
            stress_vars.append("ec_ds_m")
            if k_sal > 2.35:
                stress_vars.append("salinity_ppt")
            if k_ec >= 4.15:
                is_critical_stress = True
                reasons.append(f"acumulación salina crítica (EC {k_ec:.2f} dS/m)")
            else:
                reasons.append(f"salinidad edáfica elevada (EC {k_ec:.2f} dS/m)")

        if k_temp > 32.5 or k_temp < 12.0:
            stress_vars.append("temperature_c")
            if k_temp >= 35.5 or k_temp <= 9.5:
                is_critical_stress = True
            reasons.append(f"estrés térmico radicular ({k_temp:.1f} °C)")

        if k_ph > 8.02 or k_ph < 5.85:
            stress_vars.append("ph")
            reasons.append(f"desbalance alcalino/ácido de pH ({k_ph:.2f})")

        if not stress_vars and if_pred == -1 and if_decision < -0.045:
            if k_ec > 3.45:
                stress_vars.append("ec_ds_m")
                reasons.append(f"tendencia salina anómala detectada por IsolationForest (EC {k_ec:.2f} dS/m)")
            elif k_moist < 17.5:
                stress_vars.append("moisture_pct")
                reasons.append(f"agotamiento hídrico detectado por IsolationForest ({k_moist:.1f}%)")

        # Caso 2: Estrés Real del Suelo (`soil_stress`)
        if stress_vars:
            severity = "critical" if is_critical_stress else "warning"
            bio_score = max(
                if_anomaly_score,
                0.78 if is_critical_stress else 0.56,
                min(0.98, max(0.0, (k_ec - 2.5) / 3.0)),
                min(0.98, max(0.0, (22.0 - k_moist) / 14.0)),
            )
            reason_text = "; ".join(reasons)
            return {
                "is_anomaly": True,
                "anomaly_type": "soil_stress",
                "severity": severity,
                "score": round(float(bio_score), 2),
                "z_score_max": round(z_score_max, 2),
                "triggered_variables": stress_vars,
                "description": f"Estrés agronómico real en suelo: {reason_text}.",
            }

        # Caso 3: Operación Nominal (`none`)
        nominal_score = round(min(0.38, max(0.02, if_anomaly_score * 0.65)), 2)
        return {
            "is_anomaly": False,
            "anomaly_type": "none",
            "severity": "normal",
            "score": nominal_score,
            "z_score_max": round(z_score_max, 2),
            "triggered_variables": [],
            "description": "Operación nominal del nodo y suelo en equilibrio.",
        }


class TabularSoilRLAgent:
    """
    Agente de Control Autónomo por Aprendizaje por Refuerzo (Q-Learning Tabular en CPU).
    - Espacio de estados: 5 niveles de humedad × 4 niveles de EC × 3 niveles de temperatura = 60 estados.
    - Espacio de acciones:
        0 -> "Mantener"
        1 -> "Riego ligero"
        2 -> "Riego profundo de lavado salino"
    Entrena sus episodios offline en CPU una sola vez al arrancar el microservicio.
    """

    def __init__(self, episodes: int = 2500, seed: int = 42) -> None:
        self.num_m = 5
        self.num_ec = 4
        self.num_t = 3
        self.num_states = self.num_m * self.num_ec * self.num_t
        self.num_actions = 3
        self.seed = seed
        self.q_table = np.zeros((self.num_states, self.num_actions), dtype=np.float64)
        self.rng = np.random.default_rng(seed)
        self._train_offline_cpu(episodes=episodes)

    @staticmethod
    def discretize(moisture_pct: float, ec_ds_m: float, temperature_c: float) -> Tuple[int, str]:
        if moisture_pct < 15.0:
            m_idx = 0
        elif moisture_pct < 24.0:
            m_idx = 1
        elif moisture_pct <= 34.5:
            m_idx = 2
        elif moisture_pct <= 41.5:
            m_idx = 3
        else:
            m_idx = 4

        if ec_ds_m < 2.2:
            ec_idx = 0
        elif ec_ds_m < 3.2:
            ec_idx = 1
        elif ec_ds_m < 4.0:
            ec_idx = 2
        else:
            ec_idx = 3

        if temperature_c < 20.0:
            t_idx = 0
        elif temperature_c <= 27.5:
            t_idx = 1
        else:
            t_idx = 2

        state_idx = (m_idx * 4 + ec_idx) * 3 + t_idx
        state_key = f"{MOISTURE_LABELS[m_idx]}|{EC_LABELS[ec_idx]}|{TEMP_LABELS[t_idx]}"
        return state_idx, state_key

    @staticmethod
    def _step_micro_env(
        m: float,
        ec: float,
        t: float,
        action: int,
        et_noise: float,
    ) -> Tuple[float, float, float, float]:
        et_loss = 0.35 + 0.025 * max(0.0, t - 18.0) + et_noise
        drain = 0.16 * max(0.0, m - 30.0)

        if action == 0:
            w_in = 0.0
            leach_frac = 0.01 * max(0.0, m - 31.0)
            t_cool = 0.0
        elif action == 1:
            w_in = 1.95
            leach_frac = 0.015
            t_cool = 0.35
        else:
            w_in = 3.65
            leach_frac = 0.145
            t_cool = 0.85

        next_m = float(min(48.0, max(8.0, m - et_loss - drain + w_in)))
        salt_mass = ec * max(10.5, m) + 0.14 * max(0.3, 1.3 - m / 32.0)
        salt_mass *= 1.0 - leach_frac
        next_ec = float(min(9.0, max(0.5, salt_mass / max(10.5, next_m))))
        next_t = float(min(40.0, max(11.0, t + 0.08 * (24.5 - t) - t_cool)))

        reward = 0.0

        if 25.0 <= next_m <= 34.0:
            reward += 1.15
        elif next_m < 24.0:
            reward -= 0.14 * (24.0 - next_m)
        elif next_m > 41.5:
            reward -= 0.42 * (next_m - 40.0)

        if ec >= 3.2:
            if m <= 41.5:
                if action == 2:
                    reward += 1.85 + 0.35 * min(2.5, ec - 3.0)
                elif action == 1:
                    reward -= 0.95
                else:
                    reward -= 1.65
            else:
                reward += 0.95 if action == 0 else -1.50
        else:
            if action == 2:
                reward -= 1.95

            if m < 15.0:
                if action == 1:
                    reward += 1.65
                elif action == 0:
                    reward -= 2.10
            elif m < 24.0:
                if action == 1:
                    reward += 1.45 + (0.20 if t > 27.5 else 0.0)
                elif action == 0:
                    reward -= 0.95 + (0.25 if t > 27.5 else 0.0)
            elif m <= 34.5:
                if action == 0:
                    reward += 1.30
                elif action == 1:
                    reward -= 0.85
            else:
                if action == 0:
                    reward += 1.25
                else:
                    reward -= 1.60

        return next_m, next_ec, next_t, reward

    def _train_offline_cpu(self, episodes: int = 2500) -> None:
        m_centers = (12.0, 19.5, 29.0, 37.5, 44.0)
        ec_centers = (1.65, 2.70, 3.55, 4.75)
        t_centers = (17.5, 23.8, 30.5)

        alpha_init = 0.28
        alpha_min = 0.04
        gamma = 0.58
        steps_per_episode = 10

        py_rng = random.Random(self.seed)
        q_rows: List[List[float]] = [[0.0, 0.0, 0.0] for _ in range(self.num_states)]
        discretize_fn = self.discretize
        step_fn = self._step_micro_env
        denom = float(max(1, episodes - 1))

        for ep in range(episodes):
            st_seed = ep % self.num_states
            t_b = st_seed % 3
            ec_b = (st_seed // 3) % 4
            m_b = st_seed // 12

            m = min(47.0, max(8.5, m_centers[m_b] + py_rng.uniform(-2.8, 2.8)))
            ec = min(7.5, max(0.7, ec_centers[ec_b] + py_rng.uniform(-0.35, 0.40)))
            t = min(36.0, max(12.0, t_centers[t_b] + py_rng.uniform(-2.0, 2.2)))

            progress = ep / denom
            epsilon = max(0.05, 0.45 * (1.0 - progress))
            alpha = max(alpha_min, alpha_init * (1.0 - 0.82 * progress))

            s_idx, _ = discretize_fn(m, ec, t)
            for _ in range(steps_per_episode):
                row = q_rows[s_idx]
                if py_rng.random() < epsilon:
                    action = py_rng.randint(0, 2)
                else:
                    if row[0] >= row[1] and row[0] >= row[2]:
                        action = 0
                    elif row[1] >= row[2]:
                        action = 1
                    else:
                        action = 2

                et_noise = py_rng.uniform(-0.06, 0.10)
                next_m, next_ec, next_t, reward = step_fn(m, ec, t, action, et_noise)
                next_s_idx, _ = discretize_fn(next_m, next_ec, next_t)

                nrow = q_rows[next_s_idx]
                max_next_q = (
                    nrow[0]
                    if (nrow[0] >= nrow[1] and nrow[0] >= nrow[2])
                    else (nrow[1] if nrow[1] >= nrow[2] else nrow[2])
                )
                td_target = reward + gamma * max_next_q
                row[action] += alpha * (td_target - row[action])

                m, ec, t, s_idx = next_m, next_ec, next_t, next_s_idx

        self.q_table = np.array(q_rows, dtype=np.float64)

    def recommend(
        self,
        moisture_pct: float,
        ec_ds_m: float,
        temperature_c: float,
    ) -> Dict[str, object]:
        state_idx, state_key = self.discretize(moisture_pct, ec_ds_m, temperature_c)
        q_row = self.q_table[state_idx]
        best_action = int(np.argmax(q_row))

        q_shifted = (q_row - float(np.max(q_row))) / 0.85
        exp_q = np.exp(q_shifted)
        probs = exp_q / float(np.sum(exp_q))
        confidence = float(probs[best_action])

        return {
            "recommended_action": best_action,
            "recommended_label": ACTION_LABELS[best_action],
            "state_key": state_key,
            "q_values": [round(float(v), 2) for v in q_row.tolist()],
            "confidence": round(confidence, 2),
        }


class AiInferenceRuntime:
    """
    Contenedor de estado del microservicio `/ai-service`.
    Entrena `HybridAnomalyDetector` y `TabularSoilRLAgent` una sola vez al iniciar el proceso.
    """

    def __init__(self, window_size: int = 24, rl_episodes: int = 2500, random_seed: int = 42) -> None:
        t0 = time.perf_counter()
        self.anomaly_detector = HybridAnomalyDetector(window_size=window_size, random_state=random_seed)
        self.rl_agent = TabularSoilRLAgent(episodes=rl_episodes, seed=random_seed)
        self.startup_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        self._stats_lock = threading.Lock()
        self.batches_evaluated: int = 0
        self.last_cycle_id: int = 0

    @staticmethod
    def _utc_timestamp_iso() -> str:
        now = datetime.now(timezone.utc)
        return now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

    @staticmethod
    def _validate_sensor_map(mapping: Any, field_name: str, node_id: str) -> Dict[str, float]:
        if not isinstance(mapping, dict):
            raise ValueError(f"El campo '{field_name}' del nodo '{node_id}' debe ser un objeto JSON.")
        out: Dict[str, float] = {}
        for var in VARIABLES:
            if var not in mapping:
                raise ValueError(f"Falta la variable '{var}' en '{field_name}' del nodo '{node_id}'.")
            val = mapping[var]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"Valor no numérico para '{var}' en '{field_name}' del nodo '{node_id}'.")
            out[var] = float(val)
        return out

    def evaluate_batch(self, request_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Valida `AiBatchEvaluationRequest` y evalúa los 5 nodos en un solo lote atómico,
        devolviendo `AiBatchEvaluationResponse` con el mismo `cycle_id`.
        """
        if not isinstance(request_data, dict):
            raise ValueError("El cuerpo de la solicitud debe ser un objeto JSON.")

        cycle_id = request_data.get("cycle_id")
        if isinstance(cycle_id, bool) or not isinstance(cycle_id, int) or cycle_id < 1:
            raise ValueError("El campo 'cycle_id' es obligatorio y debe ser un entero positivo (>= 1).")

        nodes = request_data.get("nodes")
        if not isinstance(nodes, list) or len(nodes) == 0:
            raise ValueError("El campo 'nodes' debe ser una lista no vacía de nodos.")

        t0 = time.perf_counter()
        decisions: List[Dict[str, Any]] = []

        for idx, item in enumerate(nodes):
            if not isinstance(item, dict):
                raise ValueError(f"El elemento nodes[{idx}] debe ser un objeto JSON.")
            node_id = str(item.get("node_id", "") or "").strip()
            if not node_id:
                raise ValueError(f"El elemento nodes[{idx}] carece de 'node_id'.")

            raw_map = self._validate_sensor_map(item.get("raw"), "raw", node_id)
            kalman_map = self._validate_sensor_map(item.get("kalman"), "kalman", node_id)
            innov_map = self._validate_sensor_map(item.get("innovations_z"), "innovations_z", node_id)

            anomaly = self.anomaly_detector.evaluate(
                node_id=node_id,
                raw=raw_map,
                kalman=kalman_map,
                innovations_z=innov_map,
            )
            rl_rec = self.rl_agent.recommend(
                moisture_pct=kalman_map["moisture_pct"],
                ec_ds_m=kalman_map["ec_ds_m"],
                temperature_c=kalman_map["temperature_c"],
            )

            decisions.append(
                {
                    "node_id": node_id,
                    "anomaly": anomaly,
                    "rl_recommendation": rl_rec,
                }
            )

        inference_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        with self._stats_lock:
            self.batches_evaluated += 1
            self.last_cycle_id = cycle_id

        return {
            "schema_version": SCHEMA_VERSION,
            "service": SERVICE_NAME,
            "cycle_id": cycle_id,
            "evaluated_at_utc": self._utc_timestamp_iso(),
            "inference_time_ms": inference_ms,
            "decisions": decisions,
        }

    def health_snapshot(self) -> Dict[str, Any]:
        with self._stats_lock:
            batches = self.batches_evaluated
            last_cycle = self.last_cycle_id
        return {
            "status": "healthy",
            "service": SERVICE_NAME,
            "device": DEVICE,
            "models_ready": True,
            "startup_ms": self.startup_ms,
            "batches_evaluated": batches,
            "last_cycle_id": last_cycle,
        }
