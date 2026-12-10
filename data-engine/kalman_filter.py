from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

# Ejecución estricta en CPU
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from physics_model import NODE_PROFILES, VARIABLES

DEVICE: str = "cpu"

# Calibración (Q: varianza de proceso, R: varianza de medición) por variable edáfica
# Diseñada para filtrar ruido gaussiano de sensores sin introducir retardo de fase apreciable.
KALMAN_QR_CONFIG: Dict[str, Tuple[float, float]] = {
    "temperature_c": (0.0140, 0.0400),
    "moisture_pct": (0.0950, 0.2704),
    "ec_ds_m": (0.0042, 0.004225),
    "ph": (0.0005, 0.001225),
    "salinity_ppt": (0.0018, 0.001764),
    "nitrogen_mg_kg": (0.0650, 0.3600),
    "phosphorus_mg_kg": (0.0220, 0.1024),
    "potassium_mg_kg": (0.2800, 1.8225),
}

VARIABLE_DECIMALS: Dict[str, int] = {
    "temperature_c": 2,
    "moisture_pct": 2,
    "ec_ds_m": 2,
    "ph": 2,
    "salinity_ppt": 2,
    "nitrogen_mg_kg": 1,
    "phosphorus_mg_kg": 1,
    "potassium_mg_kg": 1,
}


@dataclass
class ScalarKalmanFilter1D:
    """
    Filtro de Kalman escalar 1D con compuerta robusta de innovación (Huber-like gating)
    para amortiguar picos espurios de hardware mientras sigue transiciones físicas reales.
    """

    q_var: float
    r_var: float
    x_est: float = 0.0
    p_cov: float = 1.0
    initialized: bool = False

    def reset(self, initial_value: float, initial_cov: Optional[float] = None) -> None:
        self.x_est = float(initial_value)
        self.p_cov = float(initial_cov if initial_cov is not None else self.r_var)
        self.initialized = True

    def step(
        self,
        measurement: float,
        allow_fast_physical_shift: bool = False,
    ) -> Tuple[float, float]:
        """
        Ejecuta Predict + Update para una medición escalar `measurement`.
        Retorna `(estado_filtrado, innovacion_normalizada_z)`.
        """
        z = float(measurement)
        if not self.initialized:
            self.x_est = z
            self.p_cov = self.r_var
            self.initialized = True
            return self.x_est, 0.0

        # 1. Predicción de estado y covarianza
        q_eff = self.q_var * (18.0 if allow_fast_physical_shift else 1.0)
        x_pred = self.x_est
        p_pred = self.p_cov + q_eff

        # 2. Innovación respecto a incertidumbre nominal del filtro
        innovation = z - x_pred
        nominal_s = (self.p_cov + self.q_var) + self.r_var
        norm_innovation = innovation / math.sqrt(max(1e-9, nominal_s))

        # 3. Compuerta robusta ante outliers de hardware no correlacionados físicamente:
        # Si |z_innov| > 3.8 y no hay acoplamiento físico multi-canal, infla R_eff para proteger x_est.
        abs_z = abs(norm_innovation)
        if (not allow_fast_physical_shift) and abs_z > 3.8:
            r_eff = self.r_var * ((abs_z / 1.15) ** 2.8)
        else:
            r_eff = self.r_var

        # 4. Ganancia de Kalman y actualización a posteriori
        kalman_gain = p_pred / (p_pred + r_eff)
        self.x_est = x_pred + kalman_gain * innovation
        self.p_cov = (1.0 - kalman_gain) * p_pred

        return self.x_est, float(norm_innovation)


class MultiNodeKalmanBank:
    """
    Banco completo de Filtros de Kalman 1D independientes (5 nodos × 8 variables = 40 filtros).
    """

    def __init__(self, initial_states: Optional[Dict[str, Dict[str, float]]] = None) -> None:
        self.filters: Dict[str, Dict[str, ScalarKalmanFilter1D]] = {}
        for profile in NODE_PROFILES:
            nid = profile.node_id
            self.filters[nid] = {}
            for var_name in VARIABLES:
                q_val, r_val = KALMAN_QR_CONFIG[var_name]
                kf = ScalarKalmanFilter1D(q_var=q_val, r_var=r_val)
                if initial_states and nid in initial_states and var_name in initial_states[nid]:
                    kf.reset(initial_states[nid][var_name], initial_cov=r_val * 0.5)
                self.filters[nid][var_name] = kf

    def _is_coupled_saline_transition(self, node_id: str, raw_reading: Dict[str, float]) -> bool:
        """
        Verifica si un salto brusco en EC y Salinidad obedece a la ley estequiométrica física
        (`salinity_ppt ≈ 0.64 * ec_ds_m`) dentro de rangos biofísicos válidos, distinguiendo
        un shock salino real en el suelo frente a un pico eléctrico aislado de sensor.
        """
        ec_kf = self.filters[node_id]["ec_ds_m"]
        if not ec_kf.initialized:
            return False

        raw_ec = float(raw_reading["ec_ds_m"])
        raw_sal = float(raw_reading["salinity_ppt"])
        ec_jump = abs(raw_ec - ec_kf.x_est)

        if ec_jump < 0.45:
            return False
        if not (0.3 <= raw_ec <= 10.5 and 0.15 <= raw_sal <= 7.0):
            return False

        expected_sal = 0.64 * raw_ec
        stoich_error = abs(raw_sal - expected_sal)
        return stoich_error <= 0.24

    def update_node(
        self,
        node_id: str,
        raw_reading: Dict[str, float],
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """
        Filtra las 8 mediciones crudas de un nodo y retorna:
        - `kalman_dict`: estimaciones filtradas redondeadas según contrato.
        - `innovations_z`: residuos normalizados de innovación por variable.
        """
        coupled_saline_shift = self._is_coupled_saline_transition(node_id, raw_reading)

        kalman_out: Dict[str, float] = {}
        innovations_z: Dict[str, float] = {}

        node_bank = self.filters[node_id]
        for var_name in VARIABLES:
            allow_fast = coupled_saline_shift and var_name in ("ec_ds_m", "salinity_ppt", "ph")
            est, z_innov = node_bank[var_name].step(
                measurement=raw_reading[var_name],
                allow_fast_physical_shift=allow_fast,
            )
            decimals = VARIABLE_DECIMALS[var_name]
            kalman_out[var_name] = round(est, decimals)
            innovations_z[var_name] = round(z_innov, 3)

        return kalman_out, innovations_z

    def get_node_estimates(self, node_id: str) -> Dict[str, float]:
        """Devuelve el último vector estimado por Kalman para el nodo."""
        node_bank = self.filters[node_id]
        return {
            var_name: round(node_bank[var_name].x_est, VARIABLE_DECIMALS[var_name])
            for var_name in VARIABLES
        }
