from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# Restricción estricta de hardware: 100% CPU (libera VRAM de RTX 3050 para WebGL 2)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

DEVICE: str = "cpu"
SAMPLING_INTERVAL_SEC: float = 3.0

SITE_NAME: str = "Valle Costero Agrícola - Huaral/Chancay"
SITE_LAT: float = -11.503806
SITE_LON: float = -77.300275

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


@dataclass(frozen=True)
class NodeProfile:
    """Perfil geoespacial e hidrofísico fijo de cada nodo IoT según schema_contract.md."""

    node_id: str
    name: str
    zone_profile: str
    lat: float
    lon: float
    x_norm: float
    z_norm: float
    elevation_m: float
    # Parámetros hidrofísicos de textura de suelo
    field_capacity_pct: float
    wilting_point_pct: float
    infiltration_factor: float
    et_exposure_factor: float
    leaching_efficiency: float
    capillary_salt_influx: float
    baseline_ph: float
    baseline_n: float
    baseline_p: float
    baseline_k: float
    init_moisture_pct: float
    init_ec_ds_m: float
    init_temp_offset_c: float


NODE_PROFILES: Tuple[NodeProfile, ...] = (
    NodeProfile(
        node_id="N1",
        name="Nodo Norte - Cabecera de Riego",
        zone_profile="Franco-arenoso bien drenado",
        lat=-11.503150,
        lon=-77.300650,
        x_norm=-0.42,
        z_norm=-0.65,
        elevation_m=145.4,
        field_capacity_pct=26.5,
        wilting_point_pct=10.5,
        infiltration_factor=1.22,
        et_exposure_factor=1.04,
        leaching_efficiency=0.88,
        capillary_salt_influx=0.10,
        baseline_ph=6.80,
        baseline_n=45.0,
        baseline_p=22.0,
        baseline_k=170.0,
        init_moisture_pct=27.4,
        init_ec_ds_m=2.28,
        init_temp_offset_c=-0.35,
    ),
    NodeProfile(
        node_id="N2",
        name="Nodo Este - Terraza Media",
        zone_profile="Franco-limoso fértil",
        lat=-11.503520,
        lon=-77.299580,
        x_norm=0.68,
        z_norm=-0.28,
        elevation_m=143.8,
        field_capacity_pct=31.5,
        wilting_point_pct=13.0,
        infiltration_factor=0.90,
        et_exposure_factor=0.94,
        leaching_efficiency=0.76,
        capillary_salt_influx=0.11,
        baseline_ph=6.72,
        baseline_n=54.5,
        baseline_p=26.8,
        baseline_k=192.0,
        init_moisture_pct=30.2,
        init_ec_ds_m=1.92,
        init_temp_offset_c=-0.50,
    ),
    NodeProfile(
        node_id="N3",
        name="Nodo Centro - Estación Matriz",
        zone_profile="Franco equilibrado",
        lat=-11.503806,
        lon=-77.300275,
        x_norm=0.00,
        z_norm=0.00,
        elevation_m=142.2,
        field_capacity_pct=29.0,
        wilting_point_pct=12.0,
        infiltration_factor=1.00,
        et_exposure_factor=1.00,
        leaching_efficiency=0.82,
        capillary_salt_influx=0.13,
        baseline_ph=6.86,
        baseline_n=48.2,
        baseline_p=23.5,
        baseline_k=178.0,
        init_moisture_pct=28.1,
        init_ec_ds_m=2.34,
        init_temp_offset_c=0.00,
    ),
    NodeProfile(
        node_id="N4",
        name="Nodo Oeste - Ladera Seca",
        zone_profile="Arenoso de rápida infiltración",
        lat=-11.504080,
        lon=-77.300960,
        x_norm=-0.70,
        z_norm=0.30,
        elevation_m=144.1,
        field_capacity_pct=21.5,
        wilting_point_pct=8.5,
        infiltration_factor=1.52,
        et_exposure_factor=1.24,
        leaching_efficiency=0.93,
        capillary_salt_influx=0.14,
        baseline_ph=7.08,
        baseline_n=36.5,
        baseline_p=18.2,
        baseline_k=149.0,
        init_moisture_pct=18.6,
        init_ec_ds_m=2.76,
        init_temp_offset_c=0.85,
    ),
    NodeProfile(
        node_id="N5",
        name="Nodo Sur - Bajo Acumulación Salina",
        zone_profile="Franco-arcilloso propenso a sales",
        lat=-11.504490,
        lon=-77.300050,
        x_norm=0.22,
        z_norm=0.72,
        elevation_m=139.6,
        field_capacity_pct=33.5,
        wilting_point_pct=15.0,
        infiltration_factor=0.68,
        et_exposure_factor=0.92,
        leaching_efficiency=0.68,
        capillary_salt_influx=0.38,
        baseline_ph=7.48,
        baseline_n=42.8,
        baseline_p=20.4,
        baseline_k=184.0,
        init_moisture_pct=25.8,
        init_ec_ds_m=3.58,
        init_temp_offset_c=0.30,
    ),
)

NODE_PROFILE_MAP: Dict[str, NodeProfile] = {p.node_id: p for p in NODE_PROFILES}

# Desviación estándar del ruido blanco gaussiano realista por canal de sensor IoT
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


@dataclass
class NodePhysicalState:
    """Estado físico verdadero continuo y banderas de perturbación de un nodo."""

    temperature_c: float
    moisture_pct: float
    ec_ds_m: float
    ph: float
    salinity_ppt: float
    nitrogen_mg_kg: float
    phosphorus_mg_kg: float
    potassium_mg_kg: float
    # Masa efectiva de sales solubles en zona radicular (acopla EC inversamente con humedad)
    soluble_salt_mass: float
    # Modos de falla/perturbación activa ("none" | "sensor_spike" | "salinity_shock")
    fault_mode: str = "none"
    fault_remaining_cycles: int = 0
    spike_channel: str = "moisture_pct"
    spike_sign: float = 1.0

    def to_clean_dict(self) -> Dict[str, float]:
        return {
            "temperature_c": round(self.temperature_c, 2),
            "moisture_pct": round(self.moisture_pct, 2),
            "ec_ds_m": round(self.ec_ds_m, 2),
            "ph": round(self.ph, 2),
            "salinity_ppt": round(self.salinity_ppt, 2),
            "nitrogen_mg_kg": round(self.nitrogen_mg_kg, 1),
            "phosphorus_mg_kg": round(self.phosphorus_mg_kg, 1),
            "potassium_mg_kg": round(self.potassium_mg_kg, 1),
        }


@dataclass
class SiteEnvironment:
    """Condiciones meteorológicas instantáneas del valle costero."""

    ambient_temp_c: float
    solar_irradiance_w_m2: float
    evapotranspiration_mm_h: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": SITE_NAME,
            "lat": SITE_LAT,
            "lon": SITE_LON,
            "ambient_temp_c": round(self.ambient_temp_c, 2),
            "solar_irradiance_w_m2": round(self.solar_irradiance_w_m2, 1),
            "evapotranspiration_mm_h": round(self.evapotranspiration_mm_h, 3),
        }


def compute_stress_index(moisture_pct: float, ec_ds_m: float, temperature_c: float) -> float:
    """
    Calcula el índice biofísico integrado de estrés edáfico en [0.0, 1.0]
    combinando potencial matricial (déficit hídrico / saturación), potencial osmótico (EC)
    y estrés térmico radicular.
    """
    # 1. Estrés hídrico (óptimo agronómico entre 24% y 34% volumétrico)
    if 24.0 <= moisture_pct <= 34.0:
        hydric_stress = 0.0
    elif moisture_pct < 24.0:
        hydric_stress = min(1.0, ((24.0 - moisture_pct) / 14.5) ** 1.25)
    else:
        # Exceso hídrico / hipoxia radicular por encima de 34%
        hydric_stress = min(0.85, ((moisture_pct - 34.0) / 13.5) ** 1.35)

    # 2. Estrés osmótico / salino (cultivos costeros sensibles-moderados: umbral ~2.0 dS/m)
    if ec_ds_m <= 1.8:
        saline_stress = 0.0
    else:
        saline_stress = min(1.0, ((ec_ds_m - 1.8) / 3.4) ** 1.20)

    # 3. Estrés térmico radicular (óptimo 18 °C – 27.5 °C)
    if 18.0 <= temperature_c <= 27.5:
        thermal_stress = 0.0
    elif temperature_c > 27.5:
        thermal_stress = min(1.0, ((temperature_c - 27.5) / 9.5) ** 1.2)
    else:
        thermal_stress = min(1.0, ((18.0 - temperature_c) / 10.0) ** 1.2)

    weighted = 0.44 * hydric_stress + 0.43 * saline_stress + 0.13 * thermal_stress
    # Si un factor individual es crítico (ej. shock salino severo o sequía extrema), domina la fisiología
    dominant = 0.88 * max(hydric_stress, saline_stress, 0.80 * thermal_stress)
    stress = max(weighted, dominant * 0.72 + weighted * 0.28)
    return float(round(min(1.0, max(0.0, stress)), 2))


class CoastalSoilPhysicsSimulator:
    """
    Simulador físico acoplado del agroecosistema costero Huaral/Chancay.
    Integra ciclo diurno solar/ET, balance hídrico por textura, concentración salina
    inversamente proporcional a la humedad, lixiviación profunda y dinámica NPK.
    """

    def __init__(self, seed: int = 2026) -> None:
        self.rng = np.random.default_rng(seed)
        # Hora solar inicial: 11.25 h (mañana soleada costera típica)
        self.sim_solar_hour: float = 11.25
        # Cada ciclo de 3.0 s avanza 3.0 minutos de dinámica biofísica acelerada suave
        self.sim_minutes_per_step: float = 3.0
        self.cycle_count: int = 0
        self.states: Dict[str, NodePhysicalState] = {}
        self._initialize_nodes()

    def _initialize_nodes(self) -> None:
        env = self.compute_environment(self.sim_solar_hour)
        for profile in NODE_PROFILES:
            init_temp = (
                env.ambient_temp_c
                + profile.init_temp_offset_c
                + 0.0032 * env.solar_irradiance_w_m2 * (1.0 - 0.009 * profile.init_moisture_pct)
            )
            eff_moisture = max(profile.init_moisture_pct, 10.0)
            soluble_salt_mass = profile.init_ec_ds_m * eff_moisture
            init_salinity = 0.64 * profile.init_ec_ds_m
            self.states[profile.node_id] = NodePhysicalState(
                temperature_c=float(init_temp),
                moisture_pct=float(profile.init_moisture_pct),
                ec_ds_m=float(profile.init_ec_ds_m),
                ph=float(profile.baseline_ph),
                salinity_ppt=float(init_salinity),
                nitrogen_mg_kg=float(profile.baseline_n),
                phosphorus_mg_kg=float(profile.baseline_p),
                potassium_mg_kg=float(profile.baseline_k),
                soluble_salt_mass=float(soluble_salt_mass),
            )

    @staticmethod
    def compute_environment(solar_hour: float) -> SiteEnvironment:
        """
        Modelo meteorológico diurno continuo del valle costero de Huaral/Chancay:
        - Irradiancia solar pico ~845 W/m² al mediodía solar (6:00 a 18:15).
        - Temperatura ambiente con rezago térmico vespertino (mín ~17.8 °C a las 05:30, máx ~27.4 °C a las 14:30).
        - Evapotranspiración de referencia Penman-Monteith simplificada (mm/h).
        """
        h = solar_hour % 24.0
        if 5.75 <= h <= 18.25:
            day_frac = (h - 5.75) / 12.5
            irradiance = 845.0 * math.sin(math.pi * day_frac) ** 1.28
        else:
            irradiance = 0.0

        # Onda térmica diurna con pico a las 14.5 h
        temp_wave = math.sin(2.0 * math.pi * (h - 8.5) / 24.0)
        ambient_temp = 22.6 + 4.75 * temp_wave

        # Evapotranspiración horaria acoplada a radiación y déficit térmico
        et_mm_h = (
            0.045
            + 0.00051 * irradiance
            + 0.011 * max(0.0, ambient_temp - 18.0)
        )
        return SiteEnvironment(
            ambient_temp_c=float(ambient_temp),
            solar_irradiance_w_m2=float(max(0.0, irradiance)),
            evapotranspiration_mm_h=float(max(0.03, et_mm_h)),
        )

    def inject_fault(self, node_id: str, fault_mode: str) -> bool:
        """
        Activa o limpia una falla simulada en un nodo específico:
        - "sensor_spike": picos eléctricos espurios en lecturas raw sin alterar la física real.
        - "salinity_shock": intrusión salina aguda real en la solución del suelo.
        - "clear": restaura modo nominal de sensores.
        """
        if node_id not in self.states:
            return False
        st = self.states[node_id]
        mode = fault_mode.strip().lower()
        if mode == "clear":
            st.fault_mode = "none"
            st.fault_remaining_cycles = 0
            return True
        if mode == "sensor_spike":
            st.fault_mode = "sensor_spike"
            st.fault_remaining_cycles = 5
            channels = ("moisture_pct", "temperature_c", "ec_ds_m", "ph")
            st.spike_channel = str(channels[int(self.rng.integers(0, len(channels)))])
            st.spike_sign = 1.0 if float(self.rng.random()) >= 0.35 else -1.0
            return True
        if mode == "salinity_shock":
            st.fault_mode = "salinity_shock"
            st.fault_remaining_cycles = 4
            # Inyección física inmediata de salmuera capilar/intrusion salina acoplada
            eff_moisture = max(st.moisture_pct, 10.0)
            target_shock_ec = max(st.ec_ds_m + 1.85, 4.65)
            st.soluble_salt_mass = target_shock_ec * eff_moisture
            st.ec_ds_m = min(9.2, target_shock_ec)
            st.salinity_ppt = round(0.64 * st.ec_ds_m, 3)
            st.ph = min(8.18, st.ph + 0.24)
            return True
        return False

    @staticmethod
    def _advance_node_physics(
        profile: NodeProfile,
        state: NodePhysicalState,
        action: int,
        env: SiteEnvironment,
        dt_minutes: float,
    ) -> NodePhysicalState:
        """
        Integra un paso determinista de tiempo `dt_minutes` sobre una copia del estado físico.
        Reutilizado tanto para la simulación paso a paso como para la proyección `forecast_30m`.
        """
        dt_hours = dt_minutes / 60.0
        scale = dt_minutes / 3.0  # Escala normalizada respecto al paso base de 3 min simulados

        moisture = state.moisture_pct
        salt_mass = state.soluble_salt_mass
        temp = state.temperature_c
        ph = state.ph
        salinity = state.salinity_ppt
        n_val = state.nitrogen_mg_kg
        p_val = state.phosphorus_mg_kg
        k_val = state.potassium_mg_kg

        # 1. Pérdida por evapotranspiración (concentra sales porque se evapora agua pura)
        avail_frac = max(0.12, min(1.15, (moisture - 7.5) / (profile.field_capacity_pct - 7.5)))
        et_loss_pct = (0.34 * env.evapotranspiration_mm_h * profile.et_exposure_factor * avail_frac) * scale

        # 2. Drenaje gravitacional cuando supera capacidad de campo
        excess_water = max(0.0, moisture - profile.field_capacity_pct)
        drainage_pct = (0.14 * excess_water * profile.infiltration_factor) * scale

        # 3. Aporte de riego según acción de control
        if action == 1:
            # Riego ligero de mantenimiento hídrico (alta eficiencia, sin percolación profunda)
            irrigation_gain_pct = 1.68 * scale / (0.82 + 0.18 * profile.infiltration_factor)
            deep_leach_fraction = 0.008 * profile.leaching_efficiency * scale
            irrigation_salt_addition = 0.06 * scale  # Trazas minerales normales del agua de canal
        elif action == 2:
            # Riego pesado de lavado salino (lámina de sobre-riego para lixiviar sales del bulbo)
            irrigation_gain_pct = 3.15 * scale / (0.80 + 0.20 * profile.infiltration_factor)
            deep_leach_fraction = (0.115 * profile.leaching_efficiency + 0.008 * excess_water) * scale
            irrigation_salt_addition = 0.02 * scale
        else:
            irrigation_gain_pct = 0.0
            # Si había exceso de agua previo drenando, arrastra una fracción menor de sales
            deep_leach_fraction = (0.012 * excess_water * profile.leaching_efficiency) * scale
            irrigation_salt_addition = 0.0

        next_moisture = moisture - et_loss_pct - drainage_pct + irrigation_gain_pct
        next_moisture = float(min(48.0, max(8.0, next_moisture)))

        # 4. Dinámica acoplada de masa salina y Conductividad Eléctrica (EC inversamente acoplada a humedad)
        # Ascenso capilar salino costero aumenta cuando el suelo está más seco y cálido
        dryness_pull = max(0.25, 1.35 - next_moisture / 32.0)
        capillary_influx = profile.capillary_salt_influx * dryness_pull * (0.65 + 0.85 * env.evapotranspiration_mm_h) * scale

        if state.fault_mode == "salinity_shock" and state.fault_remaining_cycles > 0:
            capillary_influx += 3.4 * scale

        next_salt_mass = salt_mass + capillary_influx + irrigation_salt_addition
        next_salt_mass *= max(0.65, 1.0 - deep_leach_fraction)
        next_salt_mass = float(min(320.0, max(12.0, next_salt_mass)))

        eff_moisture = max(next_moisture, 10.5)
        target_ec = next_salt_mass / eff_moisture
        # Relajación suave de equilibrio en el sensor de poros
        alpha_ec = min(1.0, 0.72 * scale)
        next_ec = state.ec_ds_m + alpha_ec * (target_ec - state.ec_ds_m)
        next_ec = float(min(9.50, max(0.45, next_ec)))
        # Re-sincronizar masa salina con límites físicos
        next_salt_mass = next_ec * eff_moisture

        # 5. Salinidad total disuelta (ppt) acoplada estequiométricamente a EC (~0.64 * EC)
        temp_ion_factor = 1.0 + 0.0025 * (temp - 25.0)
        target_salinity = 0.64 * next_ec * temp_ion_factor
        alpha_sal = min(1.0, 0.78 * scale)
        next_salinity = salinity + alpha_sal * (target_salinity - salinity)
        next_salinity = float(min(6.40, max(0.28, next_salinity)))

        # 6. Temperatura edáfica con inercia térmica dependiente del contenido volumétrico de agua
        radiative_heating = 0.0044 * env.solar_irradiance_w_m2 * (1.0 - 0.0105 * next_moisture)
        evap_cooling = 0.95 * env.evapotranspiration_mm_h * (next_moisture / 30.0)
        irrig_cooling = 0.55 if action == 1 else (1.25 if action == 2 else 0.0)
        target_temp = env.ambient_temp_c + profile.init_temp_offset_c + radiative_heating - evap_cooling - irrig_cooling
        # Mayor humedad => mayor capacidad calorífica => respuesta térmica más amortiguada
        thermal_alpha = min(0.65, (0.20 / (0.75 + 0.022 * next_moisture)) * scale)
        next_temp = temp + thermal_alpha * (target_temp - temp)
        next_temp = float(min(43.0, max(9.0, next_temp)))

        # 7. pH amortiguado (6.0 – 8.2): alcalinidad salina costera vs neutralización por lavado
        saline_alkalinity_shift = 0.11 * (next_ec - 2.2)
        leach_neutralization = -0.14 if action == 2 else (-0.03 if action == 1 else 0.0)
        target_ph = profile.baseline_ph + saline_alkalinity_shift + leach_neutralization
        target_ph = min(8.18, max(6.05, target_ph))
        next_ph = ph + min(0.45, 0.09 * scale) * (target_ph - ph)
        next_ph = float(min(8.20, max(6.00, next_ph)))

        # 8. Dinámica NPK (mg/kg): absorción radicular diurna, mineralización orgánica y lixiviación de nitratos
        photo_factor = 0.35 + 0.65 * (env.solar_irradiance_w_m2 / 845.0)
        moisture_bio_factor = max(0.2, 1.0 - abs(next_moisture - 28.5) / 25.0)

        n_uptake = 0.055 * photo_factor * moisture_bio_factor * scale
        p_uptake = 0.020 * photo_factor * moisture_bio_factor * scale
        k_uptake = 0.110 * photo_factor * moisture_bio_factor * scale

        # Mineralización suave de materia orgánica hacia línea base fértil del lote
        n_mineral = 0.048 * max(0.0, (profile.baseline_n + 4.0 - n_val) / 14.0) * moisture_bio_factor * scale
        p_mineral = 0.018 * max(0.0, (profile.baseline_p + 2.5 - p_val) / 10.0) * moisture_bio_factor * scale
        k_mineral = 0.095 * max(0.0, (profile.baseline_k + 8.0 - k_val) / 25.0) * moisture_bio_factor * scale

        # El riego profundo excesivo lixivia nitratos (NO3-) altamente móviles y algo de potasio (K+)
        n_leach = (0.42 * profile.leaching_efficiency * scale) if action == 2 else (0.03 * drainage_pct)
        p_leach = (0.03 * profile.leaching_efficiency * scale) if action == 2 else 0.0
        k_leach = (0.55 * profile.leaching_efficiency * scale) if action == 2 else (0.05 * drainage_pct)

        next_n = float(min(95.0, max(12.0, n_val - n_uptake + n_mineral - n_leach)))
        next_p = float(min(55.0, max(6.0, p_val - p_uptake + p_mineral - p_leach)))
        next_k = float(min(280.0, max(65.0, k_val - k_uptake + k_mineral - k_leach)))

        next_rem = max(0, state.fault_remaining_cycles - 1) if dt_minutes <= 3.5 else 0
        next_mode = state.fault_mode if next_rem > 0 else "none"

        return NodePhysicalState(
            temperature_c=next_temp,
            moisture_pct=next_moisture,
            ec_ds_m=next_ec,
            ph=next_ph,
            salinity_ppt=next_salinity,
            nitrogen_mg_kg=next_n,
            phosphorus_mg_kg=next_p,
            potassium_mg_kg=next_k,
            soluble_salt_mass=next_salt_mass,
            fault_mode=next_mode,
            fault_remaining_cycles=next_rem,
            spike_channel=state.spike_channel,
            spike_sign=state.spike_sign,
        )

    def _generate_raw_reading(self, state: NodePhysicalState) -> Dict[str, float]:
        """
        Genera la lectura cruda (`raw`) del nodo sumando ruido gaussiano por canal y,
        si corresponde, picos espurios de hardware (`sensor_spike` o micro-glitch ocasional).
        """
        raw: Dict[str, float] = {
            "temperature_c": state.temperature_c + float(self.rng.normal(0.0, SENSOR_NOISE_STD["temperature_c"])),
            "moisture_pct": state.moisture_pct + float(self.rng.normal(0.0, SENSOR_NOISE_STD["moisture_pct"])),
            "ec_ds_m": state.ec_ds_m + float(self.rng.normal(0.0, SENSOR_NOISE_STD["ec_ds_m"])),
            "ph": state.ph + float(self.rng.normal(0.0, SENSOR_NOISE_STD["ph"])),
            "salinity_ppt": state.salinity_ppt + float(self.rng.normal(0.0, SENSOR_NOISE_STD["salinity_ppt"])),
            "nitrogen_mg_kg": state.nitrogen_mg_kg + float(self.rng.normal(0.0, SENSOR_NOISE_STD["nitrogen_mg_kg"])),
            "phosphorus_mg_kg": state.phosphorus_mg_kg + float(self.rng.normal(0.0, SENSOR_NOISE_STD["phosphorus_mg_kg"])),
            "potassium_mg_kg": state.potassium_mg_kg + float(self.rng.normal(0.0, SENSOR_NOISE_STD["potassium_mg_kg"])),
        }

        # Falla inyectada explícitamente desde /api/control ("sensor_spike")
        if state.fault_mode == "sensor_spike":
            ch = state.spike_channel
            sign = state.spike_sign
            spike_magnitudes = {
                "moisture_pct": 16.5,
                "temperature_c": 10.8,
                "ec_ds_m": 3.45,
                "ph": 1.65,
            }
            raw[ch] += sign * spike_magnitudes.get(ch, 10.0)
        # Evento esporádico suave de interferencia electromagnética ADC (0.6% prob. tras ciclo 8)
        elif self.cycle_count > 8 and float(self.rng.random()) < 0.006:
            glitch_ch = ("temperature_c", "moisture_pct", "ph")[int(self.rng.integers(0, 3))]
            glitch_sign = 1.0 if float(self.rng.random()) >= 0.4 else -1.0
            glitch_amp = {"temperature_c": 6.2, "moisture_pct": 11.4, "ph": 1.15}[glitch_ch]
            raw[glitch_ch] += glitch_sign * glitch_amp

        return {
            "temperature_c": round(max(-5.0, min(65.0, raw["temperature_c"])), 2),
            "moisture_pct": round(max(0.5, min(75.0, raw["moisture_pct"])), 2),
            "ec_ds_m": round(max(0.05, min(16.0, raw["ec_ds_m"])), 2),
            "ph": round(max(3.5, min(10.5, raw["ph"])), 2),
            "salinity_ppt": round(max(0.02, min(11.0, raw["salinity_ppt"])), 2),
            "nitrogen_mg_kg": round(max(1.0, min(150.0, raw["nitrogen_mg_kg"])), 1),
            "phosphorus_mg_kg": round(max(0.5, min(95.0, raw["phosphorus_mg_kg"])), 1),
            "potassium_mg_kg": round(max(10.0, min(420.0, raw["potassium_mg_kg"])), 1),
        }

    def forecast_node_30m(self, node_id: str, base_estimate: Optional[Dict[str, float]] = None) -> Dict[str, object]:
        """
        Proyección física determinista a +30 minutos (`horizon_minutes = 30`) asumiendo
        régimen pasivo (`action = 0`) bajo la curva solar diurna proyectada.
        """
        profile = NODE_PROFILE_MAP[node_id]
        true_st = self.states[node_id]

        if base_estimate is not None:
            eff_m = max(float(base_estimate["moisture_pct"]), 10.5)
            sim_state = NodePhysicalState(
                temperature_c=float(base_estimate["temperature_c"]),
                moisture_pct=float(base_estimate["moisture_pct"]),
                ec_ds_m=float(base_estimate["ec_ds_m"]),
                ph=float(base_estimate["ph"]),
                salinity_ppt=float(base_estimate["salinity_ppt"]),
                nitrogen_mg_kg=float(base_estimate["nitrogen_mg_kg"]),
                phosphorus_mg_kg=float(base_estimate["phosphorus_mg_kg"]),
                potassium_mg_kg=float(base_estimate["potassium_mg_kg"]),
                soluble_salt_mass=float(base_estimate["ec_ds_m"]) * eff_m,
            )
        else:
            sim_state = NodePhysicalState(
                temperature_c=true_st.temperature_c,
                moisture_pct=true_st.moisture_pct,
                ec_ds_m=true_st.ec_ds_m,
                ph=true_st.ph,
                salinity_ppt=true_st.salinity_ppt,
                nitrogen_mg_kg=true_st.nitrogen_mg_kg,
                phosphorus_mg_kg=true_st.phosphorus_mg_kg,
                potassium_mg_kg=true_st.potassium_mg_kg,
                soluble_salt_mass=true_st.soluble_salt_mass,
            )

        # Integra 10 sub-pasos de 3 minutos (= +30 minutos exactos) con evolución solar diurna
        future_hour = self.sim_solar_hour
        for _ in range(10):
            future_hour = (future_hour + (3.0 / 60.0)) % 24.0
            future_env = self.compute_environment(future_hour)
            sim_state = self._advance_node_physics(
                profile=profile,
                state=sim_state,
                action=0,
                env=future_env,
                dt_minutes=3.0,
            )

        projected_stress = compute_stress_index(
            moisture_pct=sim_state.moisture_pct,
            ec_ds_m=sim_state.ec_ds_m,
            temperature_c=sim_state.temperature_c,
        )
        return {
            "horizon_minutes": 30,
            "temperature_c": round(sim_state.temperature_c, 2),
            "moisture_pct": round(sim_state.moisture_pct, 2),
            "ec_ds_m": round(sim_state.ec_ds_m, 2),
            "ph": round(sim_state.ph, 2),
            "salinity_ppt": round(sim_state.salinity_ppt, 2),
            "stress_index": projected_stress,
        }

    def step(self, applied_actions: Dict[str, int]) -> Tuple[SiteEnvironment, Dict[str, Dict[str, float]]]:
        """
        Avanza un ciclo completo de muestreo (3.0 s tiempo real), actualizando el entorno
        meteorológico, los 5 estados acoplados del suelo y devolviendo lecturas `raw`.
        """
        self.cycle_count += 1
        self.sim_solar_hour = (self.sim_solar_hour + (self.sim_minutes_per_step / 60.0)) % 24.0
        env = self.compute_environment(self.sim_solar_hour)

        raw_by_node: Dict[str, Dict[str, float]] = {}
        for profile in NODE_PROFILES:
            nid = profile.node_id
            prev_state = self.states[nid]
            # Si había falla activa, generamos raw con el contador vigente antes de decrementar al final del paso
            was_fault_mode = prev_state.fault_mode
            was_fault_rem = prev_state.fault_remaining_cycles

            action = int(applied_actions.get(nid, 0))
            next_state = self._advance_node_physics(
                profile=profile,
                state=prev_state,
                action=action,
                env=env,
                dt_minutes=self.sim_minutes_per_step,
            )
            self.states[nid] = next_state

            # Para que una falla sensor_spike dure exactamente los ciclos programados incluyendo el primero:
            if was_fault_mode == "sensor_spike" and was_fault_rem > 0:
                temp_view = NodePhysicalState(
                    temperature_c=next_state.temperature_c,
                    moisture_pct=next_state.moisture_pct,
                    ec_ds_m=next_state.ec_ds_m,
                    ph=next_state.ph,
                    salinity_ppt=next_state.salinity_ppt,
                    nitrogen_mg_kg=next_state.nitrogen_mg_kg,
                    phosphorus_mg_kg=next_state.phosphorus_mg_kg,
                    potassium_mg_kg=next_state.potassium_mg_kg,
                    soluble_salt_mass=next_state.soluble_salt_mass,
                    fault_mode="sensor_spike",
                    fault_remaining_cycles=was_fault_rem,
                    spike_channel=next_state.spike_channel,
                    spike_sign=next_state.spike_sign,
                )
                raw_by_node[nid] = self._generate_raw_reading(temp_view)
            else:
                raw_by_node[nid] = self._generate_raw_reading(next_state)

        return env, raw_by_node

    def get_initial_clean_states(self) -> Dict[str, Dict[str, float]]:
        """Devuelve el estado físico inicial limpio por nodo para inicializar el banco de Kalman."""
        return {nid: st.to_clean_dict() for nid, st in self.states.items()}
