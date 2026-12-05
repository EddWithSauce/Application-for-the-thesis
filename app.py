import time
from datetime import datetime, timezone
import pandas as pd
import streamlit as st
from supabase import create_client, Client
from eat_system_pipeline import EATSystemPipeline

st.set_page_config(
    page_title="EAT System Dashboard",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ESP_ONLINE_THRESHOLD_SEC = 15
MIN_MOTOR_DELAY_US = 350

if "batch_results" not in st.session_state:
    st.session_state.batch_results = None
if "telemetry_history" not in st.session_state:
    st.session_state.telemetry_history = pd.DataFrame(
        columns=["Temperature (°C)", "Moisture (%)", "Heater PWM (%)", "Fan PWM (%)"]
    )
if "last_esp_ts" not in st.session_state:
    st.session_state.last_esp_ts = None


@st.cache_resource
def load_ai_core():
    return EATSystemPipeline()


@st.cache_resource
def init_supabase() -> Client:
    url = st.secrets["SUPABASE_URL"]
    key = st.secrets["SUPABASE_KEY"]
    return create_client(url, key)


pipeline = load_ai_core()
supabase = init_supabase()


def fetch_device_state() -> dict | None:
    try:
        res = supabase.table("device_state").select("*").eq("id", 1).single().execute()
        return res.data
    except Exception as e:
        st.error(f"Supabase read error: {e}")
        return None


def is_esp_online(state: dict | None) -> tuple[bool, float | None]:
    if not state or not state.get("esp_updated_at"):
        return False, None
    try:
        ts = pd.to_datetime(state["esp_updated_at"], utc=True)
        age_sec = (datetime.now(timezone.utc) - ts.to_pydatetime()).total_seconds()
        return age_sec <= ESP_ONLINE_THRESHOLD_SEC, max(0.0, age_sec)
    except Exception:
        return False, None


def send_cloud_command(
    system_mode: str,
    heater_pwm: int = 0,
    fan_pwm: int = 0,
    motor_speed: int = 0,
    motor_dir: int = 1,
) -> bool:
    h_pct = max(0, min(100, int(round(heater_pwm))))
    f_pct = max(0, min(100, int(round(fan_pwm))))
    m_spd = 0 if int(motor_speed) <= 0 else max(MIN_MOTOR_DELAY_US, int(motor_speed))
    m_dir = 1 if int(motor_dir) else 0

    payload = {
        "system_mode": system_mode,
        "heater_pwm": h_pct,
        "fan_pwm": f_pct,
        "motor_speed": m_spd,
        "motor_dir": m_dir,
        "cmd_seq": int(time.time() * 1000),
        "cmd_updated_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        supabase.table("device_state").update(payload).eq("id", 1).execute()
        return True
    except Exception as e:
        st.error(f"Failed to send command to Supabase: {e}")
        return False


def log_batch_to_supabase(inputs: dict, results: dict):
    record = {
        "feedstock_type": inputs["Feedstock"],
        "initial_mass_kg": inputs["Mass_kg"],
        "initial_moisture_pct": inputs["Moisture_pct"],
        "initial_load_a": inputs["Load_A"],
        "target_crop": inputs["Crop"],
        "soil_type": inputs["Soil"],
        "est_time_min": results["Est_Batch_Time_Min"],
        "est_yield_kg": results["Est_Final_Mass_kg"],
        "npk_profile": results["NPK_Profile"],
        "rec_dose_g": results["Rec_Dose_g"],
        "apply_freq_days": results["Apply_Freq_Days"],
        "compat_score_pct": results["Compatibility_Score"],
    }
    try:
        supabase.table("batch_history").insert(record).execute()
    except Exception as e:
        st.error(f"Failed to log batch to Supabase: {e}")


def format_motor_label(speed: int, direction: int) -> str:
    if speed <= 0:
        return "Stopped / Thermal Rest"
    dir_txt = "Forward" if direction == 1 else "Reverse (Jam Clear)"
    return f"{dir_txt} (M:{speed})"


st.title("EAT System: Master Control Dashboard")
st.markdown("Embedded Automated Thermophilic Bio-Fertilizer Pipeline — **ESP32 Edge AI + Cloud Telemetry**")

tab_dashboard, tab_diag, tab_logs = st.tabs([
    "Live Dashboard",
    "Hardware Diagnostics",
    "Batch History Logs",
])


@st.fragment(run_every="3s")
def render_live_monitor():
    state = fetch_device_state()
    online, age_sec = is_esp_online(state)

    if not state:
        st.error("Unable to reach Supabase `device_state` table.")
        return

    esp_status = str(state.get("esp_status") or "IDLE")
    curr_temp = float(state.get("temp_c", 0.0))
    curr_amb = float(state.get("amb_temp_c", 0.0))
    curr_moist = float(state.get("moisture_percent", 0.0))
    curr_load = float(state.get("current_amps", 0.0))
    curr_co2 = int(state.get("co2_ppm", -1))
    temp_fault = bool(state.get("temp_fault", False))

    act_h = int(state.get("actual_heater_pwm", 0))
    act_f = int(state.get("actual_fan_pwm", 0))
    act_m = int(state.get("actual_motor_speed", 0))
    act_d = int(state.get("actual_motor_dir", 1))

    if online:
        st.success(f"ESP32 Online ({age_sec:.1f}s ago) — Controller State: **{esp_status}**")
    else:
        st.error(
            f"ESP32 Offline (last seen {age_sec:.0f}s ago). "
            "If an Edge AI batch was running, it continues autonomously on the ESP32."
        )

    if temp_fault or esp_status == "TEMP_FAULT":
        st.error("DS18B20 Core Temperature Probe Fault! Heater locked OFF on ESP32.")
    elif esp_status == "OVER_TEMP":
        st.warning("70°C Thermal Ceiling Triggered! Heater cut OFF and Exhaust Fan at 100%.")
    elif esp_status == "COMPLETED":
        st.success("Edge AI Batch Stabilized (Moisture <= 45%, Load <= 1.2A). Outputs stopped.")

    # Live Sensor Metrics
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Core Temp", f"{curr_temp:.1f} °C")
    m2.metric("Moisture (RH)", f"{curr_moist:.1f} %")
    m3.metric("Motor Load", f"{curr_load:.2f} A")
    m4.metric("Ambient Temp", f"{curr_amb:.1f} °C")
    m5.metric("CO2", f"{curr_co2} ppm" if curr_co2 >= 0 else "N/A")

    # Live Applied Actuator Outputs from ESP32 Edge AI
    a1, a2, a3 = st.columns(3)
    a1.metric("Applied Heater PWM", f"{act_h} %")
    a2.metric("Applied Fan PWM", f"{act_f} %")
    a3.metric("Motor State", format_motor_label(act_m, act_d))

    # Append new telemetry sample to chart whenever a fresh ESP32 timestamp arrives
    esp_ts = state.get("esp_updated_at")
    if online and esp_ts != st.session_state.last_esp_ts:
        st.session_state.last_esp_ts = esp_ts
        if esp_status in ("AUTO", "MANUAL", "OVER_TEMP"):
            new_row = pd.DataFrame([{
                "Temperature (°C)": curr_temp,
                "Moisture (%)": curr_moist,
                "Heater PWM (%)": act_h,
                "Fan PWM (%)": act_f,
            }])
            st.session_state.telemetry_history = pd.concat(
                [st.session_state.telemetry_history, new_row], ignore_index=True
            ).tail(300)

    if not st.session_state.telemetry_history.empty:
        g1, g2 = st.columns(2)
        with g1:
            st.line_chart(
                st.session_state.telemetry_history[["Temperature (°C)", "Moisture (%)"]],
                height=250,
            )
        with g2:
            st.line_chart(
                st.session_state.telemetry_history[["Heater PWM (%)", "Fan PWM (%)"]],
                height=250,
                color=["#FF4B4B", "#0068C9"],
            )


with tab_dashboard:
    render_live_monitor()

    st.divider()
    latest_state = fetch_device_state()
    esp_online, _ = is_esp_online(latest_state)
    esp_status = str(latest_state.get("esp_status") or "IDLE") if latest_state else "IDLE"
    is_running = esp_status in ("AUTO", "OVER_TEMP")

    col1, col2 = st.columns(2)
    with col1:
        st.header("1. Batch Inputs (Live-Seeded)")
        feedstock = st.selectbox(
            "Feedstock Type",
            [
                "Household Scraps (High Veg/Fruit, <10% Meat/Dairy)",
                "LGU Market Waste (Cabbage, Fruit Peels, Zero Meat)",
                "Agricultural Residue (Rice Hulls/Straw - High Carbon)",
                "Farm Manure Blend (Poultry/Livestock - High Nitrogen)",
                "Cafeteria Slop (Rice/Veg, Skimmed Oil/Meat)",
            ],
        )
        mass = st.number_input("Initial Mass (kg)", min_value=0.5, max_value=25.0, value=5.0, step=0.5)

        if esp_online and latest_state:
            live_moist = float(latest_state["moisture_percent"])
            live_load = float(latest_state["current_amps"])
            st.caption(
                f"Live baseline from ESP32: **{live_moist:.1f}% Moisture** | **{live_load:.2f} A Load**"
            )
        else:
            live_moist = None
            live_load = None
            st.warning("Connect ESP32 to capture real initial moisture and motor load.")

    with col2:
        st.header("2. Agronomic Targets")
        crop = st.selectbox(
            "Target Crop",
            [
                "Talong (Eggplant)", "Pechay", "Kamatis (Tomato)",
                "Sili (Chili Pepper)", "Sitaw (String Beans)",
                "Ampalaya (Bitter Gourd)", "Kalabasa (Squash)",
                "Mango (Mangga)", "Papaya", "Cacao", "Palay (Rice - Seedling)",
            ],
        )
        soil = st.selectbox(
            "Local Soil Type",
            [
                "Pulang Lupa (Red Clay - Sticky, Upland/Mountain)",
                "Maitim at Buhaghag (Dark Loam - Soft, Tabing-Ilog)",
                "Matigas na Lupa (Hardpan - Dense Agricultural Soil)",
                "Mabato / Adobe (Rocky Volcanic Soil)",
            ],
        )

    btn_c1, btn_c2 = st.columns(2)
    start_disabled = (not esp_online) or is_running or (live_moist is None)

    if btn_c1.button("Start Autonomous Edge AI Batch", use_container_width=True, disabled=start_disabled):
        with st.spinner("Computing Models 2 & 3 agronomic targets and launching ESP32 Edge AI..."):
            inputs = {
                "Feedstock": feedstock,
                "Mass_kg": mass,
                "Moisture_pct": live_moist,
                "Load_A": live_load,
                "Crop": crop,
                "Soil": soil,
            }
            results = pipeline.process_new_batch(
                feedstock, mass, live_moist, live_load, crop, soil
            )
            log_batch_to_supabase(inputs, results)

            st.session_state.batch_results = results
            st.session_state.telemetry_history = pd.DataFrame(
                columns=["Temperature (°C)", "Moisture (%)", "Heater PWM (%)", "Fan PWM (%)"]
            )
            if send_cloud_command("AUTO"):
                st.success("Triggered Edge AI AUTO mode on ESP32 (takes effect within ~3 seconds).")
                st.rerun()

    if btn_c2.button("Stop Active Batch & Cut Outputs", use_container_width=True, disabled=not esp_online):
        if send_cloud_command("IDLE", 0, 0, 0, 1):
            st.warning("Stop command queued. ESP32 will cut all outputs within ~3 seconds.")
            st.rerun()

    if st.session_state.batch_results:
        res = st.session_state.batch_results
        st.subheader("Prescriptive Agronomy Targets")
        r1, r2, r3, r4, r5 = st.columns(5)
        r1.metric("Est. Drum Time", f"{res['Est_Batch_Time_Min']} mins")
        r2.metric("Expected Yield", f"{res['Est_Final_Mass_kg']} kg")
        r3.metric("NPK Profile", res["NPK_Profile"])
        r4.metric("Recommended Dose", f"{res['Rec_Dose_g']} g")
        r5.metric("Crop Match", f"{res['Compatibility_Score']} %")

with tab_diag:
    st.header("Cloud Hardware Diagnostics & Manual Override")
    st.caption("Commands write to Supabase `device_state` and are picked up by the ESP32 within ~3 seconds.")

    diag_state = fetch_device_state()
    if diag_state:
        st.json(diag_state)

    st.divider()
    st.subheader("Manual Actuator Override")
    mc1, mc2, mc3, mc4 = st.columns(4)
    test_h = mc1.slider("Heater SSR PWM (%)", 0, 100, 0)
    test_f = mc2.slider("Exhaust Fan PWM (%)", 0, 100, 0)
    test_m = mc3.selectbox("Motor Speed Delay (us)", [0, 2000, 1500, 1000, 750, 550, 400, 350], index=0)
    test_d = mc4.selectbox("Direction", [1, 0], format_func=lambda x: "Forward (1)" if x == 1 else "Reverse (0)")

    ov1, ov2 = st.columns(2)
    if ov1.button("Apply Manual Override", use_container_width=True):
        if send_cloud_command("MANUAL", test_h, test_f, test_m, test_d):
            st.info(f"Queued MANUAL override: H:{test_h}%, F:{test_f}%, M:{test_m}, D:{test_d}")

    if ov2.button("Emergency Stop All Outputs", use_container_width=True):
        if send_cloud_command("IDLE", 0, 0, 0, 1):
            st.warning("Emergency stop queued (IDLE, all outputs 0).")

with tab_logs:
    st.header("Cloud Batch History")
    if st.button("Refresh Database"):
        try:
            response = supabase.table("batch_history").select("*").order("created_at", desc=True).execute()
            if response.data:
                st.dataframe(pd.DataFrame(response.data), use_container_width=True)
            else:
                st.info("No batches found in the cloud database.")
        except Exception as e:
            st.error(f"Error fetching logs: {e}")
