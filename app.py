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


def safe_float(val, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def safe_int(val, default: int | None = 0) -> int | None:
    if val is None:
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def fetch_device_state() -> dict | None:
    try:
        res = supabase.table("device_state").select("*").eq("id", 1).single().execute()
        return res.data
    except Exception as e:
        st.error(f"Supabase read error: {e}")
        return None


def fetch_all_rows(
    table_name: str,
    order_col: str | None = None,
    desc: bool = False,
    filters: dict | None = None,
    page_size: int = 1000,
) -> list[dict]:
    """Paginated fetch so statistician CSV exports are not truncated at 1,000 rows."""
    rows: list[dict] = []
    start = 0
    while True:
        query = supabase.table(table_name).select("*")
        if filters:
            for col, val in filters.items():
                query = query.eq(col, val)
        if order_col:
            query = query.order(order_col, desc=desc)
        res = query.range(start, start + page_size - 1).execute()
        batch = res.data or []
        rows.extend(batch)
        if len(batch) < page_size:
            break
        start += page_size
    return rows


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
    active_batch_id: str | None = None,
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
    if active_batch_id is not None:
        payload["active_batch_id"] = active_batch_id

    try:
        supabase.table("device_state").update(payload).eq("id", 1).execute()
        return True
    except Exception as e:
        st.error(f"Failed to send command to Supabase: {e}")
        return False


def log_batch_to_supabase(inputs: dict, results: dict) -> str | None:
    record = {
        "batch_code": inputs.get("Batch_Code") or None,
        "treatment_group": inputs.get("Treatment_Group", "AUTO_AI"),
        "feedstock_type": inputs["Feedstock"],
        "initial_mass_kg": inputs["Mass_kg"],
        "initial_moisture_pct": inputs["Moisture_pct"],
        "initial_load_a": inputs["Load_A"],
        "initial_ph": inputs.get("Initial_pH"),
        "target_crop": inputs["Crop"],
        "soil_type": inputs["Soil"],
        "est_time_min": results["Est_Batch_Time_Min"],
        "est_yield_kg": results["Est_Final_Mass_kg"],
        "npk_profile": results["NPK_Profile"],
        "rec_dose_g": results["Rec_Dose_g"],
        "apply_freq_days": results["Apply_Freq_Days"],
        "compat_score_pct": results["Compatibility_Score"],
        "is_thesis_trial": bool(inputs.get("Is_Thesis_Trial", True)),
    }
    try:
        res = supabase.table("batch_history").insert(record).execute()
        if res.data and len(res.data) > 0:
            return str(res.data[0]["id"])
        return None
    except Exception as e:
        st.error(f"Failed to log batch to Supabase: {e}")
        return None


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
    active_batch = str(state.get("active_batch_id") or "UNASSIGNED")
    curr_temp = safe_float(state.get("temp_c"), 0.0)
    curr_amb = safe_float(state.get("amb_temp_c"), 0.0)
    curr_moist = safe_float(state.get("moisture_percent"), 0.0)
    curr_load = safe_float(state.get("current_amps"), 0.0)
    curr_co2 = safe_int(state.get("co2_ppm"), None)
    temp_fault = bool(state.get("temp_fault", False))

    act_h = safe_int(state.get("actual_heater_pwm"), 0) or 0
    act_f = safe_int(state.get("actual_fan_pwm"), 0) or 0
    act_m = safe_int(state.get("actual_motor_speed"), 0) or 0
    act_d = safe_int(state.get("actual_motor_dir"), 1)
    if act_d is None:
        act_d = 1

    batch_badge = f" | Active Batch: `{active_batch[:8]}`" if active_batch != "UNASSIGNED" else ""
    if online:
        st.success(f"ESP32 Online ({age_sec:.1f}s ago) — Controller State: **{esp_status}**{batch_badge}")
    else:
        seen_txt = f"{age_sec:.0f}s ago" if age_sec is not None else "never"
        st.error(
            f"ESP32 Offline (last seen {seen_txt}). "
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
    m1.metric("Core Temp", f"{curr_temp:.1f} °C" if not temp_fault else "FAULT")
    m2.metric("Moisture (RH)", f"{curr_moist:.1f} %")
    m3.metric("Motor Load", f"{curr_load:.2f} A")
    m4.metric("Ambient Temp", f"{curr_amb:.1f} °C")
    m5.metric("CO2", f"{curr_co2} ppm" if (curr_co2 is not None and curr_co2 >= 0) else "N/A")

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
            live_moist = safe_float(latest_state.get("moisture_percent"), 0.0)
            live_load = safe_float(latest_state.get("current_amps"), 0.0)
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

    # Thesis trial metadata for clean statistical grouping
    st.subheader("3. Experimental Trial Tagging")
    t1, t2, t3, t4 = st.columns([2, 2, 1.5, 1.5])
    batch_code = t1.text_input("Batch Code (e.g., AI_01, CTRL_01)", value="")
    treatment_group = t2.selectbox("Treatment Group", ["AUTO_AI", "MANUAL_CONTROL"])
    initial_ph_input = t3.number_input(
        "Initial pH (0 = N/A)", min_value=0.0, max_value=14.0, value=0.0, step=0.1
    )
    is_thesis_trial = t4.checkbox("Formal Thesis Trial", value=True)

    btn_c1, btn_c2 = st.columns(2)
    start_disabled = (not esp_online) or is_running or (live_moist is None)

    if btn_c1.button("Start Autonomous Edge AI Batch", use_container_width=True, disabled=start_disabled):
        with st.spinner("Computing Models 2 & 3 agronomic targets and launching ESP32 Edge AI..."):
            inputs = {
                "Batch_Code": batch_code.strip() or None,
                "Treatment_Group": treatment_group,
                "Feedstock": feedstock,
                "Mass_kg": mass,
                "Moisture_pct": live_moist,
                "Load_A": live_load,
                "Initial_pH": initial_ph_input if initial_ph_input > 0 else None,
                "Crop": crop,
                "Soil": soil,
                "Is_Thesis_Trial": is_thesis_trial,
            }
            results = pipeline.process_new_batch(
                feedstock, mass, live_moist, live_load, crop, soil
            )
            new_batch_id = log_batch_to_supabase(inputs, results)

            st.session_state.batch_results = results
            st.session_state.telemetry_history = pd.DataFrame(
                columns=["Temperature (°C)", "Moisture (%)", "Heater PWM (%)", "Fan PWM (%)"]
            )
            if send_cloud_command("AUTO", active_batch_id=new_batch_id or "UNASSIGNED"):
                st.success(
                    f"Triggered Edge AI AUTO mode on ESP32 (batch `{new_batch_id[:8] if new_batch_id else 'UNASSIGNED'}`). "
                    "Takes effect within ~3 seconds."
                )
                st.rerun()

    if btn_c2.button("Stop Active Batch & Cut Outputs", use_container_width=True, disabled=not esp_online):
        if send_cloud_command("IDLE", 0, 0, 0, 1, active_batch_id="UNASSIGNED"):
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
    test_m = mc3.selectbox(
        "Motor Speed Delay (us)",
        [0, 2000, 1500, 1250, 1000, 850, 750, 550, 400, 350],
        index=0,
    )
    test_d = mc4.selectbox("Direction", [1, 0], format_func=lambda x: "Forward (1)" if x == 1 else "Reverse (0)")

    ov1, ov2 = st.columns(2)
    if ov1.button("Apply Manual Override", use_container_width=True):
        if send_cloud_command("MANUAL", test_h, test_f, test_m, test_d):
            st.info(f"Queued MANUAL override: H:{test_h}%, F:{test_f}%, M:{test_m}, D:{test_d}")

    if ov2.button("Emergency Stop All Outputs", use_container_width=True):
        if send_cloud_command("IDLE", 0, 0, 0, 1, active_batch_id="UNASSIGNED"):
            st.warning("Emergency stop queued (IDLE, all outputs 0).")

with tab_logs:
    hdr_c1, hdr_c2 = st.columns([4, 1])
    hdr_c1.header("Thesis Data, Post-Run Outcomes & CSV Export")
    if hdr_c2.button("Refresh Data", use_container_width=True):
        st.rerun()

    thesis_only = st.checkbox("Show formal thesis trials only (`is_thesis_trial = TRUE`)", value=True)

    try:
        batch_filters = {"is_thesis_trial": True} if thesis_only else None
        batches_rows = fetch_all_rows(
            "batch_history", order_col="created_at", desc=True, filters=batch_filters
        )
        batches_df = pd.DataFrame(batches_rows)
    except Exception as e:
        st.error(f"Error fetching batch_history: {e}")
        batches_df = pd.DataFrame()

    # 1. Record post-run physical measurements for paired pre/post statistical tests
    st.subheader("1. Record Post-Run Batch Outcomes")
    if not batches_df.empty:
        label_map = {}
        for _, row in batches_df.iterrows():
            bid = str(row["id"])
            code = row.get("batch_code") or bid[:8]
            created_short = str(row.get("created_at", ""))[:16].replace("T", " ")
            feed = str(row.get("feedstock_type", ""))[:28]
            label_map[bid] = f"{code} | {created_short} | {feed}"

        with st.form("close_batch_form"):
            selected_id = st.selectbox(
                "Select Batch",
                options=list(label_map.keys()),
                format_func=lambda bid: label_map[bid],
            )
            fc1, fc2, fc3 = st.columns(3)
            final_mass = fc1.number_input("Final Mass (kg)", min_value=0.0, max_value=25.0, step=0.1)
            final_moist = fc2.number_input("Final Moisture (%)", min_value=0.0, max_value=100.0, step=0.5)
            final_ph = fc3.number_input("Final pH (0 = unmeasured)", min_value=0.0, max_value=14.0, step=0.1)
            notes = st.text_input("Trial Notes (ambient weather, feedstock ratio, observations)")

            if st.form_submit_button("Save Final Batch Outcomes", use_container_width=True):
                try:
                    supabase.table("batch_history").update({
                        "final_mass_kg": final_mass,
                        "final_moisture_pct": final_moist,
                        "final_ph": final_ph if final_ph > 0 else None,
                        "ended_at": datetime.now(timezone.utc).isoformat(),
                        "notes": notes.strip() or None,
                    }).eq("id", selected_id).execute()
                    st.success("Saved final batch outcomes to Supabase.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to update batch_history (check RLS UPDATE policy): {e}")
    else:
        st.info("No matching batches found yet. Start a formal thesis batch on the Live Dashboard tab.")

    st.divider()

    # 2. One-click statistician CSV downloads
    st.subheader("2. Export Statistician-Ready CSVs")
    try:
        summary_rows = fetch_all_rows("statistician_batch_summary")
        summary_df = pd.DataFrame(summary_rows)
    except Exception as e:
        st.warning(f"`statistician_batch_summary` view unavailable yet: {e}")
        summary_df = pd.DataFrame()

    try:
        telem_filters = {"is_thesis_trial": True} if thesis_only else None
        telemetry_rows = fetch_all_rows(
            "telemetry_logs", order_col="recorded_at", desc=False, filters=telem_filters
        )
        telemetry_df = pd.DataFrame(telemetry_rows)
    except Exception as e:
        st.warning(f"`telemetry_logs` query error: {e}")
        telemetry_df = pd.DataFrame()

    dl1, dl2, dl3 = st.columns(3)
    dl1.download_button(
        "Download Batch Summary CSV",
        data=summary_df.to_csv(index=False).encode("utf-8"),
        file_name="eat_batch_summary.csv",
        mime="text/csv",
        use_container_width=True,
        disabled=summary_df.empty,
    )
    dl2.download_button(
        "Download 60s Telemetry Logs CSV",
        data=telemetry_df.to_csv(index=False).encode("utf-8"),
        file_name="eat_telemetry_logs.csv",
        mime="text/csv",
        use_container_width=True,
        disabled=telemetry_df.empty,
    )
    dl3.download_button(
        "Download Raw Batch History CSV",
        data=batches_df.to_csv(index=False).encode("utf-8"),
        file_name="eat_batch_history_raw.csv",
        mime="text/csv",
        use_container_width=True,
        disabled=batches_df.empty,
    )

    st.divider()

    # 3. Preview tables
    st.subheader("Statistician Batch Summary Preview")
    if not summary_df.empty:
        st.dataframe(summary_df, use_container_width=True)
    else:
        st.info("No formal thesis trials logged in `statistician_batch_summary` yet.")

    st.subheader("Raw Batch History Table")
    if not batches_df.empty:
        st.dataframe(batches_df, use_container_width=True)
    else:
        st.info("No rows in `batch_history` for the current filter.")
