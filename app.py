import streamlit as st
import pandas as pd
import time
import datetime
from cloud_data import get_data
from preprocessing import clean_data, add_trend_features, select_model_features
from ai_model import VehicleHealthModel

# Configure Page
st.set_page_config(
    page_title="Vehicle Health Monitor",
    page_icon="🚗",
    layout="wide"
)

# Initialize Model in Session State so it doesn't reset on every rerun
if 'model' not in st.session_state:
    st.session_state.model = VehicleHealthModel(contamination=0.1)
if 'last_train_count' not in st.session_state:
    st.session_state.last_train_count = 0

# Title
st.title("🚗 Cloud-Connected Predictive Vehicle Health System")
st.markdown("Live micro-failure prediction using Cloud AI & IoT.")

# Sidebar for controls
st.sidebar.header("System Controls")
data_source = st.sidebar.selectbox("Data Source", ["Local CSV (Simulator)", "Firebase (Real Hardware)"])
source_arg = "local" if "Local" in data_source else "firebase"

if source_arg == "firebase":
    st.sidebar.warning("⚠️ Firebase is not yet configured. Falling back to local CSV data.")

st.sidebar.markdown("---")
st.sidebar.info("To test this dashboard, run `python simulator.py` in a separate terminal to generate live data.")

# Main Dashboard Area
placeholder = st.empty()

RETRAIN_INTERVAL = 50   # retrain the model every N new data points
STALE_DATA_SECS  = 10  # warn if CSV hasn't been updated in this many seconds

def render_dashboard():
    # Fetch Data — wrap in try/except to survive partial CSV writes from the simulator
    try:
        df = get_data(source_arg)
    except Exception as e:
        placeholder.warning(f"Waiting for data... ({e})")
        return

    if df.empty:
        placeholder.warning("No data available. Please ensure the hardware is running or start the simulator (`python simulator.py`).")
        return

    # ── Staleness Check ──────────────────────────────────────────────────────
    if 'timestamp' in df.columns:
        latest_ts = pd.to_datetime(df['timestamp']).max()
        age_secs = (datetime.datetime.now() - latest_ts.to_pydatetime()).total_seconds()
        if age_secs > STALE_DATA_SECS:
            st.sidebar.warning(f"⚠️ Last reading was {int(age_secs)}s ago. Is the simulator running?")

    # Keep only recent data for speedy UI
    df = df.tail(100).reset_index(drop=True)

    # ── Preprocessing Pipeline ───────────────────────────────────────────────
    clean_df = clean_data(df)

    # Needs at least a few rows for ML
    if len(clean_df) < 5:
        placeholder.info("Gathering more data for AI analysis...")
        return

    # Add trend slope features (rate-of-change per sensor).
    # Isolation Forest works well with raw values; we do NOT normalize so that
    # the hard threshold checks in analyze_health() (temp>115, vib>40, volt<12.5)
    # receive real sensor values and fire correctly.
    trend_df = add_trend_features(clean_df, window=5)
    features_df = select_model_features(trend_df)

    # ── Periodic Retraining ──────────────────────────────────────────────────
    current_count = len(features_df)
    model = st.session_state.model

    should_train = (
        not model.is_trained and current_count >= 20
    ) or (
        model.is_trained and
        (current_count - st.session_state.last_train_count) >= RETRAIN_INTERVAL
    )

    if should_train:
        model.train(features_df)
        st.session_state.last_train_count = current_count

    # ── Prediction ───────────────────────────────────────────────────────────
    if model.is_trained:
        results = model.analyze_health(features_df)
    else:
        results = features_df.copy()
        results['is_anomaly'] = False
        results['failure_probability'] = 0.0

    # Get latest reading
    latest = results.iloc[-1]

    temp_val = latest['temperature']
    vib_val  = latest['vibration']
    volt_val = latest['voltage']

    # ── Sensor Threshold Classification ──────────────────────────────────────
    temp_critical = temp_val > 110          # °C
    vib_critical  = vib_val  > 35           # Hz
    volt_critical = volt_val < 12.5         # V

    temp_warning  = 100 < temp_val <= 110   # °C
    vib_warning   = 28  < vib_val  <= 35    # Hz
    volt_warning  = 12.5 <= volt_val < 13.2 # V

    any_critical = temp_critical or vib_critical or volt_critical
    any_warning  = temp_warning  or vib_warning  or volt_warning

    # ── Sensor-Driven Health Score (0–100%) ───────────────────────────────────
    # Each sensor is scored 0-100%:
    #   100%  = fully in normal range
    #    60%  = just crossed into warning zone
    #     0%  = at maximum critical level
    # Overall health = MINIMUM of all three sensors, so one bad reading
    # brings the whole score down — no averaging that hides individual failures.
    #
    #  Color bands:  >= 80% → Green   50-79% → Orange   < 50% → Red

    def temp_score(t):
        if t <= 100:  return 100.0
        elif t <= 110: return 100.0 - ((t - 100) / 10) * 40   # 100→60%
        else:          return max(0.0, 60.0 - ((t - 110) / 10) * 60)  # 60→0% at 120°C

    def vib_score(v):
        if v <= 28:   return 100.0
        elif v <= 35: return 100.0 - ((v - 28) / 7) * 40      # 100→60%
        else:         return max(0.0, 60.0 - ((v - 35) / 7) * 60)    # 60→0% at 42Hz

    def volt_score(v):
        if v >= 13.2:  return 100.0
        elif v >= 12.5: return 100.0 - ((13.2 - v) / 0.7) * 40  # 100→60%
        else:           return max(0.0, 60.0 - ((12.5 - v) / 0.7) * 60)  # 60→0% at 11.8V

    health_score = min(temp_score(temp_val), vib_score(vib_val), volt_score(volt_val))

    # ── Display State (sensor-only, no ML involvement in color) ──────────────
    if any_critical or health_score < 50:
        display_state = "critical"
        health_color  = "inverse"
        health_delta  = "⬇ Critical"
        bar_color     = "red"
    elif any_warning or health_score < 80:
        display_state = "warning"
        health_color  = "off"
        health_delta  = "⬇ Warning"
        bar_color     = "orange"
    else:
        display_state = "normal"
        health_color  = "normal"
        health_delta  = "✅ Optimal"
        bar_color     = "green"

    with placeholder.container():
        # -- Top row: Metrics --
        col1, col2, col3, col4 = st.columns(4)

        col1.metric("🌡️ Temperature", f"{temp_val:.1f} °C")
        col2.metric("📳 Vibration",   f"{vib_val:.1f} Hz")
        col3.metric("⚡ Voltage",     f"{volt_val:.2f} V")
        col4.metric("🩺 Health Score", f"{health_score:.1f}%",
                    delta=health_delta, delta_color=health_color)

        st.markdown("---")

        # -- Health Progress Bar --
        st.subheader("System Integrity")
        st.markdown(
            f"""
            <style>
                .stProgress > div > div > div > div {{
                    background-color: {bar_color};
                }}
            </style>
            """,
            unsafe_allow_html=True,
        )
        st.progress(max(1, int(health_score)))
        st.markdown("<br>", unsafe_allow_html=True)

        # -- Alerts (per-sensor, tiered) --
        if display_state == "critical":
            st.error(f"🚨 **CRITICAL FAILURE RISK** — Vehicle Health Score: {health_score:.1f}%")

            if temp_critical:
                st.error(f"🔥 **Temperature CRITICAL ({temp_val:.1f}°C > 110°C):** Severe overheating — stop engine immediately.")
            elif temp_warning:
                st.warning(f"⚠️ **Temperature WARNING ({temp_val:.1f}°C):** Cooling system degrading.")

            if vib_critical:
                st.error(f"💥 **Vibration CRITICAL ({vib_val:.1f}Hz > 35Hz):** Bearing or mount failure imminent.")
            elif vib_warning:
                st.warning(f"⚠️ **Vibration WARNING ({vib_val:.1f}Hz):** Inspect mounts and bearings.")

            if volt_critical:
                st.error(f"🔋 **Voltage CRITICAL ({volt_val:.2f}V < 12.5V):** Alternator/battery failure — electrical systems at risk.")
            elif volt_warning:
                st.warning(f"⚠️ **Voltage WARNING ({volt_val:.2f}V):** Alternator output declining.")

        elif display_state == "warning":
            st.warning(f"⚠️ **DEGRADATION WARNING** — Vehicle Health Score: {health_score:.1f}%")

            if temp_warning:
                st.warning(f"⚠️ Temperature elevated ({temp_val:.1f}°C). Normal: < 100°C.")
            if vib_warning:
                st.warning(f"⚠️ Vibration elevated ({vib_val:.1f}Hz). Normal: < 28Hz.")
            if volt_warning:
                st.warning(f"⚠️ Voltage dropping ({volt_val:.2f}V). Normal: > 13.2V.")
        else:
            st.success(f"✅ **System Operating Normally** — Vehicle Health Score: {health_score:.1f}%  |  All sensors within safe parameters.")


        # -- Charts --
        st.subheader("📊 Live Sensor Trends")

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.markdown("**🌡️ Engine Temperature (°C)**")
            st.markdown("🟢 Normal < 100 | 🟠 Warning 100–110 | 🔴 Critical > 110")
            st.line_chart(pd.DataFrame({'Temperature (°C)': clean_df['temperature'].values}), color="#FF4B4B")

        with chart_col2:
            st.markdown("**📳 Engine Vibration (Hz)**")
            st.markdown("🟢 Normal < 28 | 🟠 Warning 28–35 | 🔴 Critical > 35")
            st.line_chart(pd.DataFrame({'Vibration (Hz)': clean_df['vibration'].values}), color="#FFA500")

        st.markdown("**⚡ Battery Voltage (V)**")
        st.markdown("🟢 Normal > 13.2 | 🟠 Warning 12.5–13.2 | 🔴 Critical < 12.5")
        st.line_chart(pd.DataFrame({'Voltage (V)': clean_df['voltage'].values}), color="#0068C9")

# Render the dashboard
render_dashboard()

# Auto-refresh logic
# Refresh every 2 seconds
time.sleep(2)
st.rerun()

