import glob
import os
import platform
import shutil
import subprocess
import sys
import time

# ==============================================================================
# FIX WORKING DIRECTORY & IMPORTS FOR STREAMLIT CLOUD + LOCAL RUNS
# ==============================================================================
APP_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(APP_DIR)
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import numpy as np
import pandas as pd
import streamlit as st
import torch

# ==============================================================================
# AUTO-CONFIGURE SUMO_HOME & PATH (Supports pip-installed eclipse-sumo)
# ==============================================================================
try:
    import sumo
    sumo_root = os.path.dirname(sumo.__file__)
    os.environ.setdefault("SUMO_HOME", sumo_root)
    sumo_bin = os.path.join(sumo_root, "bin")
    sumo_tools = os.path.join(sumo_root, "tools")
    if os.path.isdir(sumo_bin) and sumo_bin not in os.environ.get("PATH", ""):
        os.environ["PATH"] = sumo_bin + os.pathsep + os.environ.get("PATH", "")
    if os.path.isdir(sumo_tools) and sumo_tools not in sys.path:
        sys.path.append(sumo_tools)
except ImportError:
    pass

import traci
from sumo_marl_env import SumoTrafficGridEnv
from autonomous_intersection_agent import (
    CooperativeIntersectionAgent,
    DuelingDQN,
    NeighborStatePacket,
)

# ==============================================================================
# PAGE CONFIGURATION & STYLING
# ==============================================================================
st.set_page_config(
    page_title="Cooperative MARL Traffic Control",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .grid-card {
        border: 1px solid rgba(128, 128, 128, 0.3);
        border-radius: 10px;
        padding: 12px 14px;
        margin-bottom: 10px;
        background-color: rgba(240, 242, 246, 0.05);
    }
    .grid-card-override {
        border: 2px solid #ff4b4b;
        border-radius: 10px;
        padding: 12px 14px;
        margin-bottom: 10px;
        background-color: rgba(255, 75, 75, 0.08);
    }
    .phase-badge {
        color: #00c853;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

STATE_DIM = 44
ACTION_DIM = 4
PHASE_LABELS = {
    0: "Phase 0 (N-S Through)",
    1: "Phase 1 (N-S Left)",
    2: "Phase 2 (E-W Through)",
    3: "Phase 3 (E-W Left)",
}
DIR_LABELS = ["North", "East", "South", "West"]


# ==============================================================================
# HELPERS
# ==============================================================================
def resolve_project_file(path_str: str) -> str:
    """Resolves file paths cleanly whether run from repo root or app folder."""
    if os.path.exists(path_str):
        return path_str
    candidate = os.path.join(APP_DIR, path_str)
    if os.path.exists(candidate):
        return candidate
    folder_name = os.path.basename(APP_DIR)
    prefix = folder_name + "/"
    if path_str.startswith(prefix):
        stripped = os.path.join(APP_DIR, path_str[len(prefix):])
        if os.path.exists(stripped):
            return stripped
    return path_str


def find_sumo_config() -> str:
    matches = glob.glob(os.path.join(APP_DIR, "sumo_sim", "*.sumocfg")) + glob.glob(
        os.path.join(APP_DIR, "*.sumocfg")
    )
    if matches:
        return os.path.relpath(matches[0], APP_DIR).replace("\\", "/")
    return "sumo_sim/grid3x3.sumocfg"


def find_sumo_binary(use_gui: bool) -> str:
    binary_name = "sumo-gui" if use_gui else "sumo"
    found = shutil.which(binary_name)
    if found:
        return found
    try:
        import sumo
        bin_dir = os.path.join(os.path.dirname(sumo.__file__), "bin")
        for ext in ("", ".exe"):
            candidate = os.path.join(bin_dir, binary_name + ext)
            if os.path.exists(candidate):
                return candidate
    except ImportError:
        pass
    return binary_name


@st.cache_resource
def load_trained_d3qn(weights_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DuelingDQN(state_dim=STATE_DIM, action_dim=ACTION_DIM).to(device)
    resolved_weights = resolve_project_file(weights_path)
    if os.path.exists(resolved_weights):
        try:
            state_dict = torch.load(resolved_weights, map_location=device, weights_only=True)
        except TypeError:
            state_dict = torch.load(resolved_weights, map_location=device)
        model.load_state_dict(state_dict)
    model.eval()
    return model, device


def start_sumo_env(env: SumoTrafficGridEnv, use_gui: bool):
    """Starts SUMO or SUMO-GUI safely across Windows, macOS, and Linux/Cloud."""
    resolved_cfg = resolve_project_file(env.sumocfg_path)
    if not os.path.exists(resolved_cfg):
        raise FileNotFoundError(f"Could not find SUMO config at: {env.sumocfg_path}")
    env.sumocfg_path = resolved_cfg

    try:
        if platform.system() == "Windows":
            subprocess.run(["taskkill", "/F", "/IM", "sumo.exe"], capture_output=True)
            subprocess.run(["taskkill", "/F", "/IM", "sumo-gui.exe"], capture_output=True)
        else:
            subprocess.run(["pkill", "-9", "sumo"], capture_output=True)
    except Exception:
        pass

    try:
        traci.close()
    except Exception:
        pass
    if hasattr(traci, "_connections"):
        traci._connections.clear()

    binary = find_sumo_binary(use_gui)
    cmd = [binary, "-c", env.sumocfg_path, "--no-warnings", "true", "--no-step-log", "true"]
    if use_gui:
        cmd.append("--start")

    traci.start(cmd)
    env.tls_ids = sorted(list(traci.trafficlight.getIDList()))
    env._build_topology()


def init_session_state():
    defaults = {
        "env": None,
        "agents": {},
        "packets": {},
        "running": False,
        "step_count": 0,
        "cumulative_reward": 0.0,
        "override_count": 0,
        "history": [],
        "tls_ids": [f"{r}{c}" for r in ["A", "B", "C"] for c in range(3)],
        "tls_telemetry": {},
        "emergency_target": None,
        "bdi_logs": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_session_state()


def reset_simulation(sumocfg_path: str, weights_path: str, use_gui: bool):
    model, device = load_trained_d3qn(weights_path)
    env = SumoTrafficGridEnv(sumocfg_path, 0.5, 10)
    start_sumo_env(env, use_gui=use_gui)

    agents = {
        tls: CooperativeIntersectionAgent(tls, env.topology[tls], model, device)
        for tls in env.tls_ids
    }
    packets = {
        tls: NeighborStatePacket(tls, 0, 0.0, 0.0, 0.0)
        for tls in env.tls_ids
    }

    st.session_state.env = env
    st.session_state.agents = agents
    st.session_state.packets = packets
    st.session_state.tls_ids = env.tls_ids
    st.session_state.step_count = 0
    st.session_state.cumulative_reward = 0.0
    st.session_state.override_count = 0
    st.session_state.history = []
    st.session_state.bdi_logs = []
    st.session_state.emergency_target = None

    st.session_state.tls_telemetry = {
        tls: {
            "phase": 0,
            "elapsed_green": 0.0,
            "halted": 0,
            "wait_time": 0.0,
            "spillback": False,
            "overridden": False,
            "bdi_reason": "Initialized",
        }
        for tls in env.tls_ids
    }


def step_simulation(policy_mode: str):
    env: SumoTrafficGridEnv = st.session_state.env
    agents = st.session_state.agents
    packets = st.session_state.packets
    step_num = st.session_state.step_count + 1

    if traci.simulation.getMinExpectedNumber() <= 0 or step_num > 720:
        st.session_state.running = False
        return

    actions_dict = {}
    step_reasons = {}
    step_overrides = {}

    for tls, ag in agents.items():
        telem, _, _ = env.get_local_telemetry(tls)
        em_dirs = list(telem["emergency_dirs"])

        if st.session_state.emergency_target is not None:
            target_tls, target_dir = st.session_state.emergency_target
            if target_tls == tls:
                em_dirs[target_dir] = 1

        if policy_mode == "Cooperative MARL (D3QN + BDI Shield)":
            obs = ag.build_observation(telem, packets)

            with torch.no_grad():
                state_t = torch.tensor(obs, dtype=torch.float32, device=ag.device).unsqueeze(0)
                raw_action = int(torch.argmax(ag.model(state_t), dim=-1).item())

            final_action = ag.select_action(obs, epsilon=0.0, emergency_dirs=em_dirs)
            overridden = final_action != raw_action

            if any(em_dirs):
                em_dir_idx = int(np.argmax(em_dirs))
                reason = f"🚨 Emergency Preemption ({DIR_LABELS[em_dir_idx]})"
                overridden = True
            elif raw_action != ag.current_phase and ag.elapsed_green < ag.supervisor.min_green:
                reason = f"🛡️ Min Green Lock ({ag.elapsed_green:.0f}s < 10s)"
            elif raw_action == ag.current_phase and ag.elapsed_green >= ag.supervisor.max_green:
                reason = f"🛡️ Max Green Rotation ({ag.elapsed_green:.0f}s ≥ 55s)"
            else:
                reason = "Nominal (D3QN)"
        else:
            if ag.elapsed_green >= 30.0:
                final_action = (ag.current_phase + 1) % ACTION_DIM
            else:
                final_action = ag.current_phase
            overridden = False
            reason = "Fixed-Time Timer (30s)"

        actions_dict[tls] = final_action
        step_reasons[tls] = reason
        step_overrides[tls] = overridden

        if overridden:
            st.session_state.override_count += 1
            st.session_state.bdi_logs.insert(
                0,
                {
                    "Step": step_num,
                    "Intersection": tls,
                    "Selected Phase": PHASE_LABELS[final_action],
                    "BDI Trigger": reason,
                },
            )
            st.session_state.bdi_logs = st.session_state.bdi_logs[:25]

    st.session_state.emergency_target = None

    rewards_dict = env.apply_actions_and_step(agents, actions_dict)
    step_reward = float(sum(rewards_dict.values()))

    next_packets = {}
    step_waits = []
    step_halted = 0

    for tls, ag in agents.items():
        _, halted, total_wait = env.get_local_telemetry(tls)
        step_waits.append(total_wait)
        step_halted += halted
        q_occ = min(halted / 80.0, 1.0)

        next_packets[tls] = NeighborStatePacket(
            sender_id=tls,
            active_phase=ag.current_phase,
            elapsed_green_norm=min(ag.elapsed_green / 60.0, 1.0),
            incoming_queue_norm=q_occ,
            outgoing_spillback=q_occ,
        )

        st.session_state.tls_telemetry[tls] = {
            "phase": ag.current_phase,
            "elapsed_green": ag.elapsed_green,
            "halted": halted,
            "wait_time": round(total_wait, 1),
            "spillback": q_occ > 0.25,
            "overridden": step_overrides[tls],
            "bdi_reason": step_reasons[tls],
        }

    mean_wait = float(np.mean(step_waits)) if step_waits else 0.0
    st.session_state.packets = next_packets
    st.session_state.step_count = step_num
    st.session_state.cumulative_reward += step_reward

    st.session_state.history.append(
        {
            "Step": step_num,
            "Mean Wait / TLS (s)": round(mean_wait, 2),
            "Fixed-Time Benchmark (20.29s)": 20.29,
            "Total Halted Vehicles": step_halted,
            "Step Reward": round(step_reward, 2),
        }
    )

    if step_num >= 720:
        st.session_state.running = False


# ==============================================================================
# SIDEBAR CONTROLS
# ==============================================================================
with st.sidebar:
    st.title("🚦 MARL Control Panel")
    st.caption("3×3 Cooperative Traffic Signal Control")

    policy_mode = st.radio(
        "Active Control Strategy",
        options=[
            "Cooperative MARL (D3QN + BDI Shield)",
            "Fixed-Time Baseline (30s Cycle)",
        ],
        index=0,
        help="Switch mid-simulation to show how MARL drains queues compared to fixed timers.",
    )

    st.divider()
    st.subheader("Simulation Settings")
    sumocfg_path = st.text_input("SUMO Config (.sumocfg)", value=find_sumo_config())
    weights_path = st.text_input("Model Weights (.pt)", value="ps_d3qn_traffic_model.pt")
    use_gui = st.checkbox("Open SUMO-GUI Window (Local Only)", value=False)
    step_delay = st.slider("UI Refresh Delay (sec)", min_value=0.0, max_value=1.0, value=0.10, step=0.05)

    col_init, col_step = st.columns(2)
    with col_init:
        if st.button("🔄 Init / Reset", use_container_width=True):
            try:
                reset_simulation(sumocfg_path, weights_path, use_gui)
                st.success("SUMO Connected")
            except Exception as exc:
                st.error(f"Init Error: {exc}")

    with col_step:
        if st.button("⏭️ Single Step", use_container_width=True, disabled=st.session_state.env is None):
            step_simulation(policy_mode)

    run_label = "⏸️ Pause Simulation" if st.session_state.running else "▶️ Run Live Simulation"
    if st.button(run_label, type="primary", use_container_width=True, disabled=st.session_state.env is None):
        st.session_state.running = not st.session_state.running
        st.rerun()

    st.divider()
    st.subheader("🚨 Safety Shield Demo")
    selected_tls = st.selectbox("Target Intersection", options=st.session_state.tls_ids)
    selected_dir = st.selectbox("Approach Direction", options=[0, 1, 2, 3], format_func=lambda d: DIR_LABELS[d])
    if st.button("Inject Emergency Vehicle", use_container_width=True, disabled=st.session_state.env is None):
        st.session_state.emergency_target = (selected_tls, selected_dir)
        st.toast(f"Emergency vehicle injected at {selected_tls} ({DIR_LABELS[selected_dir]})!")


# ==============================================================================
# MAIN DASHBOARD HEADER & KPI METRICS
# ==============================================================================
st.title("Autonomous Urban Traffic Signal Control (Cooperative MARL)")
st.markdown(
    "Parameter-Shared **Dueling Double DQN (D3QN)** with **NeighborStatePacket Cooperation** and a **BDI Safety Supervisor** across a 3×3 SUMO grid."
)

latest_wait = st.session_state.history[-1]["Mean Wait / TLS (s)"] if st.session_state.history else 0.0
latest_halted = st.session_state.history[-1]["Total Halted Vehicles"] if st.session_state.history else 0
wait_delta = round(latest_wait - 20.29, 2) if st.session_state.history else None

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Simulation Step", f"{st.session_state.step_count} / 720", f"{st.session_state.step_count * 5}s sim time")
k2.metric(
    "Mean Wait / TLS",
    f"{latest_wait:.2f} s" if st.session_state.history else "2.54 s (Eval)",
    delta=f"{wait_delta} s vs Fixed" if wait_delta is not None else "-87.5% vs Fixed",
    delta_color="inverse",
)
k3.metric("Halted Vehicles", f"{latest_halted}")
k4.metric("Cumulative Reward", f"{st.session_state.cumulative_reward:,.1f}")
k5.metric("BDI Safety Overrides", f"{st.session_state.override_count}")

st.divider()

# ==============================================================================
# TABS: LIVE GRID | BENCHMARK RESULTS | ARCHITECTURE
# ==============================================================================
tab_live, tab_bench, tab_arch = st.tabs(
    ["🗺️ Live 3×3 Intersection Grid", "📊 1-Hour Benchmark & Training Plots", "🧠 D3QN & BDI Architecture"]
)

with tab_live:
    if st.session_state.env is None:
        st.info("Click **🔄 Init / Reset** in the sidebar to start SUMO and launch the live 3×3 intersection dashboard.")
    else:
        st.subheader("Real-Time Intersection Telemetry & Neighbor Cooperation")
        tls_ids = st.session_state.tls_ids
        for row in range(3):
            cols = st.columns(3)
            for col in range(3):
                idx = row * 3 + col
                if idx >= len(tls_ids):
                    continue
                tid = tls_ids[idx]
                tel = st.session_state.tls_telemetry[tid]
                card_class = "grid-card-override" if tel["overridden"] else "grid-card"
                spill_badge = "⚠️ High Queue Spillback" if tel["spillback"] else "✅ Flow Nominal"

                with cols[col]:
                    st.markdown(
                        f"""
                        <div class="{card_class}">
                            <strong>Intersection {tid}</strong>  |  <span class="phase-badge">● {PHASE_LABELS[tel['phase']]}</span><br/>
                            <small>Green Timer: <b>{tel['elapsed_green']:.1f}s</b>  •  Halted: <b>{tel['halted']} veh</b>  •  Wait: <b>{tel['wait_time']}s</b></small><br/>
                            <small>Neighbor Packet: {spill_badge}</small><br/>
                            <small>BDI Shield: <b>{tel['bdi_reason']}</b></small>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        if st.session_state.history:
            st.subheader("Live Mean Waiting Time vs. 30s Fixed-Time Baseline")
            df_hist = pd.DataFrame(st.session_state.history).set_index("Step")
            st.line_chart(df_hist[["Mean Wait / TLS (s)", "Fixed-Time Benchmark (20.29s)"]])

        if st.session_state.bdi_logs:
            st.subheader("Recent BDI Safety Supervisor Overrides")
            st.dataframe(pd.DataFrame(st.session_state.bdi_logs), use_container_width=True, hide_index=True)

with tab_bench:
    st.subheader("1-Hour Evaluation Results (720 Decision Steps)")
    bench_df = pd.DataFrame(
        {
            "Metric": [
                "Mean Waiting Time per Intersection",
                "Cumulative Episode Reward",
                "Mean Halted Vehicles / TLS (Ep 1 → Ep 12)",
                "Emergency Vehicle Preemption",
            ],
            "30s Fixed-Time Baseline": ["20.29 s", "-7,080.17", "1.90 (Static Eval)", "None"],
            "Cooperative MARL (D3QN + BDI)": ["2.54 s (-87.5%)", "-1,930.67 (+72.7%)", "1.59 → 0.65 (-59.1%)", "Instant Override"],
        }
    )
    st.table(bench_df)

    c1, c2 = st.columns(2)
    with c1:
        img1 = resolve_project_file("training_results.png")
        if os.path.exists(img1):
            st.image(img1, caption="Training Convergence Across 12 Episodes", use_container_width=True)
    with c2:
        img2 = resolve_project_file("baseline_vs_marl.png")
        if os.path.exists(img2):
            st.image(img2, caption="1-Hour Fixed-Time vs. Cooperative D3QN", use_container_width=True)

with tab_arch:
    st.subheader("44-Feature Agent Observation Vector")
    arch_df = pd.DataFrame(
        {
            "Slice": ["Features [0:24]", "Features [24:28]", "Features [28:44]"],
            "Count": [24, 4, 16],
            "Source": ["4 Directional Lane Buckets", "Self Intersection State", "NeighborStatePacket (N, E, S, W)"],
            "Encoded Metrics": [
                "Halted queue, waiting time, mean speed, vehicle count, emergency flag, and bucket indicator",
                "Normalized current phase, elapsed green duration, total queue norm, and max wait norm",
                "Active phase, elapsed green norm, incoming queue norm, and outgoing spillback from 4 neighbors",
            ],
        }
    )
    st.table(arch_df)

# ==============================================================================
# AUTO-ADVANCE LOOP WHEN RUNNING LIVE
# ==============================================================================
if st.session_state.running and st.session_state.env is not None:
    step_simulation(policy_mode)
    time.sleep(step_delay)
    st.rerun()
