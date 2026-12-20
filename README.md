# Autonomous Urban Traffic Signal Control via Cooperative MARL

### 🚀 Live Interactive Demo
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://autonomous-traffic-marl-bvnpextgthx6alqgjbjwao.streamlit.app)

👉 **[Click here to run the live simulation in your browser](https://autonomous-traffic-marl-bvnpextgthx6alqgjbjwao.streamlit.app)** (No VS Code or setup required)

---

**Institution:** Brainware University — B.Tech CSE (AI & ML) Final Year Project  
**Team Members:** Supratim Mondal, MD Alhaz Tanweer, Sukriti Manna  
**Project Guide:** Dr. Sandipan Biswas

## Overview
A Cooperative Multi-Agent Reinforcement Learning (MARL) traffic signal control system built in **Eclipse SUMO** using a **Parameter-Shared Dueling Double DQN (PS-D3QN)**, peer-to-peer **NeighborStatePacket** cooperation across a 3×3 urban grid, and a deterministic **BDI Safety Supervisor** (instant emergency preemption, 10s min green, 55s max green).

## Key Results (1-Hour Evaluation / 720 Steps)
| Metric | 30s Fixed-Time Baseline | Cooperative MARL (D3QN + BDI) | Improvement |
|---|---|---|---|
| Mean Waiting Time / TLS | 20.29 s | 2.54 s | **-87.5%** |
| Cumulative Episode Reward | -7,080.17 | -1,930.67 | **+72.7%** |
| Emergency Vehicle Preemption | None | Instant Override | **Guaranteed** |

![Training Convergence](Autonomous_Intersection_MARL_Partner/training_results.png)
![Baseline vs MARL](Autonomous_Intersection_MARL_Partner/baseline_vs_marl.png)

## Run Locally (Optional)
```bash
git clone [https://github.com/Supratim-2004/autonomous-traffic-marl.git](https://github.com/Supratim-2004/autonomous-traffic-marl.git)
cd autonomous-traffic-marl/Autonomous_Intersection_MARL_Partner
pip install -r requirements.txt
streamlit run app.py
