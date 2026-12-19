# Autonomous Urban Traffic Signal Control via Cooperative MARL

B.Tech CSE (AIML) Final Year Project — Brainware University  
**Team:** Supratim Mondal, MD Alhaz Tanweer, Sukriti Manna  
**Project Guide:** Dr. Sandipan Biswas

## Overview
A Cooperative Multi-Agent Reinforcement Learning (MARL) traffic signal control system built in **Eclipse SUMO** using a **Parameter-Shared Dueling Double DQN (PS-D3QN)**, peer-to-peer **NeighborStatePacket** cooperation across a 3×3 urban grid (9 intersections), and a deterministic **BDI Safety Supervisor** (instant emergency vehicle preemption, 10s min green, 55s max green).

## Key Results (1-Hour Evaluation / 720 Steps)
| Metric | 30s Fixed-Time Baseline | Cooperative MARL (D3QN + BDI) | Improvement |
|---|---|---|---|
| Mean Waiting Time / TLS | 20.29 s | 2.54 s | **-87.5%** |
| Cumulative Episode Reward | -7,080.17 | -1,930.67 | **+72.7%** |
| Mean Halted Vehicles / TLS | 1.90 (Eval) | 0.65 (Ep 12 Train) | **-65.8%** |

![Training Convergence](Autonomous_Intersection_MARL_Partner/training_results.png)
![Baseline vs MARL](Autonomous_Intersection_MARL_Partner/baseline_vs_marl.png)

## How to Run Locally
```bash
cd Autonomous_Intersection_MARL_Partner
pip install -r requirements.txt
streamlit run app.py
