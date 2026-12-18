import subprocess
from typing import Dict, Tuple
import numpy as np
import traci


class SumoTrafficGridEnv:
    def __init__(self, sumocfg_path: str, step_length: float = 0.5, decision_interval: int = 10):
        self.sumocfg_path = sumocfg_path
        self.step_length = step_length
        self.decision_interval = decision_interval
        self.tls_ids = []
        self.topology = {}
        self.incoming_lanes = {}

    def start(self):
        subprocess.run(["pkill", "-9", "sumo"], capture_output=True)
        try:
            traci.close()
        except Exception:
            pass
        if hasattr(traci, "_connections"):
            traci._connections.clear()

        traci.start(["sumo", "-c", self.sumocfg_path, "--no-warnings", "true", "--no-step-log", "true"])
        self.tls_ids = sorted(list(traci.trafficlight.getIDList()))
        self._build_topology()

    def _build_topology(self):
        coords = {tls: traci.junction.getPosition(tls) for tls in self.tls_ids}
        for tls in self.tls_ids:
            x0, y0 = coords[tls]
            neigh = {}
            for other in self.tls_ids:
                if other == tls:
                    continue
                x1, y1 = coords[other]
                dx, dy = x1 - x0, y1 - y0
                if abs(dx) < 50 and 200 < dy < 400:
                    neigh["N"] = other
                elif abs(dx) < 50 and -400 < dy < -200:
                    neigh["S"] = other
                elif abs(dy) < 50 and 200 < dx < 400:
                    neigh["E"] = other
                elif abs(dy) < 50 and -400 < dx < -200:
                    neigh["W"] = other
            self.topology[tls] = neigh

            lanes = [str(l) for l in dict.fromkeys(traci.trafficlight.getControlledLanes(tls))]
            self.incoming_lanes[tls] = lanes

    def get_local_telemetry(self, tls: str) -> Tuple[Dict, int, float]:
        lanes = self.incoming_lanes[tls]
        if len(lanes) >= 4:
            buckets = [list(map(str, b)) for b in np.array_split(lanes, 4)]
        else:
            buckets = [lanes] * 4

        features = []
        total_halted = 0
        total_wait = 0.0
        max_wait = 0.0
        emergency_dirs = []

        for idx, b_lanes in enumerate(buckets):
            q_halted = 0
            w_time = 0.0
            speeds = []
            veh_count = 0
            has_em = 0
            for lane in b_lanes:
                q_halted += int(traci.lane.getLastStepHaltingNumber(lane))
                w = float(traci.lane.getWaitingTime(lane))
                w_time += w
                max_wait = max(max_wait, w)
                speeds.append(float(traci.lane.getLastStepMeanSpeed(lane)))
                vehs = traci.lane.getLastStepVehicleIDs(lane)
                veh_count += len(vehs)
                for v in vehs:
                    if "emergency" in traci.vehicle.getTypeID(v).lower():
                        has_em = 1

            total_halted += q_halted
            total_wait += w_time
            emergency_dirs.append(int(has_em))
            mean_spd = float(np.mean(speeds)) if speeds else 13.89

            features.extend([
                min(q_halted / 20.0, 1.0),
                min(w_time / 120.0, 1.0),
                min(mean_spd / 13.89, 1.0),
                min(veh_count / 25.0, 1.0),
                float(has_em),
                1.0 if idx == 0 else 0.0,
            ])

        telemetry = {
            "features": features,
            "total_queue_norm": min(total_halted / 80.0, 1.0),
            "max_wait_norm": min(max_wait / 120.0, 1.0),
            "emergency_dirs": emergency_dirs,
        }
        return telemetry, total_halted, total_wait

    def apply_actions_and_step(self, agents: Dict, actions_dict: Dict[str, int]) -> Dict[str, float]:
        switches = {}
        for tls, act in actions_dict.items():
            ag = agents[tls]
            if act != ag.current_phase:
                ag.current_phase = act
                ag.elapsed_green = 0.0
                switches[tls] = 1.0
            else:
                switches[tls] = 0.0

            logic = traci.trafficlight.getAllProgramLogics(tls)[0]
            num_phases = len(logic.phases)
            target_sumo_phase = (act * 2) % num_phases
            traci.trafficlight.setPhase(tls, target_sumo_phase)

        for _ in range(self.decision_interval):
            traci.simulationStep()

        dt = self.decision_interval * self.step_length
        rewards = {}
        for tls, ag in agents.items():
            ag.elapsed_green += dt
            _, halted, total_wait = self.get_local_telemetry(tls)
            rewards[tls] = -(0.5 * halted + 0.05 * total_wait + 0.2 * switches[tls])

        return rewards
