import argparse
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from stable_baselines3 import DQN
import sumo_rl
import supersuit as ss

# 同じディレクトリにある accident.py / controller.py を確実に読み込めるようにする
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
  sys.path.insert(0, str(CURRENT_DIR))

from accident import trigger_accident
from controller import SupervisoryMonitor

parser = argparse.ArgumentParser()
parser.add_argument(
    "--random",
    action="store_true",
    help="学習済みモデルを使わず、ランダム行動(学習前相当)で動かす",
)
parser.add_argument(
    "--accident",
    nargs="?",
    const=True,
    default=False,
    type=lambda x: str(x).lower() in ("true", "1", "yes"),
    help="シミュレーション中に事故を発生させ、監視層を有効化する",
)
args = parser.parse_args()

log_dir = Path("logs")
log_dir.mkdir(exist_ok=True)
tripinfo_path = log_dir / "tripinfo.xml"

env = sumo_rl.parallel_env(
    net_file="src/sumo/kousaten5.net.xml",
    route_file="src/sumo/kousaten5.rou.xml",
    use_gui=True,
    num_seconds=1000,
    reward_fn="diff-waiting-time",
    additional_sumo_cmd=f"--delay 100 --tripinfo-output {tripinfo_path}",
)

env = ss.pad_observations_v0(env)
env = ss.pad_action_space_v0(env)

dqn_dir = Path("dqn")
model = None if args.random else DQN.load(dqn_dir / "dqn_multiagent_test.zip")

monitor = SupervisoryMonitor(
    enabled=args.accident,
    hold_steps=12,
    min_stopped_steps=1,
)

observations, infos = env.reset()
monitor.reset()
done = False
step = 0

while not done:
  actions = {}
  for agent_id, obs in observations.items():
    if model is None:
      action = env.action_space(agent_id).sample()
    else:
      action, _ = model.predict(obs, deterministic=True)
    actions[agent_id] = int(action)

  observations, rewards, terminations, truncations, infos = env.step(actions)

  if args.accident:
    trigger_accident(step=step, accident_step=20, duration=300)

  monitor.step(current_step=step)

  step += 1
  done = all(terminations.values()) or all(truncations.values())

env.close()

waiting_times = []
if tripinfo_path.exists():
  tree = ET.parse(tripinfo_path)
  root = tree.getroot()
  for trip in root.findall("tripinfo"):
    waiting_times.append(float(trip.get("waitingTime")))

mean_waiting_time = (
    sum(waiting_times) / len(waiting_times) if waiting_times else 0.0
)

mode = "random (学習前相当)" if args.random else "trained (学習後)"
accident_status = "あり" if args.accident else "なし"
print(f"mode: {mode} / accident: {accident_status}")
print(
    f"車両1台あたりの平均待ち時間: {mean_waiting_time:.2f} 秒 (完了車両数:"
    f" {len(waiting_times)} 台)"
)
if args.accident:
  print(f"監視層の介入回数: {monitor.intervention_count} 回")