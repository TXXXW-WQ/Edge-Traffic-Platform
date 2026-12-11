import argparse
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from stable_baselines3 import DQN
import sumo_rl
import supersuit as ss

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
    net_file="src/sumo/Kirishima_mini5.net.xml",
    route_file="src/sumo/Kirishima_mini5.rou.xml",
    use_gui=True,
    num_seconds=1000,
    reward_fn="diff-waiting-time",
    additional_sumo_cmd=f"--delay 100 --tripinfo-output {tripinfo_path}",
)

# ------------------------------------------------------------------
# 重要修正: sumo_rl の内部環境 (SumoEnvironment) の _sumo_step にフックを入れ、
# delta_time (5秒) の「毎1秒ステップ」ごとに監視層の赤固定を最優先適用する
# ------------------------------------------------------------------
raw_sumo_env = env.unwrapped.env  # SumoEnvironment インスタンス
original_sumo_step = raw_sumo_env._sumo_step

monitor = SupervisoryMonitor(
    enabled=args.accident,
    hold_steps=12,
    min_stopped_steps=1,
)

current_rl_step = 0


def hooked_sumo_step():
  # RLエージェントの信号設定の直後・traci.simulationStep() の直前に赤固定を上書き
  if args.accident:
    monitor.step(current_step=current_rl_step)
  original_sumo_step()


raw_sumo_env._sumo_step = hooked_sumo_step
# ------------------------------------------------------------------

env = ss.pad_observations_v0(env)
env = ss.pad_action_space_v0(env)

dqn_dir = Path("dqn")
model = None if args.random else DQN.load(dqn_dir / "dqn_multiagent_test.zip")

observations, infos = env.reset()
monitor.reset()
done = False
step = 0

while not done:
  current_rl_step = step

  # 1. env.step() の「前」に事故を発生させる（発生した瞬間のステップから即座に赤固定するため）
  if args.accident:
    trigger_accident(step=step, accident_step=20, duration=300)

  # 2. RLエージェントの行動決定
  actions = {}
  for agent_id, obs in observations.items():
    if model is None:
      action = env.action_space(agent_id).sample()
    else:
      action, _ = model.predict(obs, deterministic=True)
    actions[agent_id] = int(action)

  # 3. 環境ステップ実行（内部の毎ティックで hooked_sumo_step 経由で monitor.step が呼ばれる）
  observations, rewards, terminations, truncations, infos = env.step(actions)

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