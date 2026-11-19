import argparse
from pathlib import Path
import xml.etree.ElementTree as ET
from stable_baselines3 import DQN
import sumo_rl
import supersuit as ss

parser = argparse.ArgumentParser()
parser.add_argument(
    "--random",
    action="store_true",
    help="学習済みモデルを使わず、ランダム行動(学習前相当)で動かす",
)
args = parser.parse_args()

log_dir = Path("logs")
tripinfo_path = log_dir / "tripinfo.xml"

# 1. tripinfo出力を追加して環境を構築
env = sumo_rl.parallel_env(
    net_file="src/sumo/Kirishima.net.xml",
    route_file="src/sumo/Kirishima.rou.xml",
    use_gui=True,
    num_seconds=1000,
    reward_fn="diff-waiting-time",
    additional_sumo_cmd=f"--delay 0 --tripinfo-output {tripinfo_path}",
)

# 2. 学習時と同じ前処理（パディング）を適用
env = ss.pad_observations_v0(env)
env = ss.pad_action_space_v0(env)

# モデルの読み込み
dqn_dir = Path("dqn")
model = None if args.random else DQN.load(dqn_dir / "dqn_multiagent_test.zip")

observations, infos = env.reset()
done = False

while not done:
  actions = {}
  for agent_id, obs in observations.items():
    if model is None:
      action = env.action_space(agent_id).sample()
    else:
      action, _ = model.predict(obs, deterministic=True)
    actions[agent_id] = int(action)

  observations, rewards, terminations, truncations, infos = env.step(actions)
  done = all(terminations.values()) or all(truncations.values())

# SUMOを閉じてtripinfo.xmlの書き込みを完了させる
env.close()

# 3. tripinfo.xml から車両1台あたりの平均待ち時間を集計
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
print(f"mode: {mode}")
print(
    f"車両1台あたりの平均待ち時間: {mean_waiting_time:.2f} 秒 (完了車両数:"
    f" {len(waiting_times)} 台)"
)