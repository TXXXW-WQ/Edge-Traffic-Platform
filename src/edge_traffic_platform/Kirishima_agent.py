from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import VecMonitor
import sumo_rl
import supersuit as ss

# 1. 保存用ディレクトリの作成
log_dir = Path("./logs")
log_dir.mkdir(parents=True, exist_ok=True)
dqn_dir = Path("./dqn")
dqn_dir.mkdir(parents=True, exist_ok=True)

# 2. 環境の構築
env = sumo_rl.parallel_env(
    net_file="src/sumo/Kirishima.net.xml",
    route_file="src/sumo/Kirishima.rou.xml",
    use_gui=False,
    num_seconds=1000,
    delta_time=5,  # 5秒ごとに信号の切り替えを判断（1エピソード=200ステップ/信号機）
    reward_fn="diff-waiting-time",
)

# エージェント数（信号機の数）を確認
num_agents = len(env.possible_agents)
print(f"制御対象の信号機数: {num_agents} 基")

# 3. 前処理（パディングとVecEnv化）
env = ss.pad_observations_v0(env)
env = ss.pad_action_space_v0(env)
env = ss.pettingzoo_env_to_vec_env_v1(env)
env = ss.concat_vec_envs_v1(
    env, num_vec_envs=1, num_cpus=1, base_class="stable_baselines3"
)

# 既存モニターログの混入を防ぐためファイル名を指定
monitor_file = log_dir / "monitor.csv"
if monitor_file.exists():
  monitor_file.unlink()
env = VecMonitor(env, filename=str(monitor_file))

# 4. 学習ステップ数の自動計算（最低でも80エピソード分回す）
steps_per_episode = (1000 // 5) * num_agents
total_timesteps = steps_per_episode * 80  # 80エピソード分
print(
    f"1エピソードあたりの総ステップ数: {steps_per_episode} / 目標総ステップ数:"
    f" {total_timesteps}"
)

# 5. 信号制御向けに調整したDQNモデル
model = DQN(
    "MlpPolicy",
    env,
    learning_rate=5e-4,  # 学習率を少し上げて初期の反応を良くする
    buffer_size=50000,  # 経験リプレイの容量
    learning_starts=steps_per_episode * 2,  # 最初の2エピソードはデータ収集に専念
    batch_size=64,
    gamma=0.95,  # 信号制御は直近〜数十秒先の報酬が重要なので0.99より少し下げる
    exploration_fraction=0.4,  # 全体の40%の期間をかけてじっくりランダム行動を減らす
    exploration_final_eps=0.05,
    target_update_interval=500,
    verbose=1,
)

model.learn(total_timesteps=total_timesteps)
model.save(dqn_dir / "dqn_Kirishima")
print("done: dqn_Kirishima.zip を保存しました")

# 6. 学習曲線の描画（生データ＋移動平均線）
if monitor_file.exists():
  df = pd.read_csv(monitor_file, skiprows=1)

  # VecMonitorはエージェントごとに1行記録するため、エピソード単位（num_agents行ごと）に集計する
  df["episode"] = df.index // num_agents
  ep_df = df.groupby("episode")["r"].mean().reset_index()

  plt.figure(figsize=(10, 5))
  plt.plot(ep_df["episode"], ep_df["r"], alpha=0.35, label="Episode Mean Reward")

  # 移動平均（10エピソード窓）を描画して収束傾向を見やすくする
  window = min(10, max(1, len(ep_df) // 5))
  ep_df["rolling"] = ep_df["r"].rolling(window=window, min_periods=1).mean()
  plt.plot(
      ep_df["episode"],
      ep_df["rolling"],
      color="red",
      linewidth=2,
      label=f"Moving Avg ({window} ep)",
  )

  plt.xlabel("Episode")
  plt.ylabel("Mean Reward per Agent")
  plt.title("Learning Curve (SUMO-RL)")
  plt.legend()
  plt.grid(True)

  plt.savefig(log_dir / "learning_curve.png")
  plt.show()
  print("学習曲線を learning_curve.png として保存しました")

env.close()