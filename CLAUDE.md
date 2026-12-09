# CLAUDE.md

このファイルは、このリポジトリで作業する Claude Code (claude.ai/code) へのガイダンスです。

## 言語設定
- 常に日本語で会話する
- コメントも日本語で記述する
- エラーメッセージの説明も日本語で行う
- ドキュメントも日本語で生成する

## 概要

SUMO 上で強化学習による交通信号制御を行うプロジェクト。`sumo-rl` 経由で stable-baselines3 の DQN エージェントが信号フェーズを学習する。ルールベースの**監視層**が事故を検知すると、該当する信号リンクを RL の判断より優先して赤に固定する。コードのコメント、ログ出力、コミットメッセージは日本語。

## コマンド

依存関係は `uv` で管理する（Python バージョンは `.python-version`）。テストスイート、リンター設定、ビルド手順はない。スクリプトは `src/sumo/...`、`logs/`、`dqn/` をリポジトリ相対パスで参照するので、必ずリポジトリルートから実行する。

学習や SUMO ツールの実行前に `SUMO_HOME` を設定する:

```bash
export SUMO_HOME="$(uv run python -c 'import sumo; print(sumo.SUMO_HOME)')"
```

学習（GUI なし）:

```bash
uv run python src/edge_traffic_platform/minimal_train.py      # 単一エージェント（sumo-rl 同梱の single-intersection）
uv run python src/edge_traffic_platform/Kirishima_agent.py    # マルチエージェント（Kirishima ネットワーク、現在のメイン対象）
```

sumo-gui での動作確認（`logs/tripinfo.xml` を出力し、車両1台あたりの平均待ち時間を表示する）:

```bash
uv run python src/edge_traffic_platform/minimal_gui_check.py                        # 学習後モデル
uv run python src/edge_traffic_platform/minimal_gui_check.py --random               # ランダム行動（学習前相当）
uv run python src/edge_traffic_platform/minimal_gui_check.py [--random] --accident  # 事故を発生させ監視層を有効化
```

WSL で sumo-gui が起動しない場合は、WSL を再起動すれば直る。

ルートファイルは SUMO の `randomTrips.py` で再生成する（`-p` は車両の発生間隔[秒]で、交通量を決める）。Kirishima 用は固有のオプションを使うので、自分で組み立てずに README.md のコマンドをそのまま使う。

## アーキテクチャ

- **ネットワーク**（`src/sumo/`）: `kousaten5`（簡易交差点×5）、`complex`、`Kirishima`（実道路ネットワーク、現在のメイン対象）。各 `*.net.xml` に対応する `*.rou.xml` がある。
- **マルチエージェント学習の構成**（`Kirishima_agent.py`、`kousaten5_agent.py`、`minimal_train_multiagent.py`）:
  - 処理の流れは `sumo_rl.parallel_env` → supersuit の `pad_observations_v0` / `pad_action_space_v0` → `pettingzoo_env_to_vec_env_v1` → `concat_vec_envs_v1` → `VecMonitor`。パディングは、信号機ごとに観測次元とフェーズ数が異なるために必要。
  - 全信号機を**1つの共有 DQN ポリシー**で制御する。
  - モデルは `dqn/*.zip`、モニター CSV と `learning_curve.png` は `logs/` に保存される。
  - VecMonitor はエージェントごとに1行記録するので、エピソード報酬は `num_agents` 行ごとに集計する。
- **評価 / GUI**（`minimal_gui_check.py`）: 同じパディングラッパーを適用し（VecEnv 化はしない）、エージェントごとに `model.predict` を呼ぶ。net/route ファイルと読み込むモデルファイルはハードコードされている。モデルを学習したネットワークと一致しているか確認すること（例: Kirishima なら `dqn_Kirishima.zip`）。
- **事故発生**（`accident.py` の `trigger_accident`）: 指定した RL ステップで、現在のレーン上で安全に停止できる車両を選ぶ。その車両に `traci.vehicle.setStop` をかけ、赤く着色し、POI を追加して GUI カメラを追従させる。
- **監視層**（`controller.py` の `SupervisoryMonitor`）:
  - `traci.vehicle.isStopped` が真の車両がいるレーンを事故レーンとして検知する。
  - 事故レーンを、同一道路の分割セグメント（`-E0.70` などのエッジ ID は基底 `-E0` を共有する）と対向方向（`E0` ↔ `-E0`）に広げる。
  - それらのレーンへ流入する信号リンクのインデックスを求め、事故が解消するまで毎ティック `r` で上書きする。
- **sumo-rl へのフック**: 監視層は RL ステップ（`delta_time`、Kirishima では5秒）ではなく、SUMO の1秒ティックごとに動かす必要がある。そのため `minimal_gui_check.py` が `env.unwrapped.env._sumo_step` をモンキーパッチしている。これで赤固定は、RL エージェントがフェーズを設定した後、`traci.simulationStep()` の前に適用される。どちらかを変更するときはこの順序を保つこと。

## 作業上の注意
- `/src`以外の場所は触らない
