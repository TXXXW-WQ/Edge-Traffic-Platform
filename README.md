学習スクリプト実行
(単一エージェント時)
export SUMO_HOME="$(uv run python -c 'import sumo; print(sumo.SUMO_HOME)')"
uv run python src/edge_traffic_platform/minimal_train.py

(マルチエージェント時)
export SUMO_HOME="$(uv run python -c 'import sumo; print(sumo.SUMO_HOME)')"
uv run python src/edge_traffic_platform/Kirishima_agent.py

※ローカルで学習を実行する際はローカルが最新かどうか確認すること

sumo-gui
学習前
uv run python src/edge_traffic_platform/minimal_gui_check.py --random

学習前（事故あり）
uv run python src/edge_traffic_platform/minimal_gui_check.py --random --accident

学習後
uv run python src/edge_traffic_platform/minimal_gui_check.py

学習後（事故あり）
uv run python src/edge_traffic_platform/minimal_gui_check.py --accident

※GUIがうまく起動しないはWSLを再起動！


routeファイルを生成
※-pの値を変更することで交通量を変更(p秒に一台)
export SUMO_HOME="$(uv run python -c 'import sumo; print(sumo.SUMO_HOME)')"
uv run python "$SUMO_HOME/tools/randomTrips.py" \
  -n src/sumo/Kirishima_mini5.net.xml \
  -r src/sumo/Kirishima_mini5.rou.xml \
  -e 1000 \
  -p 3.0
  

Kirishima.net.xml用のrouteファイル生成
export SUMO_HOME="$(uv run python -c 'import sumo; print(sumo.SUMO_HOME)')"
uv run python "$SUMO_HOME/tools/randomTrips.py" \
  -n src/sumo/Kirishima.net.xml \
  -o src/sumo/trips.trips.xml \
  -r src/sumo/Kirishima.rou.xml \
  -e 1000 \
  -p 1.0 \
  --fringe-factor 10 \
  --min-distance 300 \
  --lanes \
  --speed-exponent 2.0 \
   --remove-loops \
  --validate