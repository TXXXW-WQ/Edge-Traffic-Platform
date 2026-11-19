import traci


def trigger_accident(
    step, accident_step=20, target_veh=None, duration=300, focus_gui=True
):
  """
    指定したステップで車両を急停止（事故）させ、GUIのカメラを自動フォーカスする関数
    """
  if step != accident_step:
    return

  vehicles = traci.vehicle.getIDList()
  if not vehicles:
    return

  # 候補リストを作成（指定車両があれば先頭に、なければ全車両）
  candidates = (
      [target_veh] if (target_veh and target_veh in vehicles) else list(vehicles)
  )

  for veh_id in candidates:
    try:
      edge_id = traci.vehicle.getRoadID(veh_id)
      # 交差点内（":"で始まるID）はスキップ
      if edge_id.startswith(":"):
        continue

      pos = traci.vehicle.getLanePosition(veh_id)
      lane_index = traci.vehicle.getLaneIndex(veh_id)
      lane_id = f"{edge_id}_{lane_index}"
      lane_len = traci.lane.getLength(lane_id)

      # 現在の速度と最大減速度から「安全な制動距離」を計算
      speed = traci.vehicle.getSpeed(veh_id)
      decel = traci.vehicle.getDecel(veh_id)
      # 停止に必要な距離 = v^2 / (2 * decel) + 安全マージン(5m)
      braking_dist = (speed**2) / (2.0 * max(decel, 1.0)) + 5.0
      stop_pos = pos + braking_dist

      # 現在の道路の残り長さで止まりきれない場合は次の候補車両へ
      if stop_pos >= lane_len - 1.0:
        continue

      # 1. 事故車の色を真っ赤に変更
      traci.vehicle.setColor(veh_id, (255, 0, 0, 255))

      # 2. 計算した安全な停止位置でストップさせる
      traci.vehicle.setStop(
          veh_id, edge_id, pos=stop_pos, laneIndex=lane_index, duration=duration
      )

      # 3. 事故現場に赤い目印（POI）を追加
      x, y = traci.vehicle.getPosition(veh_id)
      poi_id = f"accident_marker_{step}"
      traci.poi.add(
          poi_id, x, y, color=(255, 0, 0, 255), poiType="ACCIDENT", layer=10
      )

      # 4. SUMO-GUIのカメラを事故車両に自動ズーム＆追跡
      if focus_gui:
        try:
          traci.gui.trackVehicle("View #0", veh_id)
          traci.gui.setZoom("View #0", 500)
        except traci.exceptions.TraCIException:
          pass

      print("=" * 50)
      print(f"🚨 [ACCIDENT発生] Step: {step} (約 {step * 5} 秒経過)")
      print(f"   車両ID : {veh_id}")
      print(
          f"   道路ID : {edge_id} (車線 {lane_index}) / 停止予定位置:"
          f" {stop_pos:.1f}m"
      )
      print(f"   座標   : X={x:.1f}, Y={y:.1f}")
      print("=" * 50)

      # 1台成功したらループ終了
      return

    except traci.exceptions.TraCIException:
      continue

  print(
      f"[Step {step}]"
      " 制動距離を確保できる車両が見つからなかったため事故をスキップしました。"
  )