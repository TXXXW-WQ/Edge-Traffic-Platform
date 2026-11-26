from dataclasses import dataclass, field
import math
import traci


@dataclass
class SignalLockRecord:
  remaining: int
  indices: set[int] = field(default_factory=set)
  lanes: set[str] = field(default_factory=set)


class SupervisoryMonitor:
  """
    上位の監視層（Supervisory Layer）。
    事故停止中の車両レーンおよびその対向レーンへ流入する信号リンクを検知し、
    一定ステップ間 'r'（赤）に固定する。
    """

  def __init__(
      self,
      enabled: bool = True,
      hold_steps: int = 12,
      min_stopped_steps: int = 1,
      opposite_max_dist: float = 25.0,
  ):
    self.enabled = enabled
    self.hold_steps = hold_steps
    self.min_stopped_steps = min_stopped_steps
    self.opposite_max_dist = opposite_max_dist

    self._stopped_streak: dict[str, int] = {}
    self._locked_signals: dict[str, SignalLockRecord] = {}
    self._lane_cache: dict[str, set[str]] = {}
    self.intervention_count: int = 0
    self.event_logs: list[dict] = []

  def reset(self):
    """エピソード開始時に監視層の状態を初期化する。"""
    self._stopped_streak.clear()
    self._locked_signals.clear()
    self._lane_cache.clear()
    self.intervention_count = 0
    self.event_logs.clear()

  @staticmethod
  def _lane_vector_and_mid(lane_id: str):
    """レーンの単位方向ベクトル (dx, dy) と中点 (mx, my) を返す。"""
    shape = traci.lane.getShape(lane_id)
    if len(shape) < 2:
      return None
    x1, y1 = shape[0]
    x2, y2 = shape[-1]
    vx, vy = x2 - x1, y2 - y1
    length = math.hypot(vx, vy)
    if length < 1e-6:
      return None
    mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0

    return (vx / length, vy / length), (mx, my)

  def _find_opposite_lanes(self, target_lane_id: str) -> set[str]:
    """
        指定レーンの対向レーンIDを返す。
        1. キャッシュがあればそれを返す
        2. IDの '-' 反転候補があれば追加
        3. 座標・進行方向ベクトルが逆向きで近いレーンを探索
        """
    if target_lane_id in self._lane_cache:
      return self._lane_cache[target_lane_id]

    opposites: set[str] = set()
    all_lanes = traci.lane.getIDList()

    # 1. ID規則（'E2_0' <-> '-E2_0'）での候補
    if "_" in target_lane_id:
      edge_id, lane_suffix = target_lane_id.rsplit("_", 1)
      rev_edge_id = edge_id[1:] if edge_id.startswith("-") else f"-{edge_id}"
      candidate = f"{rev_edge_id}_{lane_suffix}"
      if candidate in all_lanes:
        opposites.add(candidate)

    # 2. 幾何学的な対向レーン探索（逆向きベクトル + 距離が近い）
    target_info = self._lane_vector_and_mid(target_lane_id)
    if target_info is not None:
      (tvx, tvy), (tmx, tmy) = target_info
      target_edge = traci.lane.getEdgeID(target_lane_id)

      for cand_lane in all_lanes:
        if cand_lane == target_lane_id or cand_lane.startswith(":"):
          continue
        if traci.lane.getEdgeID(cand_lane) == target_edge:
          continue

        cand_info = self._lane_vector_and_mid(cand_lane)
        if cand_info is None:
          continue
        (cvx, cvy), (cmx, cmy) = cand_info

        # 内積が -0.7 以下（約135度〜180度の逆方向）を対向方向とみなす
        dot = tvx * cvx + tvy * cvy
        dist = math.hypot(tmx - cmx, tmy - cmy)

        if dot <= -0.7 and dist <= self.opposite_max_dist:
          opposites.add(cand_lane)

    self._lane_cache[target_lane_id] = opposites
    return opposites

  @staticmethod
  def _collect_inflow_signal_indices(
      target_lanes: set[str],
  ) -> dict[str, set[int]]:
    """
        target_lanes（事故レーン＋対向レーン）へ流入する信号リンクのインデックスを
        {tls_id: {link_idx, ...}} で返す。
        """
    print(f"[対象レーン一覧 ({len(target_lanes)}件)]: {sorted(target_lanes)}")

    tls_to_indices: dict[str, set[int]] = {}

    for tls_id in traci.trafficlight.getIDList():
      controlled_links = traci.trafficlight.getControlledLinks(tls_id)
      matched: set[int] = set()

      for idx, connections in enumerate(controlled_links):
        for conn in connections:
          if not conn:
            continue
          from_lane, to_lane, _via_lane = conn
          if to_lane in target_lanes:
            matched.add(idx)
            print(
                f"  -> 信号機 [{tls_id}] (idx={idx}): {from_lane} から対象レーン"
                f" [{to_lane}] へ流入"
            )

      if matched:
        tls_to_indices[tls_id] = matched

    return tls_to_indices

  def _detect_accident_lanes(self) -> set[str]:
    """SUMOの停止状態(isStopped)を直接参照して事故レーンを検知する。"""
    accident_lanes: set[str] = set()

    for veh_id in traci.vehicle.getIDList():
      try:
        # <stop> や setStop() による強制停止・事故状態なら True になる
        if traci.vehicle.isStopped(veh_id):
          lane_id = traci.vehicle.getLaneID(veh_id)
          if lane_id and not lane_id.startswith(":"):
            accident_lanes.add(lane_id)
      except traci.exceptions.TraCIException:
        continue

    print(f"🚨 [事故検知] 停止車両レーン: {sorted(accident_lanes)}")
    return accident_lanes

  def step(self, current_step: int):
    """毎ステップ呼び出し、事故検知・赤固定登録・信号状態の上書き・解除を行う。"""
    if not self.enabled:
      return

    accident_lanes = self._detect_accident_lanes()

    if accident_lanes:
      monitored_lanes: set[str] = set(accident_lanes)
      opp_map: dict[str, list[str]] = {}
      for acc_lane in accident_lanes:
        opps = sorted(self._find_opposite_lanes(acc_lane))
        opp_map[acc_lane] = opps
        monitored_lanes.update(opps)

      targets = self._collect_inflow_signal_indices(monitored_lanes)
      for tls_id, idxs in targets.items():
        if tls_id not in self._locked_signals:
          self._locked_signals[tls_id] = SignalLockRecord(
              remaining=self.hold_steps,
              indices=set(idxs),
              lanes=set(monitored_lanes),
          )
          self.intervention_count += 1
          self.event_logs.append({
              "step": current_step,
              "event": "lock_start",
              "tls_id": tls_id,
              "accident_lanes": sorted(accident_lanes),
              "opposite_lanes": opp_map,
              "indices": sorted(idxs),
              "lanes": sorted(monitored_lanes),
          })
          print(
              f"🛡️ [監視層:赤固定開始] Step {current_step} | TLS '{tls_id}' "
              f"| links={sorted(idxs)} | acc={sorted(accident_lanes)} "
              f"| opp={opp_map}"
          )
        else:
          record = self._locked_signals[tls_id]
          record.indices |= idxs
          record.lanes |= monitored_lanes
          record.remaining = self.hold_steps

    expired: list[str] = []
    for tls_id, record in self._locked_signals.items():
      if record.remaining > 0:
        try:
          state_chars = list(traci.trafficlight.getRedYellowGreenState(tls_id))
          for idx in record.indices:
            if 0 <= idx < len(state_chars):
              state_chars[idx] = "r"
          traci.trafficlight.setRedYellowGreenState(tls_id, "".join(state_chars))
          record.remaining -= 1
        except traci.exceptions.TraCIException:
          expired.append(tls_id)
      else:
        expired.append(tls_id)

    for tls_id in expired:
      del self._locked_signals[tls_id]
      self.event_logs.append({
          "step": current_step,
          "event": "lock_release",
          "tls_id": tls_id,
      })
      print(f"🛡️ [監視層:赤固定解除] Step {current_step} | TLS '{tls_id}'")