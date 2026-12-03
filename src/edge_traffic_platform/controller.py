from dataclasses import dataclass, field
import traci


@dataclass
class SignalLockRecord:
  remaining: int
  indices: set[int] = field(default_factory=set)
  lanes: set[str] = field(default_factory=set)


class SupervisoryMonitor:

  def __init__(
      self,
      enabled: bool = True,
      hold_steps: int = 12,
      min_stopped_steps: int = 1,
  ):
    self.enabled = enabled
    self.hold_steps = hold_steps
    self.min_stopped_steps = min_stopped_steps
    self.reset()

  def reset(self):
    self._locked_signals: dict[str, SignalLockRecord] = {}
    self._last_accident_lanes: set[str] = set()
    self.intervention_count = 0
    self.event_logs: list[dict] = []

  def _detect_accident_lanes(self) -> set[str]:
    """SUMOの停止状態(isStopped)から事故レーンを検知する。"""
    accident_lanes: set[str] = set()

    for veh_id in traci.vehicle.getIDList():
      try:
        if traci.vehicle.isStopped(veh_id):
          lane_id = traci.vehicle.getLaneID(veh_id)
          if lane_id and not lane_id.startswith(":"):
            accident_lanes.add(lane_id)
      except traci.exceptions.TraCIException:
        continue

    return accident_lanes

  @staticmethod
  def _get_same_road_lanes(lane_id: str) -> set[str]:
    """
    分割された同一方向道路の全レーンを取得する。
    例: '-E0.70_0' -> base_edge='-E0' -> {'-E0_0', '-E0.70_0'} のように
    手前の交差点出口から当該事故レーンまでの同一方向セグメントをすべて返す。
    """
    if "_" not in lane_id:
      return {lane_id}

    edge_id, _lane_idx = lane_id.rsplit("_", 1)
    base_edge = edge_id.split(".")[0]

    same_road_lanes: set[str] = set()
    for candidate_lane in traci.lane.getIDList():
      if candidate_lane.startswith(":") or "_" not in candidate_lane:
        continue
      cand_edge = candidate_lane.rsplit("_", 1)[0]
      if cand_edge == base_edge or cand_edge.startswith(f"{base_edge}."):
        same_road_lanes.add(candidate_lane)

    return same_road_lanes

  @staticmethod
  def _find_opposite_lanes(lane_id: str) -> set[str]:
    """
    指定レーンの対向レーン群（分割セグメント含む）を返す。
    例: '-E0.70_0' -> base_edge='-E0' -> 'E0', 'E0.xxx' の全レーン
    """
    if "_" not in lane_id:
      return set()

    edge_id, _lane_idx = lane_id.rsplit("_", 1)
    base_edge = edge_id.split(".")[0]
    opp_base = base_edge[1:] if base_edge.startswith("-") else f"-{base_edge}"

    opposite_lanes: set[str] = set()
    for candidate_lane in traci.lane.getIDList():
      if candidate_lane.startswith(":") or "_" not in candidate_lane:
        continue
      cand_edge = candidate_lane.rsplit("_", 1)[0]
      if cand_edge == opp_base or cand_edge.startswith(f"{opp_base}."):
        opposite_lanes.add(candidate_lane)

    return opposite_lanes

  @staticmethod
  def _collect_inflow_signal_indices(
      target_lanes: set[str],
      verbose: bool = False,
  ) -> dict[str, set[int]]:
    """target_lanes へ流入する信号リンクのインデックスを返す。"""
    if verbose:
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
            if verbose:
              print(
                  f"  -> 信号機 [{tls_id}] (idx={idx}): {from_lane}"
                  f" から対象レーン [{to_lane}] へ流入"
              )

      if matched:
        tls_to_indices[tls_id] = matched

    return tls_to_indices

  def step(self, current_step: int):
    """毎ティック呼び出し、事故検知・赤固定・事故解消時の解除を行う。"""
    if not self.enabled:
      return

    accident_lanes = self._detect_accident_lanes()

    # 新たな事故レーンが発生（または変化）したときだけログ出力＆対象リンク再計算
    new_accidents = accident_lanes - self._last_accident_lanes
    if new_accidents:
      print(f"🚨 [事故検知] 停止車両レーン: {sorted(accident_lanes)}")

      monitored_lanes: set[str] = set(accident_lanes)
      opp_map: dict[str, list[str]] = {}
      for acc_lane in accident_lanes:
        # 1. 事故レーンと同一道路の分割セグメント（手前の交差点出口 -E0_0 など）を追加
        same_road = self._get_same_road_lanes(acc_lane)
        monitored_lanes.update(same_road)

        # 2. 対向レーン（E0_0, E0.xxx_0 など）を追加
        opps = sorted(self._find_opposite_lanes(acc_lane))
        opp_map[acc_lane] = opps
        monitored_lanes.update(opps)

      targets = self._collect_inflow_signal_indices(
          monitored_lanes, verbose=True
      )
      for tls_id, idxs in targets.items():
        if not idxs:
          continue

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
              f"🛡️ [監視層:赤固定成功] Step {current_step} | TLS '{tls_id}' "
              f"| links={sorted(idxs)} | acc={sorted(accident_lanes)} "
              f"| opp={opp_map}"
          )
        else:
          record = self._locked_signals[tls_id]
          record.indices |= idxs
          record.lanes |= monitored_lanes

    # 今回の事故レーン状態を記憶
    self._last_accident_lanes = set(accident_lanes)

    # ロック中の信号機に対して、毎ティック赤('r')を上書きし続ける（無出力）
    resolved_tls: list[str] = []
    for tls_id, record in self._locked_signals.items():
      # 監視対象レーンから事故が解消していたら解除リストへ
      if not (record.lanes & accident_lanes):
        resolved_tls.append(tls_id)
        continue

      try:
        state_chars = list(traci.trafficlight.getRedYellowGreenState(tls_id))
        for idx in record.indices:
          if 0 <= idx < len(state_chars):
            state_chars[idx] = "r"
        traci.trafficlight.setRedYellowGreenState(tls_id, "".join(state_chars))
      except traci.exceptions.TraCIException:
        resolved_tls.append(tls_id)

    # 事故解消時のみ解除を実行して1回だけ出力
    for tls_id in resolved_tls:
      if tls_id in self._locked_signals:
        del self._locked_signals[tls_id]
        self.event_logs.append({
            "step": current_step,
            "event": "lock_release",
            "tls_id": tls_id,
        })
        print(f"🟢 [監視層:赤固定解除成功] Step {current_step} | TLS '{tls_id}'")