from dataclasses import dataclass, field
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
  ):
    self.enabled = enabled
    self.hold_steps = hold_steps
    self.min_stopped_steps = min_stopped_steps

    self._stopped_streak: dict[str, int] = {}
    self._locked_signals: dict[str, SignalLockRecord] = {}
    self.intervention_count: int = 0
    self.event_logs: list[dict] = []

  def reset(self):
    """エピソード開始時に監視層の状態を初期化する。"""
    self._stopped_streak.clear()
    self._locked_signals.clear()
    self.intervention_count = 0
    self.event_logs.clear()

  @staticmethod
  def _find_opposite_lanes(target_lane_id: str) -> set[str]:
    """指定レーンの対向レーンID候補を返す。"""
    opposites: set[str] = set()

    if hasattr(traci.lane, "getOpposite"):
      try:
        opp = traci.lane.getOpposite(target_lane_id)
        if opp:
          opposites.add(opp)
      except traci.exceptions.TraCIException:
        pass

    if "_" in target_lane_id:
      edge_id, lane_suffix = target_lane_id.rsplit("_", 1)
      rev_edge_id = edge_id[1:] if edge_id.startswith("-") else f"-{edge_id}"
      candidate = f"{rev_edge_id}_{lane_suffix}"
      if candidate in traci.lane.getIDList():
        opposites.add(candidate)

    return opposites

  @staticmethod
  def _collect_inflow_signal_indices(
      target_lanes: set[str],
  ) -> dict[str, set[int]]:
    """
        target_lanes（事故レーン＋対向レーン）へ流入する信号リンクのインデックスを
        {tls_id: {link_idx, ...}} で返す。
        """
    tls_to_indices: dict[str, set[int]] = {}

    for tls_id in traci.trafficlight.getIDList():
      controlled_links = traci.trafficlight.getControlledLinks(tls_id)
      matched: set[int] = set()

      for idx, connections in enumerate(controlled_links):
        for conn in connections:
          if not conn:
            continue
          _from_lane, to_lane, _via_lane = conn
          if to_lane in target_lanes:
            matched.add(idx)

      if matched:
        tls_to_indices[tls_id] = matched

    return tls_to_indices

  def _detect_accident_lanes(self) -> set[str]:
    """一定ステップ以上停止している車両がいる非内部レーンを検知する。"""
    active_ids = set(traci.vehicle.getIDList())

    for stale_id in list(self._stopped_streak.keys()):
      if stale_id not in active_ids:
        del self._stopped_streak[stale_id]

    accident_lanes: set[str] = set()
    for veh_id in active_ids:
      try:
        if traci.vehicle.isStopped(veh_id):
          self._stopped_streak[veh_id] = self._stopped_streak.get(veh_id, 0) + 1
        else:
          self._stopped_streak[veh_id] = 0

        if self._stopped_streak[veh_id] >= self.min_stopped_steps:
          lane_id = traci.vehicle.getLaneID(veh_id)
          if lane_id and not lane_id.startswith(":"):
            accident_lanes.add(lane_id)
      except traci.exceptions.TraCIException:
        continue

    return accident_lanes

  def step(self, current_step: int):
    """毎ステップ呼び出し、事故検知・赤固定登録・信号状態の上書き・解除を行う。"""
    if not self.enabled:
      return

    accident_lanes = self._detect_accident_lanes()

    if accident_lanes:
      monitored_lanes: set[str] = set(accident_lanes)
      for acc_lane in accident_lanes:
        monitored_lanes |= self._find_opposite_lanes(acc_lane)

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
              "indices": sorted(idxs),
              "lanes": sorted(monitored_lanes),
          })
          print(
              f"🛡️ [監視層:赤固定開始] Step {current_step} | TLS '{tls_id}' "
              f"| links={sorted(idxs)} | lanes={sorted(monitored_lanes)}"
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