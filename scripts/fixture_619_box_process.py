"""Independent synthetic task 05 landing timestamps for the local rehearsal."""

from scene_memory.v6_box_process import requires


def attach(packet, data):
    """Add the declared process attachment to the fixture callback result."""
    req = packet["request"]
    if "process" not in packet.get("attachments", ()) or not requires(req):
        return data
    view = data["view"]
    action = req["after_call"]
    t = int(action.rsplit(".", 1)[-1]) * 100
    common = dict(run_id=packet["run_id"], task_id=req["task_id"], action_id=action,
                  native_call_id="native-" + action, before="sim-003", after=view["frame_id"],
                  box_id=view["box_id"], mat_id=view["mat_id"], clock_id=view["clock_id"],
                  method="independent_observation", verified=True)
    spans = [
        ("lift", 1.15, 1.20),
        ("contact", 2.20, 2.25),
        ("stable", 2.40, 2.45),
        ("release", 3.03, 3.05),
        ("withdraw", 3.30, 3.40),
        ("continuous_two_hand_hold", 1.11, 2.30),
    ]
    events = [dict(common, kind=phase, source_ref=f"box-process-{action}-{phase}", interval_s=[t + lo, t + hi])
              for phase, lo, hi in spans]
    return dict(data, process=dict(events=events))
