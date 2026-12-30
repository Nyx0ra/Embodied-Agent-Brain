"""Evidence callbacks for one native 619 host. No sensor, planner or transport.

The host supplies original bytes and independent records, outside model arguments.
The host remains the only owner of action progress, recovery and authorizations.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from stat import S_ISREG

from core.structured_output import strict_json
from .action_evidence import EvidenceError, _id, require_evidence as _require
from .dexhand_camera import _images, dexhand_pair_advanced
from .field_rack_review import _check_cpu, _marks, _project as project_marks
from .station_frame import camera_source, exposure_bounds, normalize_initial_coral_frame
from .topagent_cycle import handoff_problem
from .topagent_effect import _external, _latest_frame
from .topagent_handoff import _latest
from .topagent_inventory import _context, observation_inventory
from .topagent_observation_needs import _input_issue, _project
from .topagent_story import _FRAME
from .v6_log import _matches, digest


_EFFECT_FIELDS = ("raw", "raw_plan", "review_bytes", "review", "effect", "process")
_FRAME_MAX_AGE_NS = 250_000_000
_NON_PIXEL_SKILLS = frozenset({
    "place_seat", "place_water", "open_drawer", "put_bowl", "close_drawer",
    "discard_carton", "discard_right", "move_box", "retrieve_cup", "place_demo_bowl",
    "tilt_empty", "shelve_bowl", "stage_blue", "store_old_cup",
})
_UNPARSED = object()


@dataclass
class _Record:
    raw: bytes
    checksum: str
    signature: tuple | None
    value: object = _UNPARSED


def _file_signature(path):
    stat = path.stat(follow_symlinks=False)
    _require(S_ISREG(stat.st_mode), "linked_story_record")
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()


def _check_pair(meta, jpeg, depth, old):
    normalize_initial_coral_frame(jpeg, meta)
    if camera_source(meta, default="coral") != "dexhand":
        _require(depth is None and meta.get("depth_sha256") is None, "unexpected_unlinked_depth")
        return
    _require(type(depth) is bytes and len(depth) == meta["dexhand"]["png"]
             and sha256(depth).hexdigest() == meta["depth_sha256"], "invalid_paired_depth")
    _images(jpeg, depth)
    if old:
        _require(camera_source(old) == "dexhand", "camera_source_changed")
        dexhand_pair_advanced(old["dexhand"], meta["baseline_dexhand"])
        previous, current = old["dexhand"]["meta"], meta["dexhand"]["meta"]
        _require(all(previous.get(k) == current.get(k) for k in ("intrinsics", "depth_units_m_per_count"))
                 and all(previous["depth"][k] < current["depth"][k] for k in ("frame_number", "timestamp_ms")),
                 "changed_profile_or_reused_depth")


def _frame_claims(row, data, capture):
    """Optional frame identifiers are constraints too, including on historical review."""
    expected = {key: data[key] for key in (*_FRAME, "source_id", "frame_id", "camera_session",
                "device_timestamp_ms", "web_frame_id", "receipt_sha256") if key in data}
    expected.update(clock_ref=capture["clock_ref"], timestamp_source=capture["timestamp_source"],
                    exposure_error_ns=capture.get("exposure_error_ns", 0))
    if camera_source(capture, default="coral") == "dexhand":
        depth = capture["dexhand"]["meta"]["depth"]
        expected.update(depth_sha256=capture["depth_sha256"], depth_frame_id=depth["frame_number"],
                        depth_timestamp_ms=depth["timestamp_ms"])
    else:
        _require(row.get("source_kind") != "rgbd" and
                 not any(k in row for k in ("depth_sha256", "depth_frame_id", "depth_timestamp_ms")),
                 "unlinked_depth_claim")
    _require(all(_matches(row, **{k: value}) for k, value in expected.items() if k in row)
             and ("web_frame_id" not in row or row.get("web_frame_id") == data.get("web_frame_id")),
             "conflicting_frame_reference")


def _inventory(packet, jpeg, data):
    """CPU, original detector and B operator records retain separate provenance."""
    inventory, detector = packet.get("inventory"), packet.get("detector")
    relations, operator = packet.get("relations"), packet.get("operator")
    _require((inventory is None or detector is None) and (operator is None or
             detector is None and relations is None and data["source_kind"] == "dexhand"),
             "ambiguous_inventory_source")
    for record in (inventory, relations, operator, packet.get("state")):
        if isinstance(record, dict):
            _frame_claims(record, data, packet["capture"])
    if detector is not None:
        result = observation_inventory(jpeg, data, detector, relations=relations)
    else:
        cpu = None
        if inventory is not None:
            _require(_matches(inventory, **_context(jpeg, data, data["frame_id"]),
                              source_kind=data["source_kind"], synthetic=False)
                     and not _input_issue(inventory) and "observation_id" not in inventory,
                     "unlinked_observation_inventory")
            if "detector_receipt" in inventory:
                cpu = _check_cpu(jpeg, data, inventory)
        if operator is not None:
            _require(inventory is None or cpu is not None, "operator_requires_independent_cpu_or_no_detector")
            units = packet["capture"]["dexhand"]["meta"]["depth_units_m_per_count"]
            marks = _marks(operator, data, packet["depth"], units)
            _require(all(p["depth_m"] for p in marks), "missing_point_depth")
            result, reason = project_marks(data, cpu, operator)
            _require(result is not None, reason)
        else:
            _require(inventory is not None, "same_frame_objects_required")
            if relations is not None:
                _require("relation_evidence" not in inventory, "ambiguous_relation_source")
                inventory = dict(inventory, relation_evidence=relations)
            result = _project(inventory)
    _require(not _input_issue(result) and isinstance(result.get("receipt_sha256"), str)
             and re.fullmatch("[0-9a-f]{64}", result["receipt_sha256"]), "invalid_inventory_receipt")
    if "state" in packet:
        state = packet["state"]
        _require(_external(state) and state.get("source_kind") in ("sensor_review", "visual_review", "rgbd")
                 and _matches(state, independent_of_executor=True, **{k: data[k] for k in _FRAME})
                 and _id(state.get("review_ref")), "unlinked_robot_state")
        for field in ("robot_station", "held", "pose_id"):
            if field in state:
                _require((_id(state[field]) or field == "held" and state[field] is None)
                         and (field not in result or _matches(result, **{field: state[field]})),
                         "conflicting_robot_state")
                result[field] = state[field]
    return result


class StoryEvidence:
    """Pass ports() to start_story together with the story's catalog and station profiles.

    frame_source(ctx) returns a packet containing capture, jpeg and (for DexHand)
    depth bytes. capture is the original host-linked metadata plus map_version,
    timestamp_source='exposure', exposure_ns, clock_id and clock_ref identifying
    the sensor clock calibration. Also supply inventory or detector, optionally
    relations, or a B operator record. A separate independent state record can
    associate robot_station, held and pose_id with the same observation.
    A terminal shelf frame only needs the pair.
    review_source(obs), cup_source(step_id, obs) and effect_source(ctx) use the
    native story/step provider contracts. clock() returns (clock_id, now_ns).

    skill_freshness maps non-pixel skills to {max_age_ns, source_ref} from a
    reviewed host configuration. The default frame age limit is 250 ms.
    An extension also requires unchanged_source(ctx, obs) to independently
    return the current call, skill, step and original observation scope along
    with a source_ref, unchanged=True and interval_ns in the exposure clock.
    That interval must span the exposure through a new check at the handoff.
    The source must invalidate on scene changes or loss of coverage.

    Use a dedicated folder per run to retain originals before deliver, including
    refused returns. Without a folder this instance can only inspect observations.
    Reopening keeps accepted receipts and historical reviews, never a live frame.
    """

    def __init__(self, run_id, task_id, *, folder=None, frame_source=None, review_source=None,
                 cup_source=None, effect_source=None, clock=None, skill_freshness=None,
                 unchanged_source=None):
        _require(_id(run_id) and _id(task_id), "invalid_story_scope")
        self.scope = dict(run_id=run_id, task_id=task_id)
        self.folder = Path(folder) if folder is not None else None
        self.frame_source, self.review_source = frame_source, review_source
        self.cup_source, self.effect_source, self.clock = cup_source, effect_source, clock
        self._skill_freshness = deepcopy(skill_freshness) if skill_freshness is not None else {}
        _require(isinstance(self._skill_freshness, dict) and (not self._skill_freshness
                 or callable(unchanged_source) and callable(clock))
                 and all(skill in _NON_PIXEL_SKILLS and isinstance(policy, dict)
                         and set(policy) == {"max_age_ns", "source_ref"}
                         and type(policy["max_age_ns"]) is int and policy["max_age_ns"] > _FRAME_MAX_AGE_NS
                         and _id(policy["source_ref"])
                         for skill, policy in self._skill_freshness.items()), "invalid_skill_freshness")
        self._unchanged_source = unchanged_source
        self._records = {}
        self._current = self._inflight = None
        self._cutoff = 0
        self.last_issue = None
        if self.folder is not None:
            self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            _require(not self.folder.is_symlink(), "linked_evidence_directory")
            self._pin("session", self.scope)
            for entry in self.folder.glob("change-*.json"):
                event = self._read(entry.name)
                _require(_matches(event, **self.scope) and type(event.get("seq")) is int
                         and event["seq"] >= 0, "invalid_invalidation")
                self._cutoff = max(self._cutoff, event["seq"])

    def ports(self):
        return {name: getattr(self, name) for name in (
            "frame_for", "inventory_for_frame", "review_for", "receipt_for",
            "effect_for", "cup_before", "still_current", "invalidated_seq")}

    def _scope(self, ctx):
        _require(self.scope == dict(run_id=ctx.run_id, task_id=ctx.task_id), "foreign_story_scope")

    def _record(self, name):
        record = self._records.get(name)
        if self.folder is None:
            if record is None:
                raise FileNotFoundError(name)
            return record
        path = self.folder / name
        signature = _file_signature(path)
        if record is not None and record.signature == signature:
            return record
        raw = path.read_bytes()
        _require(_file_signature(path) == signature, "changed_story_record")
        checksum = sha256(raw).hexdigest()
        _require(record is None or record.checksum == checksum, "changed_story_record")
        record = _Record(raw, checksum, signature)
        self._records[name] = record
        return record

    def _read(self, name):
        record = self._record(name)
        if record.value is _UNPARSED:
            try:
                record.value = strict_json(record.raw)
            except ValueError as exc:
                raise EvidenceError("invalid_story_record") from exc
        return deepcopy(record.value)

    def _required(self, name, *, checksum=False):
        try:
            return self._record(name).checksum if checksum else self._read(name)
        except OSError:
            raise EvidenceError("missing_story_record") from None

    def _pin(self, key, value, *, extension=".json", once=False):
        """Only immutable host inputs. Never replace an accepted observation or return."""
        name = key + extension
        raw = value if type(value) is bytes else _encoded(value)
        try:
            prior = self._record(name)
        except FileNotFoundError:
            _require(name not in self._records, "missing_story_record")
            signature = None
            if self.folder is not None:
                path = self.folder / name
                with path.open("xb") as stream:
                    stream.write(raw)
                signature = _file_signature(path)
            self._records[name] = _Record(raw, sha256(raw).hexdigest(), signature)
        else:
            _require(not once and raw == prior.raw, "changed_or_replayed_story_record")

    def invalidate(self, session, reason):
        """Called for a wait, station change or intervention. Never touches host progress."""
        self._scope(session)
        seq = session.state["seq"]
        _require(type(seq) is int and seq >= self._cutoff and _id(reason), "invalid_invalidation")
        self._current, self._cutoff = None, seq
        event = dict(self.scope, seq=seq, reason=reason)
        self._pin("change-" + digest(event), event)

    def invalidated_seq(self):
        return self._cutoff

    def frame_for(self, ctx):
        self._scope(ctx)
        self._current = None
        target = ctx.target["call_id"] if ctx.target else None
        packet = None
        try:
            _require(ctx.skill == "observe" and _id(ctx.call_id) and ctx.call_id != target,
                     "independent_observation_call_required")
            _require(callable(self.frame_source), "current_camera_packet_required")
            packet = deepcopy(self.frame_source(ctx))
            _require(_external(packet), "current_camera_packet_required")
            meta, jpeg = packet["capture"], packet["jpeg"]
            key = digest(ctx.call_id)
            _require(_matches(meta, **self.scope, observation_call_id=ctx.call_id)
                     and meta.get("after_call_id") == target and not meta.get("before_control_return")
                     and ("scene_version" not in meta or _matches(meta, scene_version=ctx.scene_version + 1)),
                     "unlinked_camera_packet")
            previous = _latest(ctx.observations)
            old = self._required("capture-" + digest(previous["after_call"]) + ".json") if previous else None
            _check_pair(meta, jpeg, packet.get("depth"), old)
            self._pin("capture-" + key, meta, once=True)
            self._pin("rgb-" + key, jpeg, extension=".jpg")
            if packet.get("depth") is not None:
                self._pin("depth-" + key, packet["depth"], extension=".png")
            _require(_id(meta.get("map_version")), "observation_map_version_required")
            _require(_matches(meta, timestamp_source="exposure") and _id(meta.get("clock_id"))
                     and _id(meta.get("clock_ref")) and type(meta.get("exposure_ns")) is int
                     and meta["exposure_ns"] >= 0, "calibrated_exposure_required")
            earliest, latest = exposure_bounds(meta)
            if old:
                _require(old["clock_id"] == meta["clock_id"] and exposure_bounds(old)[1] < earliest,
                         "fresh_exposure_required")
            if callable(self.clock):
                clock_id, now_ns = self.clock()
                _require(type(now_ns) is int and clock_id == meta["clock_id"] and latest <= now_ns,
                         "future_or_unlinked_exposure")
            if target:
                receipt = self.receipt_for(ctx.run_id, ctx.task_id, target)
                problem = handoff_problem(receipt, clock_id=meta["clock_id"], exposure_ns=earliest)
                _require(not problem, problem)
            self._current = (key, ctx.scene_version + 1, packet)
            self.last_issue = None
            return deepcopy(meta), jpeg
        except (ValueError, KeyError, TypeError, AttributeError, OSError, OverflowError) as exc:
            self.last_issue = dict(observation_call_id=ctx.call_id, after_call_id=target,
                                   reason=str(exc) if isinstance(exc, ValueError) else type(exc).__name__)
            if self.folder and isinstance(packet, dict):
                # Preserve even a mismatched pair. Do not index it as an observation.
                refused = dict(self.last_issue, **self.scope)
                for field, ext in (("jpeg", ".jpg"), ("depth", ".png")):
                    raw = packet.get(field)
                    if type(raw) is bytes:
                        key = "refused-" + sha256(raw).hexdigest()
                        self._pin(key, raw, extension=ext)
                        refused[field] = key + ext
                try:
                    refused["capture"] = packet.get("capture")
                    digest(refused)
                except (TypeError, ValueError):
                    refused.pop("capture")
                    refused["invalid_capture_metadata"] = True
                self._pin("refused-frame-" + digest(refused), refused)
            raise

    def inventory_for_frame(self, jpeg, data):
        _require(self._current, "current_camera_packet_required")
        key, version, packet = self._current
        meta = packet["capture"]
        _require(jpeg == packet["jpeg"] and _matches(
            data, **self.scope, observation_call_id=meta["observation_call_id"], scene_version=version,
            source_kind=camera_source(meta, default="coral"), source_id=meta["serial"], frame_id=meta["frame_id"],
            camera_session=meta["session"], image_sha256=meta["sha256"], map_version=meta["map_version"],
            after_call_id=meta.get("after_call_id"), device_timestamp_ms=meta["device_timestamp_ms"],
            clock_id=meta["clock_id"], timestamp_source="exposure", exposure_ns=meta["exposure_ns"])
            and data.get("web_frame_id") == meta.get("web_frame_id")
            and exposure_bounds(data) == exposure_bounds(meta), "different_inventory_frame")
        inputs = {k: packet[k] for k in ("inventory", "detector", "operator", "relations", "state") if k in packet}
        self._pin("inventory-" + key, inputs)
        try:
            return _inventory(packet, jpeg, data)
        except (ValueError, KeyError, TypeError, AttributeError, OSError, OverflowError) as exc:
            self.last_issue = dict(observation_call_id=meta["observation_call_id"],
                                   reason=str(exc) if isinstance(exc, ValueError) else type(exc).__name__)
            raise

    def _observation(self, obs, *, replay=False):
        data, oid = obs["data"], obs["observation_id"]
        key = digest(obs["after_call"])
        meta = self._required("capture-" + key + ".json")
        _frame_claims(data, data, meta)
        _require(_id(oid) and _matches(obs, subject="world", scene_version=data["scene_version"])
                 and _matches(data, **self.scope, observation_call_id=obs["after_call"],
                              after_call_id=obs["target_call_id"], image_sha256=meta["sha256"],
                              frame_id=meta["frame_id"], camera_session=meta["session"],
                              source_kind=camera_source(meta, default="coral"), source_id=meta["serial"],
                              device_timestamp_ms=meta["device_timestamp_ms"], synthetic=False,
                              clock_id=meta["clock_id"], exposure_ns=meta["exposure_ns"],
                              timestamp_source="exposure", map_version=meta["map_version"])
                 and _matches(meta, **self.scope, observation_call_id=obs["after_call"])
                 and exposure_bounds(data) == exposure_bounds(meta)
                 and data.get("web_frame_id") == meta.get("web_frame_id")
                 and meta.get("after_call_id") == obs["target_call_id"], "foreign_observation")
        for name, field in (("rgb-" + key + ".jpg", "sha256"), ("depth-" + key + ".png", "depth_sha256")):
            if field == "sha256" or data["source_kind"] == "dexhand":
                _require(self._required(name, checksum=True) == meta[field], "changed_original_frame")
        # A terminal shelf image has no detector inventory. For all other
        # frames preserve the detector, relation, state and operator originals.
        inputs = self._required("inventory-" + key + ".json") if "inventory_scope" in data else None
        link = dict(observation_id=oid, data_sha256=digest(data), capture_sha256=digest(meta),
                    inputs_sha256=digest(inputs))
        if replay:
            _require(self._required("observation-" + key + ".json") == link, "changed_observation_link")
        else:
            self._pin("observation-" + key, link)
        return data

    def review_for(self, obs):
        # A historical review has its own saved record and original links.
        index = digest(obs["after_call"])
        recorded = self.review_source is None or not self._current or self._current[0] != index
        return self._review(obs, index, recorded=recorded)

    def _review(self, obs, index, *, recorded):
        key = "review-" + index
        data = self._observation(obs, replay=recorded)
        if recorded:
            row = self._required(key + ".json")
        else:
            row = deepcopy(self.review_source(deepcopy(obs)))
        _require(_external(row) and row.get("source_kind") in ("sensor_review", "visual_review", "rgbd")
                 and _matches(row, **{k: data[k] for k in _FRAME}, observation_id=obs["observation_id"],
                              independent_of_executor=True)
                 and _external(row.get("facts")) and _id(row.get("review_ref")),
                 "independent_same_frame_review_required")
        capture = self._required("capture-" + index + ".json")
        _frame_claims(row, data, capture)
        _frame_claims(row["facts"], data, capture)
        profile = row.get("operation_envelope")
        if isinstance(profile, dict) and isinstance(profile.get("measurement"), dict):
            _frame_claims(profile["measurement"], data, capture)
        _require("receipt_sha256" not in row or _matches(data, receipt_sha256=row["receipt_sha256"]),
                 "unlinked_inventory_receipt")
        link = dict(observation_id=obs["observation_id"], review_sha256=digest(row))
        if recorded:
            _require(self._required("review-link-" + index + ".json") == link, "changed_review_link")
        else:
            self._pin(key, row)
            self._pin("review-link-" + index, link)
        if obs["target_call_id"]:
            sources = self._effect_sources(obs)
            if sources:
                row = dict(row, effect_sources=sources)
        return row

    def _effect_sources(self, obs):
        """Check the files the original verifier used, without calling it a second time."""
        target = [obs["target_call_id"], obs["observation_id"]]
        index = "effect-index-" + digest(target) + ".json"
        try:
            record = self._read(index)
        except FileNotFoundError:
            _require(index not in self._records, "missing_effect_index")
            return None
        _require(record["target"] == target and _id(record.get("step_id")), "changed_effect_scope")
        key = digest([record["step_id"], *target])
        for field, checksum in record["sources"].items():
            _require(field in _EFFECT_FIELDS, "invalid_effect_source")
            _require(self._required(field + "-" + key + ".json", checksum=True) == checksum,
                     "changed_effect_source")
        sources = dict(record["sources"])
        if "cup_before" in record:
            prior = record["cup_before"]
            original = self._required("cup-" + digest([record["step_id"], prior["observation_id"]]) + ".json")
            _require(digest(original) == prior["sha256"], "changed_cup_preflight")
            sources["cup_before"] = prior["sha256"]
        return sources

    def cup_before(self, step_id, obs):
        data = self._observation(obs)
        _require(_id(step_id) and callable(self.cup_source) and data["after_call_id"] is None,
                 "independent_cup_review_required")
        goal, row = deepcopy(self.cup_source(step_id, deepcopy(obs)))
        _require(_external(row) and _matches(row, **self.scope, observation_id=obs["observation_id"],
                  step_id=step_id, independent_of_executor=True, **{k: data[k] for k in (
                      "image_sha256", "evidence_ref", "clock_id", "exposure_ns")})
                 and all(k not in row or _matches(data, **{k: row[k]}) for k in (*_FRAME, "exposure_error_ns")),
                 "unlinked_cup_review")
        _frame_claims(row, data, self._required("capture-" + digest(obs["after_call"]) + ".json"))
        self._pin("cup-" + digest([step_id, obs["observation_id"]]), dict(goal=goal, review=row))
        return goal, row

    def still_current(self, ctx, obs):
        """The host checks approval and control separately at the handoff."""
        if not self._current or self.folder is None or not callable(self.clock):
            return False
        try:
            self._scope(ctx)
            current = self._current
            key, version, _ = current
            data = obs["data"]
            if (version != ctx.scene_version or version != obs["scene_version"] or obs["seq"] <= self._cutoff
                    or key != digest(obs["after_call"]) or data["after_call_id"] is not None
                    or _latest(ctx.observations) != obs):
                return False
            # A cache hit alone does not establish a valid link. Verify the
            # same claims and digests without querying the provider twice.
            if "review-link-" + key + ".json" in self._records:
                self._review(obs, key, recorded=True)
            else:
                self.review_for(obs)
            earliest, latest = exposure_bounds(data)
            clock_id, now_ns = self.clock()
            if clock_id != data["clock_id"] or type(now_ns) is not int or now_ns < latest:
                return False
            if now_ns <= earliest + _FRAME_MAX_AGE_NS:
                return self._current is current
            policy = self._skill_freshness.get(ctx.skill)
            if not policy or now_ns > earliest + policy["max_age_ns"] or self._current is not current:
                return False
            return self._unchanged_since_approval(ctx, obs, current, policy, now_ns, earliest)
        except (EvidenceError, OSError):
            return False

    def _unchanged_since_approval(self, ctx, obs, current, policy, checked_after_ns, earliest):
        data = obs["data"]
        if not (_id(ctx.call_id) and _id(ctx.step_id) and callable(ctx.emit)):
            return False
        row = self._unchanged_source(ctx, deepcopy(obs))
        if (not _external(row) or row.get("source_kind") not in ("sensor_review", "visual_review", "rgbd")
                or not _matches(row, **self.scope, skill=ctx.skill, step_id=ctx.step_id, call_id=ctx.call_id,
                                observation_id=obs["observation_id"], scene_version=ctx.scene_version,
                                image_sha256=data["image_sha256"], clock_id=data["clock_id"],
                                unchanged=True, independent_of_executor=True)
                or not _id(row.get("source_ref"))):
            return False
        span = row.get("interval_ns")
        clock_id, now_ns = self.clock()
        if (not isinstance(span, list) or len(span) != 2 or any(type(t) is not int for t in span)
                or clock_id != data["clock_id"] or type(now_ns) is not int
                or not 0 <= span[0] <= earliest <= checked_after_ns <= span[1] <= now_ns
                <= min(earliest + policy["max_age_ns"], span[1] + _FRAME_MAX_AGE_NS)
                or self._current is not current):
            return False
        # A longer budget for human approval never extends the age of the
        # independent handoff check itself, including time spent recording it.
        recorded_after = now_ns
        ctx.emit("approval_scene_rechecked", observation=obs["observation_id"],
                 source_ref=row["source_ref"], policy_ref=policy["source_ref"], interval_ns=span.copy())
        clock_id, now_ns = self.clock()
        return (self._current is current and clock_id == data["clock_id"] and type(now_ns) is int
                and recorded_after <= now_ns <= min(earliest + policy["max_age_ns"], span[1] + _FRAME_MAX_AGE_NS))

    def deliver(self, session, reply):
        """Save before native synchronous callbacks. Only the host accepts or refuses a return."""
        self._scope(session)
        _require(self.folder is not None and self._inflight is None, "dedicated_receipt_storage_required")
        raw = reply if type(reply) is bytes else _encoded(reply)
        checksum = sha256(raw).hexdigest()
        self._pin("delivery-" + checksum, raw)
        envelope = strict_json(raw)
        pending = session.pending or {}
        cid = pending.get("call_id")
        terminal = (pending.get("kind") in ("external", "unknown_outcome")
                    and _matches(envelope, **self.scope, call_id=cid, scene_version=pending["scene_version"])
                    and isinstance(envelope.get("result"), dict)
                    and envelope["result"].get("status") in ("ok", "failed", "rejected"))
        if terminal:
            accepted = self.receipt_for(self.scope["run_id"], self.scope["task_id"], cid)
            _require(accepted is None or digest(accepted) == digest(envelope), "different_accepted_receipt")
            self._inflight = (cid, checksum)
        try:
            result = session.deliver(envelope)
            if terminal:
                self._pin("accepted-" + digest(cid), dict(call_id=cid, delivery_sha256=checksum))
            return result
        finally:
            self._inflight = None

    def receipt_for(self, run_id, task_id, call_id):
        if not _matches(self.scope, run_id=run_id, task_id=task_id) or not _id(call_id):
            return None
        try:
            if self._inflight and self._inflight[0] == call_id:
                checksum = self._inflight[1]
            else:
                index = self._read("accepted-" + digest(call_id) + ".json")
                checksum = index["delivery_sha256"]
                _require(_matches(index, call_id=call_id) and re.fullmatch("[0-9a-f]{64}", checksum),
                         "foreign_receipt_index")
            name = "delivery-" + checksum + ".json"
            _require(self._record(name).checksum == checksum, "changed_original_return")
            row = self._read(name)
            _require(_matches(row, **self.scope, call_id=call_id), "foreign_return")
            return row
        except FileNotFoundError:
            return None

    def effect_for(self, ctx):
        """Retain the provider's source records. Native shelf/cup verifiers determine the effect."""
        self._scope(ctx)
        if not self.effect_source or ctx.skill != "verify_effect" or not ctx.target:
            return {}
        obs = _latest_frame(ctx)
        if not obs or obs["seq"] <= self._cutoff:
            return {}
        data = self._observation(obs)
        cid = ctx.target["call_id"]
        receipt = self.receipt_for(ctx.run_id, ctx.task_id, cid)
        if (ctx.step_id != ctx.target["step_id"] or not _matches(receipt, scene_version=ctx.target["scene_version"])
                or handoff_problem(receipt, clock_id=data["clock_id"], exposure_ns=exposure_bounds(data)[0])):
            return {}
        bundle = deepcopy(self.effect_source(ctx))
        if not bundle:
            return {}
        if isinstance(bundle, tuple) and len(bundle) == 2:
            bundle = dict(effect=bundle[0], review_bytes=bundle[1])
        _require(isinstance(bundle, dict), "invalid_effect_record")
        key = digest([ctx.step_id, cid, obs["observation_id"]])
        sources = {}
        for field in _EFFECT_FIELDS:
            if bundle.get(field) is not None:
                value = bundle[field]
                name = field + "-" + key
                self._pin(name, asdict(value) if field == "effect" else value)
                sources[field] = self._records[name + ".json"].checksum
        target = [cid, obs["observation_id"]]
        index = dict(target=target, step_id=ctx.step_id, sources=sources)
        if isinstance(bundle.get("review"), dict):
            _frame_claims(bundle["review"], data,
                          self._required("capture-" + digest(obs["after_call"]) + ".json"))
        if ctx.target["skill"] in ("move_slot", "dexhand_grasp"):
            # Compare the preserved inputs with the proposal in the original host
            # journal. A reopened session may have a completely different observer.
            oid = ctx.target["preflight"]["observation_id"]
            pre = next((o for o in ctx.observations if o["observation_id"] == oid), None)
            _require(pre and pre["seq"] < ctx.target["seq"], "missing_cup_preflight")
            self._observation(pre, replay=True)
            original = self._required("cup-" + digest([ctx.step_id, oid]) + ".json")
            _require(_matches(original["review"], step_id=ctx.step_id, observation_id=oid, **self.scope),
                     "different_cup_preflight")
            index["cup_before"] = dict(observation_id=oid, sha256=digest(original))
            bundle["cup_before"] = dict(goal_sha256=digest(original["goal"]),
                                        evidence_sha256=digest(original["review"]))
        self._pin("effect-index-" + digest(target), index)
        return bundle
