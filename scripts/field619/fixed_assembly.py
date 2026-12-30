"""Socket-free check of the reviewed service installation and foreground driver.

The in-memory dependencies below are never used by the operator entry.
No hardware, model, feedback reader, web worker or listening socket starts.
"""
import os
from pathlib import Path
from types import SimpleNamespace as NS

from scene_memory.fixed_guard import FixedGuard
from scene_memory.fixed_window_locks import _process_ticks
from scene_memory.v6_log import _require
from .fixed_service import compose_receiver, private_module, reviewed_files


def _closed(*args, **kwargs):
    raise RuntimeError("station_assembly_is_closed")


def _dependencies(base):
    # Use the original definitions, including Session.halt, the FastAPI
    # middleware, request parser, Handler, Actions and the original driver.
    # Substitute only hardware/model/geometry dependencies before execution.
    from .fixed_client import OriginalClient

    cli = OriginalClient(base, clock=_closed)
    settings = NS(ROOT=base / "grasp", FEEDBACK_TIMEOUT=.5, OPERATOR_TIMEOUT=1.5,
                  ARM_SOCKET=base / "grasp/.arm.sock", ROBOT_PYTHON=None)
    deps = {
        ("settings", 0): settings,
        ("fcntl", 0): NS(flock=_closed),
        ("socket", 0): NS(AF_UNIX=1, socket=_closed, timeout=TimeoutError, SHUT_RD=0),
    }
    client = private_module(base, "control.client", deps)
    deps.update({
        ("camera", 0): NS(stream=NS()),
        ("camera.stream", 0): NS(jpeg=_closed),
        ("control", 0): NS(client=client),
        ("control.executor", 0): NS(follow=_closed, execute=_closed),
        ("control.return_path", 0): NS(HOME=None, RELAXED=None, save_path=_closed, restore=_closed,
                                      bridge_id=lambda: None, load_path=lambda _: (None, None)),
        ("robot.kinematics", 0): NS(Arm=lambda side="right": NS(side=side)),
        ("perception.pipeline", 0): NS(Perception=lambda: NS(load=_closed)),
        ("perception.scene", 0): NS(Scene=object),
        ("perception.tracking", 0): NS(Tracker=_closed),
        ("control.servo", 0): NS(locked_grasp=_closed),
        ("planning.place", 0): NS(Carry=object, Placement=object, plan_place=_closed),
        ("planning.surface", 0): NS(support=_closed),
        ("planning.trajectory", 0): NS(Plan=object, corrected=_closed, plan_path=_closed),
        ("cv2", 0): NS(), ("calibration.frames", 0): NS(T=None, pixel=_closed),
        ("web.preview", 0): NS(render=_closed, image_data=_closed), ("routes", 1): NS(Routes=_closed),
        ("protocol", 1): cli.protocol, ("skills.protocol", 0): cli.protocol,
    })
    # Session imports the same Routes as skills.actions, using an absolute name.
    deps["skills.routes", 0] = deps["routes", 1]
    deps["planning.withdraw", 0] = private_module(base, "planning.withdraw", {
        ("robot.hand", 0): NS(OPEN=None), ("", 1): NS(side=NS()),
    })
    deps["control.place", 0] = private_module(base, "control.place", {
        **deps, ("robot.hand", 0): NS(OPEN=None),
        ("client", 1): NS(bridge=_closed, engage=_closed, release=_closed),
        ("executor", 1): NS(follow=_closed), ("return_path", 1): NS(reverse_path=_closed),
    })
    return client, deps


def _modules(base):
    client, deps = _dependencies(base)
    actions = private_module(base, "skills.actions", deps)
    deps.update({("actions", 1): actions, ("skills.actions", 0): actions})
    return NS(session=private_module(base, "session", deps), client=client,
              service=private_module(base, "skills.service", deps), actions=actions,
              web=private_module(base, "web.actions", deps), drive=private_module(base, "control.drive", deps),
              extra=deps)


def _immediate(coro):
    # No asyncio loop or selector socket pair. Only synchronous endpoints.
    try:
        coro.send(None)
    except StopIteration as done:
        return done.value
    finally:
        coro.close()
    raise RuntimeError("unexpected_assembly_io")


def assembly(base, folder, *, credentials=None):
    """Inspect the actual Web authentication and stop path, never its credentials."""
    from .check_station_offline import health_client, handler_rejections
    from .fixed_admission import fixed_web
    from .fixed_arm_gate import build_guarded_drive
    from .fixed_arm_stream import arm_proof
    from .fixed_client import connected_stream

    _require(base == Path.home() / "robot", "unexpected_station_root")
    display_assets = {}
    pinned = reviewed_files(base, display_audit=display_assets)
    peer = (os.getpid(), os.geteuid(), _process_ticks(os.getpid()))
    guard = FixedGuard(reservation=_closed, sender=peer, listener=peer, journal=folder, stream_pair=connected_stream)
    modules = _modules(base)
    receiver = compose_receiver(base, modules, guard=guard, peer=peer, folder=folder)
    skills = receiver.unbound()
    main = build_guarded_drive(modules.drive, allowed_peer=peer, live=_closed, port=NS(bind=_closed, close=_closed),
                               proof=arm_proof(folder=folder, peer=peer, address=modules.drive.ADDR))
    app = receiver.app
    _require(callable(main) and main is not modules.drive.main and skills.actions.session is app.session
             and skills.RequestHandlerClass is receiver.bindings.Handler and not hasattr(skills, "socket")
             and not receiver.web.started and guard.phase == "new", "bad_station_assembly")
    routes = [r for r in app.app.routes if getattr(r, "path", None) == "/stop"]
    _require(len(routes) == 1 and routes[0].endpoint is app.halt and routes[0].methods == {"POST"}
             and any(x.kwargs.get("dispatch") is app.secure for x in app.app.user_middleware),
             "original_authenticated_stop_required")
    from fastapi.responses import JSONResponse

    pages = [r for r in app.app.routes if getattr(r, "path", None) == "/fixed-stop"]
    health = [r for r in app.app.routes if getattr(r, "path", None) == "/"]
    _require(len(app.app.routes) == 3 and len(pages) == 1 and pages[0].methods == {"GET"}
             and len(health) == 1 and health[0].methods == {"GET"},
             "unexpected_fixed_stop_page")

    async def health_page(_):
        return health[0].endpoint()

    # Exercise the outer allowlist too. Testing just the mounted endpoint
    # would miss an early 404, even with the route present.
    responses = []

    async def root(scope, receive, send):
        req = NS(headers={"host": "127.0.0.1:18766"}, method=scope["method"])
        responses.append(await app.secure(req, health_page))

    _immediate(fixed_web(root, guard)(
        dict(type="http", method="GET", path="/", raw_path=b"/"), _closed, _closed))
    _require(len(responses) == 1, "fixed_web_health_unavailable")
    probe, = responses
    _require(probe.status_code == 200 and probe.body == b"619 fixed receiver"
             and guard.phase == "new", "fixed_web_health_unavailable")
    health_client(base, probe)
    handler_rejections(skills, credentials=credentials)
    _require(guard.phase == "new", "offline_handler_changed_guard")

    def rejected(method, path):
        messages = []

        async def send(message):
            messages.append(message)

        scope = dict(type="http", method=method, path=path, raw_path=path.encode("ascii"),
                     headers=[(b"host", b"127.0.0.1:18766"), (b"x-g1", app.key.encode())])
        _immediate(receiver.web.config.app(scope, _closed, send))
        return messages and messages[0]["status"] == 404

    _require(all(rejected(method, path) for method, path in (
        ("POST", "/execute"), ("POST", "/preview"), ("POST", "/reset"), ("POST", "/status"),
        ("POST", "/skills/preview"), ("POST", "/skills/execute"),
        ("POST", "/"), ("GET", "/live.jpg"))), "fixed_web_ordinary_route_exposed")

    async def stop_page(_):
        return pages[0].endpoint()

    def view(host):
        return _immediate(app.secure(NS(headers={"host": host}, method="GET"), stop_page))

    panel = view("127.0.0.1:18766")
    _require(panel.status_code == 200 and view("unexpected").status_code == 403
             and panel.headers["cache-control"] == "no-store" and panel.headers["x-frame-options"] == "DENY"
             and app.key.encode() in panel.body and panel.body.count(b"fetch(") == 1
             and b'fetch("/stop"' in panel.body and b'/live.jpg' not in panel.body
             and b'/status' not in panel.body, "invalid_fixed_stop_page")

    async def halt(_):
        return JSONResponse(app.halt())

    def request(auth):
        req = NS(headers={"host": "127.0.0.1:18766", "x-g1": auth}, method="POST")
        return _immediate(app.secure(req, halt)).status_code

    _require(request("") == 403 and not app.session.stop.is_set() and guard.phase == "new"
             and request(app.key) == 200 and app.session.stop.is_set() and guard.phase == "hold",
             "unexpected_station_stop")
    receiver.check()
    return dict(status="assembled_without_start", files_checked=len(pinned), display_assets=display_assets,
                original_middleware=True,
                original_handler=True, shared_session=True, authenticated_software_stop=True, stop_only_page=True,
                ordinary_web_routes_blocked=True, web_health_checked=True,
                stock_web_health_client=True, skill_presence_simulated=True,
                handler_navigation_refused=True, handler_unapproved_grasp_refused=credentials is not None,
                foreground_main_composed=True, real_connections=0, device_reads=0, model_requests=0,
                service_started=False, sent=False, execution_authorized=False,
                station_exclusion_verified=False, physical_result_verified=False)
