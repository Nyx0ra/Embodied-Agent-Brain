"""Compose the original DexHand service privately. Importing never starts it."""
import builtins
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
from html import escape
from importlib import import_module
import logging
import os
from pathlib import Path
import socketserver
import stat
import subprocess
import threading
from types import FunctionType, SimpleNamespace

from scene_memory.v6_log import _require
from .fixed_client import CALLER, SOURCES, ReceiverBindings, _read

# Also pin the pieces unique to the foreground launcher. No dynamic shell config.
LAUNCH_FILES = {
    "grasp/planning/side.py": "568ea6313884e7b8641b2b0d06eecefe856b18a35e6070699b0b2c065f846129",
    "grasp/planning/proposals.py": "9cff6c0bc97a7a95260cf382f2a3402cd73ad95f59fe0dbf94d9cc756467adb7",
    "grasp/planning/rim.py": "7a2b35d94fe1e6feb3bcda199625d1830f6e1b9bc30afcbdb46d61251f5922ee",
    "grasp/robot/hand.py": "e33f38b675d7eb8739711c0491ebf45dd5afdf3ea48ff12125663dd8740401bf",
    "grasp/control/servo.py": "6b5a9077be8487259e9f27371e333017b4620765ffbf50eecc050daf04bc23e7",
    "grasp/perception/tracking.py": "0bb059f63161aacaf75b60d26e378dc21b33006ecd5e3ee62b386377876ca9d9",
    "grasp/planning/trajectory.py": "8d4a89251a692bb02eb8aed24b893d265d1032199187c7acb468ed58b1a60fa3",
    "grasp/planning/clearance.py": "6cf98cd7234f05d5dd81af36dd587f3164b737138afd68f07d51bee8f2e16c20",
    "grasp/planning/place.py": "61a906b540b7b2d8a1dbe248455d1fb82ce2864a44c4f1ef744ad7693cf7cc0a",
    "g1config/G1Skills/skills/shared_camera.py": "42abd4c918a5ecaf4cc5f705ecfd62d7b4e47bb207eebc08e6c3930e12f1b622",
    "g1config/fsm.py": "12db97b231fc124efe0754a000eca35708282752bd92d6e50db6986758fd30b1",
    "grasp/control/stack.py": "459dd824848a9593f5fe33771ac2c61d05a861a72333aada6a2c70aaebd62d83",
    "grasp/control/reset.py": "b8a0ff1a5399ef5cc5a6c03f8f321815da9009b3a0ba837581c272540bef25b6",
    "grasp/control/client.py": "7197a2419e9d45045bba6f82ffaa2d556ae09996599518687d4f493d6f35610c",
    "grasp/control/hardware.py": "184e16937ec4ba3455ac01d9f9fdea8cb6ffadb59952487bc27db7c4b9eea57b",
    "grasp/control/return_path.py": "d6c65e0fe812f7b03eac00865eed04f6b197216e45ca242fe17c191281363511",
    "grasp/control/executor.py": "c3d909e981c1da595e4d0fee6b34f407e878a2c7316a4c50b9272f5268808bd1",
    "grasp/control/place.py": "21ceef0d4fdfb8638be3e529479cac56175d103e66509dcea129c2288684b3d9",
    "grasp/planning/withdraw.py": "ba4f538546e311e9120688cd619994a9bd756ea3349b7c3a0aea40ecef630a43",
    "grasp/web/preview.py": "6858ca23b17d0a12340d560c8d58b36417086695a2c4f96587ae9541f09e9d76",
    "grasp/camera/d435i.json": "a79d6b5f4dc59638d17f193b6803d76f572099b16208d2460708b71c0c1a35b5",
    "g1config/guard.sh": "1e7938b9ac6345743d1ad7de51e4317889a4c0f0b4983116e59392da88261d9f",
    "g1config/demand.sh": "5e365809c6d48a2e0e6c95ca8fae66a0ea4cedc849a4828e03603c06e44b8b3d",
    "g1config/desktop/backend.sh": "25ceb828acfea09cacbfb8d324543dadf966b2e31d64a3a8a64bd1abd8c796ae",
}

# The dedicated receiver serves its own self-contained stop page. These stock
# pages and their assets are recorded for provenance and never served here.
DISPLAY_ASSETS = {
    "grasp/web/controls.html": "c518228cb13bbeb3d371d61cd08d511e59547fe3f68398337a9c62a94be3915a",
    "grasp/web/index.html": "0f833204f52482395294f5bfe30423d84b0e01da52d916e5dec5a2432eb80c64",
    "grasp/web/static/controls.js": "eea7449a33f4a55e0e66959c9d095e0d29a661e6c7e1c6cc5d45b8df53a8f6d3",
    "grasp/web/static/app.js": "98b2e9d7ccaa658e4bb7b8d7ca3ddab21dc6a788ec9503caba98031045353ac5",
    "grasp/web/static/style.css": "a81f39cabb4af8077eb04c8b05c279ecee775a5a9598e3234636a35d23632820",
    "grasp/web/static/controls.css": "6ec82843434f01833b6c46832e4189b3c4ed5f4362a2804ac6e98aca4d199e47",
}


def require_vacant_endpoints(dex):
    """Refuse a leftover path, listener, or connection even after an unlink."""
    paths = {str(dex / name) for name in (".skills.sock", ".arm.sock")}
    _require(not any(os.path.lexists(path) for path in paths), "old_listener_or_bridge_present")
    unix = subprocess.check_output(["/usr/bin/ss", "-Hxa"], text=True, timeout=1)
    _require(not any(paths.intersection(row.split()) for row in unix.splitlines()),
             "old_skill_or_arm_connection")
    web = subprocess.check_output(["/usr/bin/ss", "-Htan", "sport", "=", ":18766"], text=True, timeout=1)
    _require(not any(row.split()[:1] != ["TIME-WAIT"] for row in web.splitlines()), "old_web_connection")


def reviewed_files(base, *, display_audit=None):
    files = {**SOURCES, **CALLER, **LAUNCH_FILES}
    for name, signature in files.items():
        _read(base, name, signature)
    observed = {}
    for name, reviewed in DISPLAY_ASSETS.items():
        path = base / name
        try:
            current = (sha256(path.read_bytes()).hexdigest()
                       if path.resolve() == path and path.is_file() else None)
        except (OSError, RuntimeError):
            current = None
        observed[name] = dict(reviewed_sha256=reviewed, observed_sha256=current)
    if display_audit is not None:
        display_audit.update(observed)
    changed = {name: row for name, row in observed.items() if row["observed_sha256"] != row["reviewed_sha256"]}
    if changed:
        logging.getLogger(__name__).warning("Unused 619 display assets changed or unavailable: %s", changed)
    return files


def private_module(base, name, replacements):
    """Execute only the exact reviewed bytes under a private import mapping."""
    relative = "grasp/" + name.replace(".", "/") + ".py"
    expected = {**SOURCES, **CALLER, **LAUNCH_FILES}[relative]
    code = compile(_read(base, relative, expected), str(base / relative), "exec", dont_inherit=True)

    def local_import(module, globals=None, locals=None, fromlist=(), level=0):
        key = (module, level)
        if key in replacements:
            return replacements[key]
        return builtins.__import__(module, globals, locals, fromlist, level)

    namespace = dict(__name__=name, __package__=name.rpartition(".")[0],
                     __file__=str(base / relative), __builtins__=dict(vars(builtins), __import__=local_import))
    exec(code, namespace)
    return SimpleNamespace(**namespace)


def original_modules(base):
    """Only after explicit authorization. Never called by an assembly check."""
    def trusted(name):
        path = base / "grasp" / (name.replace(".", "/") + ".py")
        module = import_module(name)
        _require(Path(module.__file__).resolve() == path, "unexpected_service_import")
        return module

    _require(Path.cwd() == base / "grasp" and trusted("settings").ROOT == base / "grasp",
             "unexpected_service_installation")
    return SimpleNamespace(session=trusted("session"), actions=trusted("skills.actions"),
                           service=trusted("skills.service"), client=trusted("control.client"),
                           web=trusted("web.actions"), extra={})


def _private_actions(original, client, guarded_bridge):
    # Neither another thread nor a subsequent application gets a patched global.
    endpoint = SimpleNamespace(bridge=guarded_bridge, engage=client.engage, release=client.release)
    methods = {}
    for key in ("prepare", "perform"):
        source = getattr(original, key)
        _require(source.__globals__.get("client") is client, "unexpected_original_arm_client")
        fn = FunctionType(source.__code__, dict(source.__globals__, client=endpoint),
                          source.__name__, source.__defaults__, source.__closure__)
        fn.__kwdefaults__ = source.__kwdefaults__
        methods[key] = fn
    return type("StationActions", (original,), methods)


def _stop_page(server, guard):
    """Use the original authentication and POST /stop without status/video polling."""
    ref = escape(getattr(getattr(guard, "managed", None), "ref", "offline"))

    @server.app.get("/fixed-stop")
    def page():
        return server.HTMLResponse("""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="g1-key" content="%s"><title>619 固定站位 · 软件停止</title>
<style>body{max-width:42rem;margin:6vh auto;padding:1em;background:#151a20;color:white;font:20px/1.6 sans-serif}
button{background:#b91b26;color:white;border:2px solid white;border-radius:.6em;font:bold 30px sans-serif;
width:100%%;padding:1.25em;cursor:pointer}code{overflow-wrap:anywhere}button:focus-visible{outline:4px solid #ffd750}
#message{color:#ffe09a;font-weight:bold}</style>
<h1>固定站位 · 软件停止</h1><p>请与终端 A 核对本次编号<br><code>%s</code></p>
<button id="stop" disabled>请求停止并保持　Esc</button>
<p id="message" role="status">正在准备按钮。未就绪时请使用独立急停。</p>
<p>仅在本页获得焦点时响应 Esc。不要用此按钮试探服务。停止请求不能证明实物已停，
紧急情况请用独立急停并按现场规程接管。</p>
<p><strong>放下后请保持现场。</strong>等待退桥、本人接手、第三张图留存和资源复核。不要提前移回容器。</p>
<script>
const button=document.getElementById("stop"), message=document.getElementById("message");
async function stopOnce(){
  if(button.disabled) return;
  button.disabled=true;
  message.textContent="已请求，尚未确认。请核实现场。";
  const pending=setTimeout(()=>{message.textContent="回执待确认，请立即按现场安全规程接管。"},1500);
  try {
    const r=await fetch("/stop",{method:"POST",headers:{"X-G1":document.querySelector('meta[name="g1-key"]').content},
      mode:"same-origin",redirect:"error",cache:"no-store",keepalive:true});
    if(!r.ok || (await r.json()).ok!==true) throw Error();
    message.textContent="服务已接收停止请求。请现场确认控制权、手态和实物。";
  } catch {message.textContent="停止请求未确认，请立即按现场安全规程接管。"}
  finally {clearTimeout(pending)}
}
button.onclick=stopOnce;
window.addEventListener("keydown",e=>{if(e.key==="Escape"&&!e.repeat)stopOnce()});
button.disabled=false;
message.textContent="按钮已加载。尚未请求停止。";
</script></html>""" % (escape(server.key, quote=True), ref))


def _mount_stop(server, guard):
    stop = [r for r in server.app.routes if getattr(r, "path", None) == "/stop"]
    _require(len(stop) == 1 and stop[0].endpoint is server.halt and stop[0].methods == {"POST"},
             "original_authenticated_stop_required")
    # Keep the original app and authentication. The stock pages, static mount
    # and ordinary action routes are unnecessary in the dedicated receiver.
    server.app.router.routes[:] = stop
    _stop_page(server, guard)

    @server.app.get("/")
    def health():
        # Stock health.py web reads a nonempty root before checking .skills.sock.
        # Expose neither the stock console nor the stop page's credential here.
        return server.HTMLResponse("619 fixed receiver")


def compose_receiver(base, modules, *, guard, peer, folder):
    """Create just one Session and Actions and keep the original Web authentication."""
    from fastapi.staticfiles import StaticFiles
    from .fixed_arm_stream import service_bridge
    import uvicorn

    _require(modules.service.SOCKET == base / "grasp/.skills.sock"
             and guard.same_process(dict(zip(("pid", "uid", "process_ticks"), peer))),
             "unexpected_station_receiver")
    client = modules.client
    bridge = service_bridge(client.bridge, guard=guard, folder=folder, peer=peer)
    actions = _private_actions(modules.actions.Actions, client, bridge)
    endpoints = ReceiverBindings(guard, session_cls=modules.session.Session,
                                actions_cls=actions, handler_cls=modules.service.Handler)

    class Controls(modules.web.WebActions):
        def __init__(self, session):
            self.session = session
            self.actions = endpoints.Actions(session)

    server = private_module(base, "server", {
        **modules.extra, ("session", 0): SimpleNamespace(Session=endpoints.Session),
        ("fastapi.staticfiles", 0): SimpleNamespace(StaticFiles=partial(StaticFiles, check_dir=False)),
        ("web.actions", 0): SimpleNamespace(router=modules.web.router, WebActions=Controls)})
    _require(server.session is server.controls.session and server.session is server.controls.actions.session
             and not server.session.history and not server.session.carry and not server.session.skill_carries,
             "dirty_or_shared_original_session")
    _mount_stop(server, guard)
    root = endpoints.web(server.app, server.session)
    config = uvicorn.Config(root, host="127.0.0.1", port=18766, access_log=False,
                            proxy_headers=False, workers=1, reload=False)
    return Receiver(endpoints, server, uvicorn.Server(config), modules.service.SOCKET)


class Receiver:
    def __init__(self, bindings, app, web, path):
        self.bindings, self.app, self.web, self.path = bindings, app, web, path
        self.skills = None

    def _wire(self, skills):
        _require(self.skills is None, "receiver_already_assembled")
        skills.stopping = threading.Event()
        skills.actions = self.app.controls.actions
        self.skills = skills
        self.check()
        return skills

    def check(self):
        self.bindings.check(self.bindings.guard, self.web, self.skills)
        if hasattr(self, "_listener"):
            from scene_memory.fixed_ownership import _single_flock, _stat_device
            fd, lock, created = self._listener
            now = os.fstat(fd)
            _require(os.path.samestat(created, self.path.lstat()) and os.path.samestat(lock, now)
                     and os.path.samestat(lock, self.path.with_suffix(".lock").lstat())
                     and now.st_nlink == 1, "fixed_listener_replaced")
            lines = (Path("/proc/self/fdinfo") / str(fd)).read_text(encoding="ascii").splitlines()
            _single_flock((s[5:] for s in lines if s.startswith("lock:")),
                          _stat_device(now, "skills"), "skills", "WRITE", fdinfo=True)
        _require(self.app.session is self.skills.actions.session
                 and self.app.controls.actions is self.skills.actions
                 and self.web.config.host == "127.0.0.1" and self.web.config.port == 18766
                 and self.web.config.workers == 1 and not self.web.config.reload
                 and not self.web.should_exit, "changed_fixed_receiver")

    def unbound(self):
        """BaseServer supplies the real handler dispatch table without making a socket."""
        server = socketserver.BaseServer(str(self.path), self.bindings.Handler)
        return self._wire(server)

    @contextmanager
    def listening(self):
        """Future authorized receiver only. Never remove or take over another socket."""
        import fcntl

        _require(self.skills is None and not os.path.lexists(self.path), "old_skill_endpoint_present")
        fd = os.open(self.path.with_suffix(".lock"), os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            lock = os.fstat(fd)
            _require(stat.S_ISREG(lock.st_mode) and lock.st_uid == os.geteuid()
                     and lock.st_nlink == 1, "invalid_skill_lock")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _require(not os.path.lexists(self.path) and os.path.samestat(
                lock, self.path.with_suffix(".lock").lstat()), "old_skill_endpoint_present")
            with socketserver.ThreadingUnixStreamServer(
                    str(self.path), self.bindings.Handler, bind_and_activate=False) as server:
                self._wire(server)
                server.server_bind()
                created = self.path.lstat()
                _require(stat.S_ISSOCK(created.st_mode) and created.st_uid == os.geteuid(), "invalid_skill_socket")
                self.path.chmod(0o600)
                self._listener = fd, lock, created
                server.server_activate()
                worker = threading.Thread(target=server.serve_forever, name="fixed-skills", daemon=True)
                worker.start()
                try:
                    self.worker = worker
                    yield self
                finally:
                    self.bindings.guard.fail_closed("receiver_closed")
                    server.stopping.set()
                    server.shutdown()
                    worker.join()
                    if os.path.lexists(self.path) and os.path.samestat(created, self.path.lstat()):
                        self.path.unlink()
        finally:
            os.close(fd)
