"""Socket-free exercise of the reviewed G1 Web handlers. Never starts the app.

Routing, validation, ticket handling, prepare/run/perform, skill carry lifetime,
guard, status and stop are from the pinned source. All geometry, perception,
pixels, tracking, feedback and motion are synthetic, including "real": true.
"""
import base64
from contextlib import nullcontext
from io import BytesIO
import json
from types import SimpleNamespace as NS

import numpy as np
from PIL import Image

from scripts.field619.fixed_assembly import _dependencies
from scripts.field619.fixed_client import _read
from scripts.field619.fixed_service import DISPLAY_ASSETS, private_module


class _Routes:
    """Keep decorator registration in the stock router, without an ASGI server."""

    def __init__(self, prefix="", **kwargs):
        self.prefix = prefix
        self.handlers = {}

    def _register(self, method, path):
        def bind(fn):
            self.handlers[method, self.prefix + path] = fn
            return fn
        return bind

    def post(self, path):
        return self._register("POST", path)

    def get(self, path):
        return self._register("GET", path)

    def include_router(self, routes):
        self.handlers.update(routes.handlers)

    def mount(self, *args, **kwargs):
        pass

    def middleware(self, name):
        return lambda fn: fn

    exception_handler = middleware


def _response(body=b"", status_code=200, media_type="application/json", headers=None):
    if isinstance(body, str):
        body = body.encode()
    if not isinstance(body, bytes):
        body = json.dumps(body, ensure_ascii=False).encode()
    return NS(body=body, status_code=status_code, headers={"Content-Type": media_type, **(headers or {})})


class _Carry:
    @staticmethod
    def from_plan(plan, canonical):
        return NS(kind="rim", hand=canonical.hand, plan=plan)


class Backend:
    in_memory = True

    def _hardware(self, base):
        self.requests = []
        self.performed = []
        self.planned = []
        self.identity = "fixture-arm"
        self.frame = 0
        self.on_engage = None
        self.estimated_depth = False
        image = BytesIO()
        Image.new("RGB", (640, 480), "#734a35").save(image, "JPEG")
        self.jpeg = image.getvalue()
        client, deps = _dependencies(base)
        client.feedback = lambda: {"q": [], "hand": []}
        client.bridge = lambda *args: nullcontext(lambda *args: (np.zeros(14), np.zeros(6)))
        client.engage = self._engage
        client.release = lambda *args: None
        deps["settings", 0].ARM_SOCKET = NS(is_socket=lambda: bool(self.identity))
        deps["camera", 0].stream = NS(
            jpeg=self._jpeg, frame=self._frame, read=lambda _: (None, None),
            decode=lambda _: (None, None), ensure_online=lambda: None,
            status=lambda: dict(online=True, camera="fixture"),
        )
        deps["control.return_path", 0].bridge_id = lambda: self.identity
        deps["control.return_path", 0].HOME = np.zeros(7)
        deps["control.return_path", 0].RELAXED = np.zeros(6)
        deps["control.return_path", 0].save_path = lambda *args: None
        deps["robot.kinematics", 0].Arm = lambda side="right": NS(side=side, sign=1, mirror=np.eye(3))
        scene = NS(mask=None, for_arm=lambda arm: NS(hand=arm.side))
        deps["perception.pipeline", 0].Perception = lambda: NS(
            status="就绪", measure=lambda *args: (scene, 0.9),
            detector=NS(grasps=lambda *args: [1, 2]),
        )
        tracker = NS(locked=True, read=lambda *args: None, status=lambda *args: None)
        deps["perception.tracking", 0].Tracker = lambda *args: nullcontext(tracker)
        deps["control.servo", 0].locked_grasp = lambda *args: []
        deps["planning.trajectory", 0].plan_path = self._plan
        deps["planning.place", 0].Carry = _Carry
        deps["planning.surface", 0].support = lambda *args: (np.array([.3, .1, .2]), self.estimated_depth)
        deps["routes", 1].Routes = lambda *args: NS(
            check=lambda *unused: None, inferred=lambda *unused: NS(kind="estimated"),
            place=lambda *unused: [self._step()],
        )
        return deps

    def __init__(self, base):
        base = base.resolve()
        page = "grasp/web/controls.html"
        _read(base, page, DISPLAY_ASSETS[page])
        deps = self._hardware(base)
        deps.update({
            ("fastapi", 0): NS(APIRouter=_Routes, FastAPI=_Routes, HTTPException=RuntimeError, Request=object),
            ("fastapi.responses", 0): NS(HTMLResponse=lambda text: _response(text, media_type="text/html"),
                                         JSONResponse=_response, Response=_response),
            ("fastapi.staticfiles", 0): NS(StaticFiles=NS), ("uvicorn", 0): NS(),
        })
        deps["skills.actions", 0] = private_module(base, "skills.actions", deps)
        deps["session", 0] = private_module(base, "session", deps)
        web = deps["web.actions", 0] = private_module(base, "web.actions", deps)
        # Substitute only the RGB overlay. Keep the actual prepared job and metadata.
        web.WebActions.preview.__globals__["overlay"] = self._overlay
        self.server = private_module(base, "server", deps)
        actions = self.server.controls.actions
        perform = actions.perform

        def record(req, arm, guard, prepared):
            perform(req, arm, guard, prepared)
            self.performed.append(req.action)

        actions.perform = record
        self.session = self.server.session
        self.schemas = {
            ("GET", "/"): None, ("GET", "/live.jpg"): None,
            ("POST", "/status"): self.server.Client, ("POST", "/stop"): None,
            ("POST", "/skills/preview"): web.Selection, ("POST", "/skills/execute"): web.Confirm,
        }

    def _jpeg(self):
        self.frame += 1
        return self.frame, self.jpeg

    def _frame(self, number):
        if number != self.frame:
            raise ValueError("fixture frame unavailable")
        return (number,)

    @staticmethod
    def _step():
        return "fixture", np.zeros(7), np.zeros(6)

    def _plan(self, *args):
        plan = NS(approach=[self._step(), self._step()], grasp=NS(point=np.zeros(3)))
        self.planned.append(plan)
        return plan

    def _engage(self, call, watch, report):
        if self.on_engage is not None:
            self.on_engage()
        watch()

    def _overlay(self, req, arm, job, real, token):
        data = "data:image/jpeg;base64," + base64.b64encode(self.jpeg).decode()
        if req.action == "place":
            return dict(preview=data, kind="place", target=np.rint(job.target * 1000).astype(int).tolist())
        return dict(preview=data, kind="rim", measured=real, count=job.count, pixel=[req.x, req.y],
                    target=[300, 100, 200], center=[300, 100, 150], size=[120, 120, 80],
                    width=15, conf=90., clearance=30.)

    def request(self, method, path, headers, body):
        from pydantic import ValidationError

        route = method, path
        self.requests.append(route)
        schema = self.schemas[route]  # No fallback to classic, reset or other endpoints.
        req = NS(method=method, headers={"host": "127.0.0.1:18766",
                                         **{k.lower(): v for k, v in headers.items()}})

        async def dispatch(request):
            handler = self.server.app.handlers[route]
            try:
                result = handler(schema.model_validate_json(body)) if schema else handler()
            except ValidationError:
                return _response({"detail": "validation"}, 422)
            except (ValueError, RuntimeError, OSError) as exc:
                return await self.server.error(request, exc)
            return _response(result) if isinstance(result, dict) else result

        # These original coroutines complete synchronously. An asyncio loop
        # would create sockets on Windows despite having no network traffic.
        coro = self.server.secure(req, dispatch)
        try:
            coro.send(None)
        except StopIteration as done:
            result = done.value
            return result.status_code, result.headers, result.body
        finally:
            coro.close()
        raise AssertionError("Unexpected asynchronous I/O in stock middleware")
