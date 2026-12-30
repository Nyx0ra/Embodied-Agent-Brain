"""Verify that the dedicated receiver publishes only its authenticated stop path."""
from types import SimpleNamespace as NS

import pytest

from scripts.field619.fixed_service import _mount_stop


def test_stop_mount_keeps_only_the_original_route_and_dedicated_page():
    halt = object()
    original = NS(path="/stop", endpoint=halt, methods={"POST"})
    routes = [NS(path=path) for path in ("/", "/classic", "/web", "/execute", "/live.jpg")]
    routes.extend((NS(), original))

    def get(path):
        def register(endpoint):
            routes.append(NS(path=path, endpoint=endpoint, methods={"GET"}))
            return endpoint
        return register

    app = NS(routes=routes, router=NS(routes=routes), get=get)
    server = NS(app=app, halt=halt, HTMLResponse=str, key="test-key")
    _mount_stop(server, NS())
    assert routes[0] is original
    assert [route.path for route in routes] == ["/stop", "/fixed-stop", "/"]
    assert routes[2].methods == {"GET"}
    assert routes[2].endpoint() == "619 fixed receiver"
    page = routes[1].endpoint()
    assert page.count("fetch(") == 1 and 'fetch("/stop"' in page and "/web/" not in page


def test_stop_mount_rejects_an_unexpected_stop_contract():
    route = NS(path="/stop", endpoint=object(), methods={"POST"})
    server = NS(app=NS(routes=[route]), halt=object())
    with pytest.raises(ValueError, match="original_authenticated_stop_required"):
        _mount_stop(server, NS())
