"""Task 02. Synthetic table observations and independently specified moves."""
from scripts.fixture_619_chain import Chain


def transfer_attempt(*, same=False, wait=False, bypass=True):
    c = Chain(2, long_id="L", brown_id="B")
    colors = {"L1": "blue" if same else "white", "L2": "white" if same else "blue",
              "B1": "blue", "B2": "white"}

    def view(desk, left, center, right, stores=(None, None), **facts):
        slots = dict(left=left, center=center, right=right)
        if desk == "L":
            slots.update(store1=stores[0], store2=stores[1])
        observed = {k: (dict(id=v, kind="cup", color=colors[v], stable=True) if v else None)
                    for k, v in slots.items()}
        return c.view(desk_id=desk, perspective="demo_left_to_right", full_view=True,
                      hands_clear=True, slots=observed, **facts)

    view("L", "L1", None, "L2")
    first = view("B", "B1", None, "B2", buffer_clear=True, grasp_clear=True)
    if same:
        ready = first
    else:
        c.act("move_cup", "B1", "B:center")
        view("B", None, "B1", "B2", bypass_clear=bypass)
        if not bypass:
            return c.data()
        c.act("move_cup", "B2", "B:left")
        view("B", "B2", "B1", None, regrasp_clear=True)
        c.act("move_cup", "B1", "B:right")
        ready = view("B", "B2", None, "B1", grasp_clear=True)
    guard = dict(brown_unchanged_since=ready["call_id"], storage_clear=True)
    if wait:
        view("L", "L1", None, "L2", in_use=True, **guard)
    view("L", "L1", None, "L2", in_use=False, **guard)
    c.act("store_cup", "L1", "L:store1")
    view("L", None, None, "L2", ("L1", None), in_use=False, **guard)
    c.act("store_cup", "L2", "L:store2")
    cleared = view("L", None, None, None, ("L1", "L2"), in_use=False, signup_clear=True, **guard)
    left, right = ("B1", "B2") if same else ("B2", "B1")
    view("B", left, None, right, grasp_clear=True, long_unchanged_since=cleared["call_id"])
    return c.data()


def transfer_cases():
    yield "same_order", transfer_attempt(same=True)
    yield "reversed_order", transfer_attempt()
    yield "wait_and_resume", transfer_attempt(same=True, wait=True)
    yield "bypass_blocked", transfer_attempt(bypass=False)
