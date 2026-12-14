"""Independent synthetic seat, desk and entrance records for task 01."""
from scripts.fixture_619_chain import Chain


def guest_attempt(*, ready=0, water_first=False, substitute=False):
    seats = ["inner", "middle", "outer"]
    places = ["edge-1", "edge-2", "edge-3"]
    drink = "cup" if substitute else "water_bottle"
    chain = Chain(1, sofa_id="sofa", desk_id="brown", entry_id="door",
                  screen_ids=["screen-A", "screen-B"], seat_slots=seats, edge_slots=places,
                  drink_kind=drink)
    chairs = [dict(id=f"chair-{i}", color="black", empty=True, wheeled=True, stable=True,
                   slot=seats[i] if i < ready else "staging", faces="screen-A" if i < ready else "wall",
                   rear_access_clear=True) for i in range(3)]
    drinks = [dict(id=f"drink-{i}", kind=drink, upright=True, stable=True, slot="supply")
              for i in range(3)]

    def seating():
        next_chair = next((c for c in chairs if c["slot"] == "staging"), None)
        for chair in chairs:
            chair["aligned_behind"] = chair is next_chair
        chain.view(station_id="sofa", chairs=chairs, seats_visible=True,
                   hands_clear=True, protected_stationary=True,
                   path_to_table_clear=next_chair is not None or not water_first,
                   table_access_after_last=not water_first)

    def push(i):
        chain.act("push_chair", f"chair-{i}", seats[i])
        chairs[i].update(slot=seats[i], faces="screen-A")
        seating()

    def desk(placed):
        chain.view(station_id="brown", drinks=drinks, drinks_visible=True,
                   hands_clear=True, protected_stationary=True, free_edge_slots=places[placed:],
                   center_clear=True, path_back_clear=True, pickup_clear=True, withdrawal_clear=True)

    seating()
    deferred = water_first and ready < 3
    for index in range(ready, 2 if deferred else 3):
        push(index)
    desk(0)
    for i in range(3):
        chain.act("place_drink", f"drink-{i}", places[i])
        drinks[i]["slot"] = places[i]
        desk(i + 1)
    if deferred:
        seating()
        push(2)
    chain.view(station_id="door", chairs=chairs, drinks=drinks, seats_visible=True,
               drinks_visible=True, center_clear=True, entry_clear=True, protected_stationary=True)
    return chain.data()


def guest_cases():
    yield "normal", guest_attempt()
    yield "one_ready", guest_attempt(ready=1)
    yield "water_first", guest_attempt(water_first=True)
    yield "substitute", guest_attempt(substitute=True)
    state, events = guest_attempt()
    events[-1]["entry_clear"] = False
    yield "entry_blocked", (state, events)
