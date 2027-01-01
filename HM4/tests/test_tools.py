import json

import pytest
from pydantic import ValidationError

from geo_agent.tools import (
    CityInput,
    DistanceInput,
    FlightInput,
    calculate_distance,
    get_city_coordinates,
    get_mountain_height,
)


# --- Схеми: коректні входи ---

def test_city_is_normalized():
    assert CityInput(city="  kyiv ").city == "Kyiv"


def test_flight_valid():
    flight = FlightInput(city_from="Kyiv", city_to="Warsaw", date="2027-01-15")
    assert flight.date == "2027-01-15"


# --- Схеми: некоректні входи ---

@pytest.mark.parametrize("city", ["K", "Київ", "Kyiv1", ""])
def test_city_invalid(city):
    with pytest.raises(ValidationError):
        CityInput(city=city)


def test_same_cities_forbidden():
    with pytest.raises(ValidationError):
        DistanceInput(city_from="Kyiv", city_to="kyiv")


def test_flight_date_invalid():
    with pytest.raises(ValidationError):
        FlightInput(city_from="Kyiv", city_to="Warsaw", date="15.01.2027")


# --- Tools ---

@pytest.mark.parametrize("tool_fn, args, data", [
    (get_city_coordinates, {"city": "Kyiv"}, {"city": "Kyiv", "lat": 50.4501, "lon": 30.5234}),
    (calculate_distance, {"city_from": "Lviv", "city_to": "Kyiv"}, {"city_from": "Lviv", "city_to": "Kyiv", "km": 468}),
    (get_mountain_height, {"mountain": "hoverla"}, {"mountain": "Hoverla", "height_m": 2061}),
])
def test_tool_ok(tool_fn, args, data):
    assert json.loads(tool_fn.invoke(args)) == {"status": "ok", "data": data}


@pytest.mark.parametrize("tool_fn, args", [
    (get_city_coordinates, {"city": "Atlantis"}),
    (calculate_distance, {"city_from": "Lviv", "city_to": "Tokyo"}),
    (get_mountain_height, {"mountain": "Olympus"}),
])
def test_tool_not_found(tool_fn, args):
    result = json.loads(tool_fn.invoke(args))
    assert result["status"] == "error"
    assert "not found" in result["error"]
