from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator

from geo_agent.data import CITIES, DISTANCES, MOUNTAINS


class CityInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    city: str = Field(description='City name in English, e.g. "Kyiv", "Paris"')

    @field_validator("city")
    @classmethod
    def city_valid(cls, v: str) -> str:
        if len(v) < 2 or not (v.isascii() and v.isalpha()):
            raise ValueError("City name in English letters only, at least 2, no digits or special characters")
        return v.title()


@tool(args_schema=CityInput)
def get_city_coordinates(city: str) -> str:
    """Return the coordinates of a city (latitude, longitude) in degrees.

    Use it only when the user asks where a city is or for its coordinates.
    Do not use it for distances: calculate_distance takes city names directly.
    Example: get_city_coordinates(city="Kyiv") -> "Kyiv: lat=50.4501, lon=30.5234"
    """

    if city not in CITIES:
        return f"City {city} not found. Available: {', '.join(CITIES)}"

    lat, lon = CITIES[city]
    return f"{city}: lat={lat}, lon={lon}"


class DistanceInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    city_from: str = Field(description='First city name in English, e.g. "Kyiv"')
    city_to: str = Field(description='Second city name in English, e.g. "Warsaw"')

    @field_validator("city_from", "city_to")
    @classmethod
    def city_valid(cls, v: str) -> str:
        if len(v) < 2 or not (v.isascii() and v.isalpha()):
            raise ValueError("City name in English letters only, at least 2, no digits or special characters")
        return v.title()  # "kyiv" -> "Kyiv", щоб збігалось з ключем


@tool(args_schema=DistanceInput)
def calculate_distance(city_from: str, city_to: str) -> str:
    """Return the straight-line distance between two cities in km.

    Use it for "what is the distance between X and Y" questions. Not a road distance.
    Example: calculate_distance(city_from="Kyiv", city_to="Warsaw") -> "Kyiv - Warsaw: 689 km"
    """
    km = DISTANCES.get((city_from, city_to)) or DISTANCES.get((city_to, city_from))
    if km is None:
        return f"Distance {city_from} - {city_to} not found. Known pairs: {list(DISTANCES)}"
    return f"{city_from} - {city_to}: {km} km"


class MountainInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    mountain: str = Field(description='Mountain name in English, e.g. "Everest", "Hoverla"')

    @field_validator("mountain")
    @classmethod
    def mountain_valid(cls, v: str) -> str:
        if len(v) < 2:
            raise ValueError("Mountain name: at least 2 characters")
        return v


@tool(args_schema=MountainInput)
def get_mountain_height(mountain: str) -> str:
    """Return the height of a mountain above sea level in meters.

    Use it for questions about mountain heights and for comparing mountains
    (call it separately for each mountain).
    Example: get_mountain_height(mountain="Hoverla") -> "Hoverla: 2061 m"
    """
    for name, height in MOUNTAINS.items():
        if name.lower() == mountain.lower():
            return f"{name}: {height} m"
    return f"Mountain {mountain} not found. Available: {', '.join(MOUNTAINS)}"


TOOLS = [get_city_coordinates, calculate_distance, get_mountain_height]
