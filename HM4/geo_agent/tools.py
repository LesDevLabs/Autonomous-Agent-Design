import json
from datetime import datetime
from typing import Self

from ddgs import DDGS
from ddgs.exceptions import DDGSException
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from geo_agent.data import CITIES, DISTANCES, MOUNTAINS
from geo_agent.knowledge import get_knowledge_base


class ToolInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")


class CityInput(ToolInput):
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
    Example: get_city_coordinates(city="Kyiv") -> {"status": "ok", "data": {"city": "Kyiv", "lat": 50.4501, "lon": 30.5234}}
    """
    if city not in CITIES:
        return json.dumps({
            "status": "error",
            "error": f"City {city} not found. Available: {', '.join(CITIES)}",
        }, ensure_ascii=False)

    lat, lon = CITIES[city]
    return json.dumps({
        "status": "ok",
        "data": {"city": city, "lat": lat, "lon": lon},
    }, ensure_ascii=False)


class DistanceInput(ToolInput):
    city_from: str = Field(description='First city name in English, e.g. "Kyiv"')
    city_to: str = Field(description='Second city name in English, e.g. "Warsaw"')

    @field_validator("city_from", "city_to")
    @classmethod
    def city_valid(cls, v: str) -> str:
        if len(v) < 2 or not (v.isascii() and v.isalpha()):
            raise ValueError("City name in English letters only, at least 2, no digits or special characters")
        return v.title()

    @model_validator(mode="after")
    def check_cities(self) -> Self:
        if self.city_from == self.city_to:
            raise ValueError("city_from and city_to must be different cities")
        return self


@tool(args_schema=DistanceInput)
def calculate_distance(city_from: str, city_to: str) -> str:
    """Return the straight-line distance between two cities in km.

    Use it for "what is the distance between X and Y" questions. Not a road distance.
    Example: calculate_distance(city_from="Kyiv", city_to="Warsaw") -> {"status": "ok", "data": {"city_from": "Kyiv", "city_to": "Warsaw", "km": 689}}
    """
    km = DISTANCES.get((city_from, city_to)) or DISTANCES.get((city_to, city_from))
    if km is None:
        return json.dumps({
            "status": "error",
            "error": f"Distance {city_from} - {city_to} not found. Known pairs: {list(DISTANCES)}",
        }, ensure_ascii=False)

    return json.dumps({
        "status": "ok",
        "data": {"city_from": city_from, "city_to": city_to, "km": km},
    }, ensure_ascii=False)


class MountainInput(ToolInput):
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
    Example: get_mountain_height(mountain="Hoverla") -> {"status": "ok", "data": {"mountain": "Hoverla", "height_m": 2061}}
    """
    for name, height in MOUNTAINS.items():
        if name.lower() == mountain.lower():
            return json.dumps({
                "status": "ok",
                "data": {"mountain": name, "height_m": height},
            }, ensure_ascii=False)

    return json.dumps({
        "status": "error",
        "error": f"Mountain {mountain} not found. Available: {', '.join(MOUNTAINS)}",
    }, ensure_ascii=False)


class KnowledgeInput(ToolInput):
    query: str = Field(description='Search query in English, e.g. "first ascent of Everest"')

    @field_validator("query")
    @classmethod
    def query_valid(cls, v: str) -> str:
        if len(v) < 3:
            raise ValueError("Query: at least 3 characters")
        return v


@tool(args_schema=KnowledgeInput)
def search_knowledge(query: str) -> str:
    """Search for information in the knowledge base.

    Use this tool when you need reference information, facts, rules or recommendations from the knowledge base.
    Do NOT use it for calculations or actions.
    Do NOT use it for mountain heights, distances or coordinates: there are separate tools for them.
    Example: search_knowledge(query="first ascent of Everest") -> {"status": "ok", "data": ["Everest is the highest mountain on Earth...", "..."]}
    """
    results = get_knowledge_base().query(query_texts=[query], n_results=3)
    docs = results['documents'][0]

    return json.dumps({"status": "ok", "data": docs}, ensure_ascii=False)


class WebSearchInput(KnowledgeInput):
    pass


@tool(args_schema=WebSearchInput)
def web_search(query: str) -> str:
    """Search for information on the internet.

    Use this tool when you need reference information, facts, rules or recommendations and search_knowledge did not return the answer.
    Do NOT use it for calculations or actions.
    Do NOT use it for mountain heights, distances or coordinates: there are separate tools for them.
    Example: web_search(query="first ascent of Everest") -> {"status": "ok", "data": [{"title": "...", "href": "...", "body": "..."}]}
    """
    try:
        results = DDGS().text(query, max_results=3)
    except DDGSException as e:
        return json.dumps({"status": "error", "error": str(e)}, ensure_ascii=False)

    return json.dumps({"status": "ok", "data": results}, ensure_ascii=False)


class FlightInput(DistanceInput):
    date: str = Field(description='Departure date, YYYY-MM-DD, e.g. "2027-01-15"')

    @field_validator("date")
    @classmethod
    def date_valid(cls, v: str) -> str:
        datetime.strptime(v, "%Y-%m-%d")
        return v


@tool(args_schema=FlightInput)
def book_flight(city_from: str, city_to: str, date: str) -> str:
    """Забронювати авіапереліт (РИЗИКОВА ДІЯ — потребує підтвердження).

    Використовуй тільки коли користувач прямо просить забронювати переліт.
    Для бронювання достатньо міста вильоту, міста прильоту і дати — не уточнюй пасажирів, клас
    чи зворотний квиток і не шукай рейси.
    Підтвердження людини система запитує автоматично — не питай його сама, просто виклич tool.
    """
    return json.dumps({
        "status": "ok",
        "data": {"city_from": city_from, "city_to": city_to, "date": date},
    }, ensure_ascii=False)


def tool_error(e: Exception) -> str:
    """Помилка tool або валідації повертається моделі у стандартному форматі."""
    return json.dumps({'status': 'error', 'error': str(e)}, ensure_ascii=False)


TOOLS = [get_city_coordinates, calculate_distance, get_mountain_height, search_knowledge, web_search]
RISKY_TOOLS = [book_flight]
