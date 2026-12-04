"""Weather lookup using the free Open-Meteo API (no API key needed).

Getting the weather for a place name takes two web requests:
    1. Geocoding: "Pune" -> latitude 18.52, longitude 73.86
    2. Forecast:  those coordinates -> current weather + daily forecast

Try it from the terminal:  python -m agrosage.weather Pune
"""

import sys
from dataclasses import dataclass

import httpx

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEOUT_SECONDS = 15
MAX_FORECAST_DAYS = 7

# Open-Meteo describes the sky with a number (a "WMO weather code").
# This table turns the number into words.
WEATHER_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Fog with frost",
    51: "Light drizzle",
    53: "Drizzle",
    55: "Heavy drizzle",
    56: "Light freezing drizzle",
    57: "Freezing drizzle",
    61: "Light rain",
    63: "Rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Freezing rain",
    71: "Light snow",
    73: "Snow",
    75: "Heavy snow",
    77: "Snow grains",
    80: "Light rain showers",
    81: "Rain showers",
    82: "Violent rain showers",
    85: "Light snow showers",
    86: "Snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with light hail",
    99: "Thunderstorm with hail",
}


class WeatherError(Exception):
    """Raised when the weather cannot be fetched (unknown place, no network...)."""


@dataclass(frozen=True)
class Location:
    """A place found by the geocoding service."""

    name: str
    region: str  # state or province; may be empty
    country: str
    latitude: float
    longitude: float

    @property
    def label(self) -> str:
        """A readable name such as "Pune, Maharashtra, India"."""
        return ", ".join(part for part in (self.name, self.region, self.country) if part)


@dataclass(frozen=True)
class DailyForecast:
    """The forecast for one day."""

    date: str  # "2026-12-04"
    description: str
    temp_max_c: float
    temp_min_c: float
    rain_mm: float
    rain_chance_percent: int | None  # None when the service has no estimate


@dataclass(frozen=True)
class WeatherReport:
    """Current conditions and the daily forecast for one place."""

    location: Location
    description: str
    temperature_c: float
    humidity_percent: int
    wind_kmh: float
    rain_mm: float
    forecast: list[DailyForecast]


def describe_code(code) -> str:
    """Turn a WMO weather code into words."""
    return WEATHER_CODES.get(code, "Unknown conditions")


def _get_json(client: httpx.Client, url: str, params: dict) -> dict:
    """Make one GET request and return the JSON reply as a dictionary."""
    try:
        response = client.get(url, params=params, timeout=TIMEOUT_SECONDS)
        response.raise_for_status()  # turns HTTP 4xx/5xx replies into errors
        return response.json()
    except httpx.TimeoutException as exc:
        raise WeatherError("The weather service took too long to respond.") from exc
    except httpx.HTTPStatusError as exc:
        raise WeatherError(
            f"The weather service returned an error (HTTP {exc.response.status_code})."
        ) from exc
    except httpx.HTTPError as exc:
        raise WeatherError(f"Could not reach the weather service: {exc}") from exc
    except ValueError as exc:  # the reply was not valid JSON
        raise WeatherError("The weather service sent an unreadable reply.") from exc


def find_location(place: str, client: httpx.Client) -> Location:
    """Look up a place name and return its coordinates.

    Raises:
        WeatherError: if the name is empty or no such place is found.
    """
    place = place.strip()
    if not place:
        raise WeatherError("Please give a place name, for example 'Pune'.")

    data = _get_json(
        client, GEOCODING_URL, {"name": place, "count": 1, "language": "en"}
    )
    results = data.get("results")
    if not results:
        raise WeatherError(f"No place called '{place}' was found. Check the spelling.")

    top = results[0]
    return Location(
        name=top["name"],
        region=top.get("admin1", ""),
        country=top.get("country", ""),
        latitude=top["latitude"],
        longitude=top["longitude"],
    )


def get_weather(
    place: str, days: int = 3, client: httpx.Client | None = None
) -> WeatherReport:
    """Return current weather and a daily forecast for a place name.

    Args:
        place: A city, town, or village name, e.g. "Pune" or "Nashik".
        days: How many forecast days to include (1 to 7), starting today.
        client: Optional HTTP client. Tests pass one with fake replies so they
            never touch the internet.

    Raises:
        WeatherError: for an unknown place, a bad `days` value, network
            problems, or an unexpected reply.
    """
    if not 1 <= days <= MAX_FORECAST_DAYS:
        raise WeatherError(f"days must be between 1 and {MAX_FORECAST_DAYS}.")

    # Use the caller's client, or make one and close it when we are done.
    own_client = client is None
    client = client or httpx.Client()
    try:
        location = find_location(place, client)
        data = _get_json(
            client,
            FORECAST_URL,
            {
                "latitude": location.latitude,
                "longitude": location.longitude,
                "current": "temperature_2m,relative_humidity_2m,precipitation,"
                "wind_speed_10m,weather_code",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,"
                "precipitation_sum,precipitation_probability_max",
                "timezone": "auto",  # dates and times in the place's own timezone
                "forecast_days": days,
            },
        )
    finally:
        if own_client:
            client.close()

    try:
        current = data["current"]
        daily = data["daily"]
        forecast = [
            DailyForecast(
                date=daily["time"][i],
                description=describe_code(daily["weather_code"][i]),
                temp_max_c=daily["temperature_2m_max"][i],
                temp_min_c=daily["temperature_2m_min"][i],
                rain_mm=daily["precipitation_sum"][i],
                rain_chance_percent=daily["precipitation_probability_max"][i],
            )
            for i in range(len(daily["time"]))
        ]
        return WeatherReport(
            location=location,
            description=describe_code(current["weather_code"]),
            temperature_c=current["temperature_2m"],
            humidity_percent=current["relative_humidity_2m"],
            wind_kmh=current["wind_speed_10m"],
            rain_mm=current["precipitation"],
            forecast=forecast,
        )
    except (KeyError, IndexError, TypeError) as exc:
        raise WeatherError("The weather service sent an unexpected reply.") from exc


def format_report(report: WeatherReport) -> str:
    """Turn a WeatherReport into readable text.

    The same text is shown to people in the terminal and, in Phase 5, handed
    to the AI agent as the result of its weather tool.
    """
    lines = [
        f"Weather for {report.location.label}",
        f"Now: {report.description}, {report.temperature_c}°C, "
        f"humidity {report.humidity_percent}%, wind {report.wind_kmh} km/h, "
        f"rain {report.rain_mm} mm",
        "Forecast:",
    ]
    for day in report.forecast:
        chance = (
            "" if day.rain_chance_percent is None
            else f" ({day.rain_chance_percent}% chance)"
        )
        lines.append(
            f"  {day.date}: {day.description}, {day.temp_min_c}°C to "
            f"{day.temp_max_c}°C, rain {day.rain_mm} mm{chance}"
        )
    return "\n".join(lines)


def main() -> int:
    """Print the weather for the place given on the command line."""
    place = " ".join(sys.argv[1:])
    try:
        print(format_report(get_weather(place)))
    except WeatherError as exc:
        print(f"Weather lookup failed: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
