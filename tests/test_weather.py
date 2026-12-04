"""Tests for agrosage.weather.

No test touches the internet. httpx.MockTransport lets us give the HTTP client
a function that plays the role of the Open-Meteo servers.
"""

import httpx
import pytest

from agrosage.weather import (
    FORECAST_URL,
    GEOCODING_URL,
    WeatherError,
    describe_code,
    format_report,
    get_weather,
)

# Trimmed copies of real Open-Meteo replies.
GEOCODING_REPLY = {
    "results": [
        {
            "name": "Pune",
            "latitude": 18.51957,
            "longitude": 73.85535,
            "country": "India",
            "admin1": "Maharashtra",
        }
    ]
}
FORECAST_REPLY = {
    "current": {
        "temperature_2m": 32.1,
        "relative_humidity_2m": 31,
        "precipitation": 0.0,
        "wind_speed_10m": 5.7,
        "weather_code": 2,
    },
    "daily": {
        "time": ["2026-12-04", "2026-12-05"],
        "weather_code": [2, 63],
        "temperature_2m_max": [32.1, 28.0],
        "temperature_2m_min": [19.4, 18.0],
        "precipitation_sum": [0.0, 12.5],
        "precipitation_probability_max": [0, 80],
    },
}


def make_client(geocoding=GEOCODING_REPLY, forecast=FORECAST_REPLY, requests=None):
    """Build an httpx client whose "server" returns the given replies.

    A reply can be a dict (sent as JSON with status 200), an int (sent as that
    HTTP status), or an exception (raised, to simulate a network failure).
    """

    def handler(request):
        if requests is not None:
            requests.append(request)
        reply = geocoding if str(request.url).startswith(GEOCODING_URL) else forecast
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, int):
            return httpx.Response(reply, json={"error": True})
        return httpx.Response(200, json=reply)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_get_weather_returns_current_conditions_and_forecast():
    report = get_weather("Pune", days=2, client=make_client())

    assert report.location.label == "Pune, Maharashtra, India"
    assert report.description == "Partly cloudy"
    assert report.temperature_c == 32.1
    assert report.humidity_percent == 31
    assert len(report.forecast) == 2
    assert report.forecast[1].description == "Rain"
    assert report.forecast[1].rain_mm == 12.5
    assert report.forecast[1].rain_chance_percent == 80


def test_forecast_request_uses_coordinates_from_geocoding():
    requests = []

    get_weather("Pune", days=2, client=make_client(requests=requests))

    assert len(requests) == 2
    assert requests[0].url.params["name"] == "Pune"
    forecast_request = requests[1]
    assert str(forecast_request.url).startswith(FORECAST_URL)
    assert forecast_request.url.params["latitude"] == "18.51957"
    assert forecast_request.url.params["longitude"] == "73.85535"
    assert forecast_request.url.params["forecast_days"] == "2"


def test_unknown_place_raises_weather_error():
    client = make_client(geocoding={"generationtime_ms": 0.1})  # no "results"

    with pytest.raises(WeatherError, match="No place called 'Atlantis'"):
        get_weather("Atlantis", client=client)


def test_empty_place_is_rejected_without_a_request():
    requests = []

    with pytest.raises(WeatherError, match="place name"):
        get_weather("   ", client=make_client(requests=requests))
    assert requests == []


@pytest.mark.parametrize("days", [0, 8, -1])
def test_invalid_days_are_rejected(days):
    with pytest.raises(WeatherError, match="days must be between"):
        get_weather("Pune", days=days, client=make_client())


def test_server_error_raises_weather_error():
    with pytest.raises(WeatherError, match="HTTP 500"):
        get_weather("Pune", client=make_client(forecast=500))


def test_timeout_raises_weather_error():
    client = make_client(geocoding=httpx.ConnectTimeout("too slow"))

    with pytest.raises(WeatherError, match="too long"):
        get_weather("Pune", client=client)


def test_network_failure_raises_weather_error():
    client = make_client(geocoding=httpx.ConnectError("no internet"))

    with pytest.raises(WeatherError, match="Could not reach"):
        get_weather("Pune", client=client)


def test_unexpected_reply_raises_weather_error():
    client = make_client(forecast={"current": {}})  # missing fields

    with pytest.raises(WeatherError, match="unexpected reply"):
        get_weather("Pune", client=client)


def test_describe_code_handles_unknown_codes():
    assert describe_code(95) == "Thunderstorm"
    assert describe_code(12345) == "Unknown conditions"


def test_format_report_is_readable():
    text = format_report(get_weather("Pune", days=2, client=make_client()))

    assert "Weather for Pune, Maharashtra, India" in text
    assert "Now: Partly cloudy, 32.1°C" in text
    assert "2026-12-05: Rain, 18.0°C to 28.0°C, rain 12.5 mm (80% chance)" in text
