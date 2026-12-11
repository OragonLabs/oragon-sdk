"""Give the model plain Python functions; `act()` runs the tool loop for you.

    pip install oragon
    python examples/04-tools/weather_agent.py
"""

from oragon import Engine, LocalModel, Oragon

MODEL = LocalModel.QWEN2_5_1_5B

FORECASTS = {"lagos": (31, "humid, light rain"), "nairobi": (24, "sunny"), "oslo": (2, "snow")}


def get_weather(city: str) -> dict:
    """Current temperature in Celsius and conditions for a city."""
    temp, sky = FORECASTS.get(city.lower(), (20, "unknown"))
    return {"city": city, "temp_c": temp, "conditions": sky}


def convert_to_fahrenheit(celsius: float) -> float:
    """Convert a temperature from Celsius to Fahrenheit."""
    return round(celsius * 9 / 5 + 32, 1)


def main() -> None:
    with Oragon(engine=Engine.EMBEDDED, model=MODEL) as client:
        reply = client.chat.act(
            messages="What's the weather in Lagos right now, in Fahrenheit?",
            tools=[get_weather, convert_to_fahrenheit],
            on_tool=lambda name, arguments, result: print(f"  tool {name}({arguments}) -> {result}"),
        )
        print(reply.choices[0].message.content)


if __name__ == "__main__":
    main()
