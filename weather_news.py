
import asyncio
import os

from ddgs import DDGS

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient


# ============================================================
# 1. WEATHER NEWS SEARCH TOOL
# ============================================================

def search_weather_news(city: str) -> str:
    """
    Search for today's weather news and weather-related
    updates for the specified city using DuckDuckGo News.

    Returns the latest available news headlines, descriptions,
    publication dates and source links for the city.
    """

    try:
        results = DDGS().news(
            query=f"{city} weather today",
            region="wt-wt",
            timelimit="d",
            max_results=5
        )

        if not results:
            return f"No recent weather news found for {city}."

        formatted_results = []

        for index, result in enumerate(results, start=1):

            title = result.get("title", "No title")
            description = result.get("body", "No description")
            date = result.get("date", "Date unavailable")
            source = result.get("source", "Unknown source")
            url = result.get("url", "")

            formatted_results.append(
                f"""
                News {index}
                Title: {title}
                Description: {description}
                Date: {date}
                Source: {source}
                URL: {url}
                """
            )

        return "\n".join(formatted_results)

    except Exception as e:
        return f"Weather news search failed for {city}: {str(e)}"


# ============================================================
# 2. GET CITY INPUT
# ============================================================

city = input("Which city? ").strip()

if not city:
    raise ValueError("Please enter a valid city name.")


# ============================================================
# 3. CREATE AUTOGEN AGENT
# ============================================================

async def main():

    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError(
            "OPENAI_API_KEY is missing. "
            "Set the API key in PowerShell before running."
        )

    model_client = OpenAIChatCompletionClient(
        model="gpt-4o-mini"
    )

    try:

        agent = AssistantAgent(
            name="weather_news",

            model_client=model_client,

            tools=[search_weather_news],

            system_message="""
            You are a Weather News Assistant.

            Your responsibility is to provide today's
            weather-related news for the city requested
            by the user.

            Instructions:

            1. Always use the search_weather_news tool
               to obtain current weather news.

            2. Do not answer using general knowledge
               or invent weather conditions.

            3. Analyse the search results before responding.

            4. Mention important weather conditions,
               warnings or developments when supported
               by the search results.

            5. Keep the answer short and simple.

            6. Return EXACTLY THREE short lines.

            7. Do not add an introduction, conclusion,
               numbered list or extra explanation.

            8. If no reliable news is found, clearly
               communicate that in the three lines.
            """,

            reflect_on_tool_use=True
        )

        print("\nSearching weather news...\n")

        await Console(
            agent.run_stream(
                task=(
                    f"Find today's latest weather news "
                    f"and important weather updates for {city}. "
                    f"Use the search tool and provide "
                    f"exactly three short lines."
                )
            )
        )

    finally:

        await model_client.close()


# ============================================================
# 4. EXECUTE APPLICATION
# ============================================================

if __name__ == "__main__":
    asyncio.run(main())
