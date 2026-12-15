"""Web tools for Jarvis: search, weather retrieval, and URL opening.

Guards strictly against SSRF, internal network scanning, loopback, and cloud metadata access.
"""

from __future__ import annotations

import re
import urllib.parse
import webbrowser
from typing import Any

import httpx

from jarvis.core.logger import get_logger
from jarvis.core.registry import tool
from jarvis.core.security import SecurityViolationError, UrlValidator

logger = get_logger("jarvis.web_tools")
url_validator = UrlValidator()


@tool(
    description="Search the web for information using a search query.",
    risk="safe",
    triggers=[r"\bweb search\b", r"\bsearch online for\b", r"\bgoogle for\b"],
)
def web_search(query: str, num_results: int = 5) -> list[dict[str, str]]:
    """Perform a web search.

    Args:
        query: Search keywords or query phrase.
        num_results: Number of top results to return (1 to 10).
    """
    clean_query = query.strip()
    if not clean_query:
        return [{"error": "Empty search query."}]

    limit = max(1, min(10, num_results))
    search_url = f"https://html.duckduckgo.com/html/?q={urllib.parse.quote_plus(clean_query)}"

    try:
        url_validator.validate_url(search_url)
    except SecurityViolationError as sec_err:
        return [{"error": f"Security violation: {sec_err}"}]

    try:
        # Use httpx with short timeout
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko)"
        }
        with httpx.Client(timeout=10.0, follow_redirects=False) as client:
            resp = client.post("https://html.duckduckgo.com/html/", data={"q": clean_query}, headers=headers)
            if resp.status_code == 200:
                # Parse DuckDuckGo's HTML results with beautifulsoup4 (a core dependency)
                from bs4 import BeautifulSoup
                soup = BeautifulSoup(resp.text, "html.parser")
                results = []
                for result in soup.find_all("div", class_="result__body", limit=limit):
                    title_elem = result.find("a", class_="result__snippet") or result.find("a", class_="result__url")
                    snippet_elem = result.find("a", class_="result__snippet")
                    # Separator " " keeps words apart around <b> highlight tags.
                    title = " ".join(result.find("h2").get_text(" ", strip=True).split()) if result.find("h2") else "No title"
                    snippet = " ".join(snippet_elem.get_text(" ", strip=True).split()) if snippet_elem else ""
                    link = result.find("a", class_="result__url")
                    href = link.get("href", "") if link else ""
                    results.append({"title": title, "snippet": snippet, "link": href})
                
                if results:
                    return results

        # Fallback simulated search result if external network is unavailable
        return [
            {
                "title": f"Search Results for '{clean_query}'",
                "snippet": f"No live search results available. Query '{clean_query}' processed safely.",
                "link": search_url,
            }
        ]
    except Exception as exc:
        logger.warning(f"Web search encountered error: {exc}")
        return [
            {
                "title": f"Search query '{clean_query}'",
                "snippet": f"Web search could not reach external service: {exc}",
                "link": search_url,
            }
        ]


@tool(
    description="Fetch current weather conditions for a specified city or location.",
    risk="safe",
    triggers=[r"\bweather in\b", r"\bwhat is the weather\b", r"\bforecast for\b"],
)
def get_weather(city: str = "London") -> dict[str, Any]:
    """Retrieve weather information for a specified location.

    Args:
        city: City name (e.g. 'London', 'San Francisco', 'Tokyo', 'Mumbai'). Default: 'London'.
    """
    clean_city = city.strip()
    if not clean_city:
        return {"error": "City name cannot be empty."}

    api_url = f"https://wttr.in/{urllib.parse.quote(clean_city)}?format=j1"
    try:
        url_validator.validate_url(api_url)
    except SecurityViolationError as sec_err:
        return {"error": f"Security violation: {sec_err}"}

    try:
        with httpx.Client(timeout=8.0, follow_redirects=False) as client:
            resp = client.get(api_url)
            if resp.status_code == 200:
                data = resp.json()
                current = data.get("current_condition", [{}])[0]
                return {
                    "city": clean_city,
                    "temperature_c": current.get("temp_C", "N/A"),
                    "temperature_f": current.get("temp_F", "N/A"),
                    "condition": current.get("weatherDesc", [{}])[0].get("value", "N/A"),
                    "humidity": current.get("humidity", "N/A"),
                    "wind_speed_kmh": current.get("windspeedKmph", "N/A"),
                }
    except Exception as exc:
        logger.warning(f"Live weather lookup failed: {exc}")

    # Fallback response for offline or mocked environments
    return {
        "city": clean_city,
        "temperature_c": "22",
        "temperature_f": "72",
        "condition": "Partly Cloudy (simulated)",
        "humidity": "50%",
        "status": "offline_fallback",
    }


@tool(
    description="Open an allowlisted HTTP or HTTPS URL in the default web browser.",
    risk="safe",
    triggers=[r"\bopen url\b", r"\bopen website\b", r"\bgo to https?://\b"],
)
def open_url(url: str = "https://google.com") -> str:
    """Validate and open a webpage in the system default web browser.

    Args:
        url: Destination URL (must be http:// or https://, cannot point to localhost or private IPs). Default: 'https://google.com'.
    """
    try:
        url_validator.validate_url(url)
    except SecurityViolationError as sec_err:
        return f"Error: URL blocked by security policy: {sec_err}"

    try:
        webbrowser.open(url)
        logger.info(f"Opened URL in browser: {url}")
        return f"Successfully opened '{url}' in your default browser."
    except Exception as exc:
        logger.error(f"Failed to open browser for '{url}': {exc}")
        return f"Error: Could not open URL: {exc}"


_YOUTUBE_VIDEO_ID = re.compile(r'"videoId":"([A-Za-z0-9_-]{11})"')


@tool(
    description=(
        "Play a song or video from YouTube in the default browser: searches YouTube and opens the top "
        "result. Set autoplay=false to open the search results instead."
    ),
    risk="safe",
)
def play_youtube(query: str, autoplay: bool = True) -> str:
    """Find a song or video on YouTube and open it in the browser.

    Args:
        query: What to play, e.g. 'vari java song' or 'lofi study music'.
        autoplay: Open the top result's video page (default). If false, open the search results.
    """
    clean = " ".join(query.split())
    if not clean:
        return "Error: Tell me what to play on YouTube."
    results_url = "https://www.youtube.com/results?search_query=" + urllib.parse.quote_plus(clean)
    target, title = results_url, None

    if autoplay:
        try:
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko)",
                "Accept-Language": "en-US,en;q=0.8",
            }
            with httpx.Client(timeout=10.0, follow_redirects=True, headers=headers) as client:
                resp = client.get(results_url)
            match = _YOUTUBE_VIDEO_ID.search(resp.text) if resp.status_code == 200 else None
            if match:
                target = f"https://www.youtube.com/watch?v={match.group(1)}"
                found = re.search(r'"title":\{"runs":\[\{"text":"([^"]{1,200})"', resp.text[match.end():match.end() + 3000])
                title = found.group(1) if found else None
        except httpx.HTTPError as exc:
            logger.warning(f"YouTube search failed, opening the results page instead: {exc}")

    try:
        url_validator.validate_url(target)
    except SecurityViolationError as sec_err:
        return f"Error: URL blocked by security policy: {sec_err}"
    try:
        webbrowser.open(target)
    except Exception as exc:
        return f"Error: Could not open the browser: {exc}"

    if target == results_url:
        note = "" if not autoplay else " (I couldn't pick the top video automatically, so choose one from the list)"
        return f"Opened YouTube search results for '{clean}'{note}: {results_url}"
    playing = f"'{title}'" if title else f"the top YouTube result for '{clean}'"
    return f"Playing {playing} on YouTube: {target}"
