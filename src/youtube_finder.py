import os
import requests

YOUTUBE_SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"
REQUEST_TIMEOUT_SECONDS = 5


def get_youtube_links(query: str, max_results: int = 3) -> list[str]:
    """
    Fetch top YouTube video links using YouTube Data API v3.
    Returns an empty list (never raises) if the API key is missing or the
    request fails, so a YouTube outage never takes down the chatbot.
    """
    api_key = os.getenv("YOUTUBE_API_KEY")
    if not api_key:
        return []

    params = {
        "part": "snippet",
        "q": query,
        "key": api_key,
        "maxResults": max_results,
        "type": "video",
    }

    try:
        response = requests.get(YOUTUBE_SEARCH_URL, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError) as exc:
        print(f"[youtube_finder] Skipping YouTube results due to error: {exc}")
        return []

    links = []
    for item in data.get("items", []):
        video_id = item.get("id", {}).get("videoId")
        video_title = item.get("snippet", {}).get("title")
        if video_id and video_title:
            links.append(f'<a href="https://www.youtube.com/watch?v={video_id}" target="_blank">{video_title}</a>')

    return links
