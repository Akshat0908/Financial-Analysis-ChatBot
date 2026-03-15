from langchain_community.tools import DuckDuckGoSearchResults
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper

def perform_web_search(query, num_results=3):
    """
    Performs a live web search using DuckDuckGo.
    Returns a formatted string containing search results.
    """
    try:
        wrapper = DuckDuckGoSearchAPIWrapper(region="wt-wt", time="y", max_results=num_results)
        search = DuckDuckGoSearchResults(api_wrapper=wrapper)
        
        results = search.invoke(query)
        return results
    except Exception as e:
        print(f"Error performing web search: {e}")
        return f"Could not fetch web search results due to an error: {str(e)}"
