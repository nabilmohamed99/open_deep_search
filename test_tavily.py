
import os
from dotenv import load_dotenv
from tavily import TavilyClient

def test_tavily_api_key():
    """
    Tests the Tavily API key by loading it from a .env file,
    initializing the client, and performing a simple search.
    """
    print("--- Starting Tavily API Key Test ---")

    # 1. Load environment variables from .env file
    # This will search for a .env file in the current directory and load it.
    load_dotenv()
    print("Attempted to load variables from .env file.")

    # 2. Retrieve the API key from environment variables
    api_key = os.environ.get("TAVILY_API_KEY")

    # 3. Check if the API key was found
    if not api_key:
        print("\n[ERROR] TAVILY_API_KEY not found in environment variables.")
        print("Please ensure your .env file is in the correct directory and contains the line:")
        print('TAVILY_API_KEY="your_actual_api_key"')
        print("--- Test Failed ---")
        return

    print("\n[SUCCESS] TAVILY_API_KEY found in environment variables.")
    # For security, we only show the first and last few characters of the key
    print(f"Key Loaded: '{api_key[:4]}...{api_key[-4:]}'")

    # 4. Initialize the Tavily client
    try:
        print("\nInitializing TavilyClient...")
        client = TavilyClient(api_key=api_key)
        print("[SUCCESS] TavilyClient initialized.")
    except Exception as e:
        print(f"\n[ERROR] Failed to initialize TavilyClient: {e}")
        print("--- Test Failed ---")
        return

    # 5. Perform a test search
    try:
        print("\nPerforming a test search for 'what is langgraph?'...")
        response = client.search(query="iam offre poste payé", max_results=1)
        print("[SUCCESS] Search completed.")
        print("\n--- Test Result ---")
        print(response)
        print("\n--- Test Finished Successfully ---")
    except Exception as e:
        print(f"\n[ERROR] An error occurred during the search: {e}")
        print("This might be due to an invalid API key or a network issue.")
        print("--- Test Failed ---")

if __name__ == "__main__":
    test_tavily_api_key()
