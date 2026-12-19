"""
Keep the live demo awake for recruiters.

Streamlit Community Cloud puts a free app to sleep after 12 hours without
visitors; the next visitor then sees a "wake up" screen and waits about a
minute. A scheduled GitHub Action (.github/workflows/keep_awake.yml) runs this
script every 6 hours: it opens the app in a headless browser and, if the app
is asleep, clicks the wake-up button. Free on a public repository.

    python scripts/keep_awake.py
"""

from playwright.sync_api import sync_playwright

APP_URL = "https://earning-intelligence.streamlit.app"
WAKE_BUTTON_TEXT = "get this app back up"   # Streamlit's button: "Yes, get this app back up!"


def main() -> None:
    with sync_playwright() as browser_engine:
        browser = browser_engine.chromium.launch()
        page = browser.new_page()
        page.goto(APP_URL, timeout=120_000)
        page.wait_for_timeout(15_000)        # let the page settle

        wake_button = page.get_by_text(WAKE_BUTTON_TEXT, exact=False)
        if wake_button.count() > 0:
            wake_button.first.click()
            print("The app was asleep: clicked the wake-up button.")
            page.wait_for_timeout(90_000)    # stay while it boots
        else:
            print("The app is awake.")
        browser.close()


if __name__ == "__main__":
    main()
