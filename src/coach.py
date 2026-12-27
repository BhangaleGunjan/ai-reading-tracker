import os
from dotenv import load_dotenv

load_dotenv()

# Default free-tier model on Groq (fast and widely available)
DEFAULT_MODEL = "llama-3.1-8b-instant"


def _fallback_nudge(
    book_title: str,
    finish_prob: float,
    days_remaining: float,
    consecutive_zeros: int,
    avg_daily_pages: float,
) -> str:
    """Rule-based fallback so the app works even without a Groq API key."""
    if consecutive_zeros >= 3:
        return (
            f"You've missed {consecutive_zeros} days on '{book_title}'. "
            f"No guilt—just read 10 pages today to break the stall and lift your odds "
            f"above {round(finish_prob * 100)}%."
        )
    if finish_prob >= 0.80:
        return (
            f"Strong momentum on '{book_title}' ({round(finish_prob * 100)}% finish odds). "
            f"At ~{avg_daily_pages:.0f} pages/day, you're roughly {days_remaining:.0f} days out. Keep the streak alive!"
        )
    if finish_prob >= 0.50:
        return (
            f"You're in the middle zone on '{book_title}' ({round(finish_prob * 100)}% finish odds). "
            f"Adding just 5–10 extra pages per day over the next 3 days will push you firmly into the safe zone."
        )
    return (
        f"'{book_title}' is showing higher DNF risk ({round((1 - finish_prob) * 100)}%). "
        f"Try shrinking today's goal to a single chapter or 10 easy pages to rebuild momentum."
    )


def get_reading_coach_nudge(
    book_title: str,
    genre: str,
    pct_complete: float,
    finish_prob: float,
    days_remaining: float,
    consecutive_zeros: int,
    avg_daily_pages: float,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
) -> tuple[str, str]:
    """
    Returns (message, source_label) where source_label is 'Groq AI' or 'Local Rule Engine'.
    """
    key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()
    if not key:
        return (
            _fallback_nudge(
                book_title, finish_prob, days_remaining, consecutive_zeros, avg_daily_pages
            ),
            "Local Rule Engine (no GROQ_API_KEY set)",
        )

    try:
        from groq import Groq

        client = Groq(api_key=key)
        prompt = (
            f"You are a concise, motivating reading coach. Give a practical 2-sentence nudge "
            f"for a reader currently at {pct_complete * 100:.0f}% of '{book_title}' ({genre}).\n"
            f"- Predicted completion probability: {finish_prob * 100:.0f}%\n"
            f"- Estimated days remaining: {days_remaining:.0f}\n"
            f"- Consecutive 0-page days: {consecutive_zeros}\n"
            f"- Average daily pace: {avg_daily_pages:.1f} pages/day\n"
            f"Be direct, encouraging, and specific to these numbers. Do not use hashtags or fluff."
        )

        completion = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a sharp, supportive reading coach who keeps advice under 50 words.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.7,
            max_tokens=120,
        )
        reply = completion.choices[0].message.content.strip()
        return reply, f"Groq AI ({model})"

    except Exception:
        # Graceful fallback if key is invalid, offline, or rate-limited
        return (
            _fallback_nudge(
                book_title, finish_prob, days_remaining, consecutive_zeros, avg_daily_pages
            ),
            "Local Rule Engine (Groq fallback)",
        )


if __name__ == "__main__":
    msg, src = get_reading_coach_nudge(
        book_title="Project Hail Mary",
        genre="Science Fiction",
        pct_complete=0.45,
        finish_prob=0.68,
        days_remaining=9,
        consecutive_zeros=2,
        avg_daily_pages=24.0,
    )
    print(f"[{src}]\n{msg}")