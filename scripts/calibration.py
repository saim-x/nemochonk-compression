"""Reproducible mixed text, distinct from held-out evaluation prompts."""

import json
import random

CASES = [
    (
        "How do I keep the first occurrence of each word in Python?",
        "Dictionary keys preserve insertion order. For hashable words, use list(dict.fromkeys(words)).",
    ),
    (
        "Show a query for sales totals by month.",
        "SELECT date_trunc('month', sold_at) AS period, SUM(amount) AS total FROM sales GROUP BY 1 ORDER BY 1;",
    ),
    (
        "Translate to French. The train leaves after lunch.",
        "Le train part après le déjeuner.",
    ),
    (
        "¿Por qué es azul el cielo?",
        "Las moléculas del aire dispersan la luz azul más que la luz roja.",
    ),
    (
        "Write a JavaScript function to select even numbers.",
        "const evens = xs => xs.filter(x => x % 2 === 0);",
    ),
    (
        "Explain why a unit test might be flaky.",
        "Clock time, random seeds and shared state can change outcomes. Run the test alone, freeze time and log the seed.",
    ),
    (
        "Return a JSON object describing a book with title and page count.",
        '{"title":"A Guide to Tides","pages":192}',
    ),
    (
        "Summarize this. A coastal town voted to repair the pier. Work starts next spring.",
        "Pier repairs are scheduled for next spring.",
    ),
    (
        "What happens during a lunar eclipse?",
        "Earth moves between the Sun and the Moon. Its shadow falls on the lunar surface.",
    ),
    (
        "Describe a quiet market just before sunrise.",
        "A vendor swept yesterday's leaves from the steps. The baker slid a tray of warm rolls onto the counter.",
    ),
    (
        "How does binary search work?",
        "Compare the target to the middle element of a sorted sequence. Discard one half after each comparison.",
    ),
    (
        "Explain cache eviction to a beginner.",
        "When a cache fills up, it needs space for new items. An LRU policy removes the least recently used item first.",
    ),
    ("اردو میں ایک جملہ لکھیں۔", "بارش کے بعد موسم خوشگوار ہو گیا۔"),
    (
        "Identify the problem in this loop. for i in range(len(xs)): print(xs[i+1])",
        "The last index is out of bounds. Iterate over xs[1:] directly if you want to skip the first element.",
    ),
    (
        "What is the derivative of sin(x) squared?",
        "By the chain rule it is 2 sin(x) cos(x), or sin(2x).",
    ),
    ("Give a shell command to count lines in a text file.", "wc -l notes.txt"),
    (
        "What information is missing to calculate travel time from distance?",
        "The average speed over the trip.",
    ),
    (
        "How can I represent a two-dimensional point in Rust?",
        "struct Point { x: f64, y: f64 }",
    ),
    (
        "Write one sentence about evaporation in German.",
        "Wasser verdunstet auch bei Raumtemperatur.",
    ),
    (
        "How should an HTTP client handle a rate limit?",
        "Respect Retry-After, cap the number of attempts and add random jitter to the delay.",
    ),
]


def corpus():
    rng = random.Random(3060)
    cases = CASES.copy()
    for _ in range(12):
        n, m, k = rng.sample(range(3, 55), 3)
        cases.append(
            (
                f"{n} boxes hold {m} pencils each. I give away {k}. How many remain?",
                f"The boxes hold {n} × {m} = {n * m} pencils. After giving away {k}, I have {n * m - k}.",
            )
        )
        cases.append(
            (
                f"Extract item and quantity as JSON. Order {n} green mugs for shelf {k}.",
                json.dumps({"item": "green mugs", "quantity": n}),
            )
        )
    rng.shuffle(cases)
    for q, a in cases:
        yield (
            '[MODEL_SETTINGS]{"reasoning_effort":"low"}[/MODEL_SETTINGS][INST]'
            + q
            + "[/INST]"
            + a
            + "</s>"
        )


if __name__ == "__main__":
    print("\n".join(corpus()))
