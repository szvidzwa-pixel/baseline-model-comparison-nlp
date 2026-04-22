from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random

import pandas as pd


HAM_TEMPLATES = [
    "can we move our meeting to {time}",
    "please send me the notes from {place}",
    "i am running late but will be there by {time}",
    "thanks for helping with the {item}",
    "let us meet at {place} after class",
    "did you finish the {item} for tomorrow",
    "i can pick up {item} on my way home",
    "reminder that practice starts at {time}",
    "call me when you arrive at {place}",
    "the group project draft is in the shared folder",
    "i emailed the professor about the {item}",
    "can you review my slides before {time}",
    "dinner is ready whenever you get back",
    "i will text you the address for {place}",
    "please bring the {item} to the meeting",
    "feel free to use my notes before {time}",
    "your reward for volunteering is ready at {place}",
    "can you claim the lab booking for {time}",
    "i found a free parking spot near {place}",
    "the office said your voucher for the {item} is ready",
]

SPAM_TEMPLATES = [
    "free entry in our {prize} draw text {code} to claim now",
    "urgent your account is selected for a {prize} reward click {link}",
    "win a guaranteed {prize} by replying {code} today",
    "exclusive offer claim your {prize} before {time}",
    "congratulations you were chosen for a {prize} voucher visit {link}",
    "final notice pay a small fee to unlock your {prize}",
    "limited time deal get cash bonus now by texting {code}",
    "you have won a {prize} package confirm at {link}",
    "claim your reward immediately or lose this {prize}",
    "act now to secure your free {prize} membership",
    "hello we tried to reach you about your {prize} benefit visit {link}",
    "reply {code} to stop missing this reward opportunity",
    "special notice your line qualifies for a free {prize} today",
]

TIMES = ["5pm", "6pm", "7:30pm", "tomorrow morning", "8am", "lunchtime"]
PLACES = ["the library", "campus center", "the lab", "the station", "room 204", "the cafe"]
ITEMS = ["assignment", "slides", "report", "charger", "grocery list", "meeting agenda"]
PRIZES = ["cash", "gift card", "holiday", "bonus", "iphone", "shopping"]
CODES = ["YES", "WIN", "CASH", "FREE", "CLAIM", "NOW"]
LINKS = ["bit.ly/reward", "claim-now.example", "bonus-link.example", "tiny.cc/prize"]
HAM_SUFFIXES = [
    "",
    "",
    "",
    " please confirm when you can",
    " no rush",
    " thanks",
    " after class is fine too",
]
SPAM_SUFFIXES = [
    "",
    "",
    " limited spots available",
    " offer ends tonight",
    " do not miss out",
    " reply stop to unsubscribe",
]


@dataclass(frozen=True)
class DatasetBuildResult:
    path: Path
    row_count: int
    ham_count: int
    spam_count: int


def _expand_messages(seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []

    for _ in range(180):
        template = rng.choice(HAM_TEMPLATES)
        text = template.format(
            time=rng.choice(TIMES),
            place=rng.choice(PLACES),
            item=rng.choice(ITEMS),
        )
        if rng.random() < 0.22:
            text += rng.choice(
                [
                    " free to join if you want",
                    " claim your copy from the desk",
                    " prize for attendance will be shared later",
                    " reward points will show next week",
                ]
            )
        text += rng.choice(HAM_SUFFIXES)
        rows.append(
            {
                "label": "ham",
                "text": text,
            }
        )

    for _ in range(120):
        template = rng.choice(SPAM_TEMPLATES)
        text = template.format(
            prize=rng.choice(PRIZES),
            code=rng.choice(CODES),
            link=rng.choice(LINKS),
            time=rng.choice(TIMES),
        )
        if rng.random() < 0.28:
            text += rng.choice(
                [
                    " can we talk later",
                    " let me know if you are interested",
                    " this was shared with your group",
                    " thank you for your time",
                ]
            )
        text += rng.choice(SPAM_SUFFIXES)
        rows.append(
            {
                "label": "spam",
                "text": text,
            }
        )

    # Add a small amount of deterministic label noise so the benchmark is not
    # perfectly separable. This makes the comparison more realistic and keeps
    # the homework story focused on baseline evaluation rather than a toy task.
    flip_count = max(1, int(len(rows) * 0.08))
    indices_to_flip = rng.sample(range(len(rows)), k=flip_count)
    for index in indices_to_flip:
        rows[index]["label"] = "spam" if rows[index]["label"] == "ham" else "ham"

    rng.shuffle(rows)
    frame = pd.DataFrame(rows)
    frame.insert(0, "message_id", [f"msg_{index:04d}" for index in range(1, len(frame) + 1)])
    return frame


def ensure_dataset(dataset_path: Path, seed: int) -> DatasetBuildResult:
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    frame = _expand_messages(seed)
    frame.to_csv(dataset_path, index=False)
    label_counts = frame["label"].value_counts()
    return DatasetBuildResult(
        path=dataset_path,
        row_count=len(frame),
        ham_count=int(label_counts.get("ham", 0)),
        spam_count=int(label_counts.get("spam", 0)),
    )
