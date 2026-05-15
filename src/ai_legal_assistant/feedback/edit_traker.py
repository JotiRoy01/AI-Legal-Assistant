import json
from pathlib import Path


class EditTracker:

    def __init__(self):
        self.path = Path("data/feedback/preferences.json")

    def save_feedback(self, original, edited):

        feedback = {
            "original": original,
            "edited": edited
        }

        if self.path.exists():
            data = json.loads(self.path.read_text())
        else:
            data = []

        data.append(feedback)

        self.path.write_text(
            json.dumps(data, indent=2)
        )