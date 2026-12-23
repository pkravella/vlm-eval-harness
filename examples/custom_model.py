"""Template for running your own model with streamdiff's stdio_jsonl runner.

streamdiff starts this script once and sends it frames. Replace Model with your own.
"""

import json
import os
import sys

# Replies go to the real stdout. Everything else that prints, including libraries, goes to stderr.
replies = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)


class Model:
    """Toy detector: reports the left or right half of the frame when it's bright."""

    def __init__(self):
        pass  # Load your weights here.

    def detect(self, rgb, width, height):
        # With NumPy: np.frombuffer(rgb, np.uint8).reshape(height, width, 3)
        found = []
        for name, x1, x2 in [("left", 0, width // 2), ("right", width // 2, width)]:
            total = count = 0
            for y in range(0, height, 8):
                row = rgb[(y * width + x1) * 3 : (y * width + x2) * 3]
                total += sum(row)
                count += len(row)
            if total / count > 100:
                found.append({"class_name": f"bright_{name}", "score": 0.9, "box": [x1, 0, x2, height]})
        return found


def main():
    model = Model()
    while line := sys.stdin.buffer.readline():
        frame = json.loads(line)
        rgb = sys.stdin.buffer.read(frame["bytes"])
        reply = {"frame_idx": frame["frame_idx"]}
        reply["detections"] = model.detect(rgb, frame["width"], frame["height"])
        print(json.dumps(reply), file=replies, flush=True)


if __name__ == "__main__":
    main()
