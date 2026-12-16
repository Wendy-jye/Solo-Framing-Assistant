# Solo Framing Assistant

**English** · [简体中文](README_CN.md)

**Undergraduate capstone · December 2025 – June 2026**

Completed in **June 2026**. The original notebook was prepared for GitHub in December 2026. Repository dates reflect archival work and publication.

How can a solo creator switch from a centered shot to a shot with room for captions without walking back to the camera? This Python prototype reads hand gestures and shows three virtual lights on a mirrored webcam preview.

| To frame the shot | What to do |
| --- | --- |
| Center | Start here, or hold an OK sign to return. Green lights indicate center mode. |
| Left or right third | From center mode, point toward the desired side. Yellow lights indicate thirds mode. Return with OK before switching sides. |
| Check framing | Three red lights warn that the face or shoulders may be out of frame. |

## Run locally

Use a desktop with a webcam and a graphical display. The original environment used Python 3.9.25. In an isolated environment with Python 3.9, run from the repository root:

```sh
python -m pip install -r requirements.txt
python src/framing_assistant.py
```

The program tries camera indices 1–4 before 0. Focus the preview and press lowercase **q** to exit and print detection counts.

## How it works

```mermaid
flowchart LR
    A[Mirrored frame] --> B[Hand landmarks]
    A --> C[Pose landmarks]
    B --> D[OK counter and pointing onset]
    D --> E[Framing mode]
    C --> F[Position and edge checks]
    E --> G[Virtual lights]
    F --> G
```

MediaPipe supplies landmarks. The program accumulates OK detections across frames to filter brief movements. Pointing takes effect on a new detection, so the user can lower their hand and move. OpenCV draws the feedback. Physical LEDs and Raspberry Pi deployment remained future work.

## What worked and where it struggled

In normal indoor light at 0.5–1.0 m, the prototype recognized **67 of 70 gestures (95.7%)**. At 1.5 m this fell to **45 of 60 (75%)**. A creator should test the camera at the intended shooting distance before relying on the cues.

These figures come from the original thesis. [Test conditions, counts and limitations](docs/evaluation.md) · [Cleaned notebook](notebooks/prototype.ipynb) · [Python source](src/framing_assistant.py)

The original code comments and console messages are in Chinese. Run `python -m unittest discover -s tests` for checks that do not open a camera.
