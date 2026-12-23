# Hand Sign Tracker

A Windows webcam app that recognizes five static hand poses inspired by *Jujutsu Kaisen* and plays a matching GIF. I built the data collector, trained a 3-nearest-neighbors classifier on 158 labeled poses, and connected the model to a live OpenCV preview.

## Watch the demo

[![A hand sign on the left triggers its matching animation on the right](docs/jjk-hand-tracker-preview.gif)](docs/jjk-hand-tracker-demo.mp4?raw=true)

[Watch the full demo (39 seconds, MP4)](docs/jjk-hand-tracker-demo.mp4?raw=true)

## Run the demo

Clone the repository and open PowerShell in the project folder. The bundled classifier, MediaPipe model, and GIFs let you try the demo right away.

```powershell
git clone https://github.com/Ai-dev3/Computer-Vision.git
cd Computer-Vision
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe recognize.py
```

The project was developed with Python 3.12 on Windows. `requirements.txt` pins the direct dependencies, including the scikit-learn version used to verify the bundled model. Focus the preview window and press lowercase **q** to quit.

If the wrong camera opens, run `.\.venv\Scripts\python.exe find_camera.py` and set `CAMERA_INDEX` in [find_camera.py](find_camera.py) to a working index. The scanner reports devices that return frames. If Windows cannot see the built-in webcam, check Windows Camera or Device Manager first.

## Supported poses

![Wrist-centered landmarks for the five supported poses](docs/pose-preview.png)

| Sign | Visible hands | Collection key |
| --- | ---: | --- |
| Infinite Void | 1 | `1` |
| Malevolent Shrine | 2 | `2` |
| Black Flash (closed fist) | 1 | `3` |
| Pure Love | 1 | `4` |
| Toad | 2 | `5` |

## How it works

1. **Track.** MediaPipe estimates 21 landmarks per visible hand. OpenCV draws the skeleton and shows the webcam preview.
2. **Measure.** Collection and recognition share the same feature function. It centers each hand at the wrist and scales its coordinates by palm length. Hands are ordered by screen position, and the input has 129 values, including hand presence flags and a wrist gap for two-hand poses.
3. **Classify and reject.** A prediction needs the expected hand count, unanimous agreement from three neighbors, and a third-neighbor distance within the cutoff. Malevolent Shrine and Black Flash use a separate, more permissive cutoff.
4. **Play.** Pillow decodes GIF frames and their durations. The accepted sign plays in a centered rectangle with its label above it. The webcam preview stays responsive while classification pauses for at least two seconds or the GIF’s full duration, whichever is longer.

| File | Role |
| --- | --- |
| [camera_basics.py](camera_basics.py) | Collect labeled poses and build the shared feature row |
| [train.py](train.py) | Evaluate, train, and save the KNN classifier |
| [recognize.py](recognize.py) | Classify live poses and display GIF overlays |
| [find_camera.py](find_camera.py) | Probe camera indices and store shared camera and gesture settings |

## Collect data and retrain

```powershell
.\.venv\Scripts\python.exe camera_basics.py
.\.venv\Scripts\python.exe train.py
```

In the collector, press **1–5** to select a label. Press **S** to save immediately or **T** to capture after a three-second countdown. The collector saves labels and landmark measurements to `data/sample.csv`. It requires the expected number of visible hands for each sign. Press lowercase **q** to quit before training.

Training validates the 130-column CSV, including the label, and requires at least four valid examples per sign. It prints a confusion matrix from a stratified 75/25 split, then refits on all valid samples and replaces `Models/sign_classifier.joblib`.

## Run the tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

These checks run without a webcam. They cover pose feature layout, wrist spacing, and compatibility between the dataset and bundled model. GitHub Actions runs the same checks on Windows for pushes and pull requests.

## Evaluation and limitations

On the included 158-sample dataset, the training script classified **40 of 40 held-out samples correctly** on its random split. This measures classification within the collected dataset. A separate recording session or an unseen person would provide a stronger test of live performance.

Camera viewpoint, hand rotation, and overlapping fingers can change the tracked landmarks. The model covers the five listed static poses, and unfamiliar poses can still pass the live checks. The split score measures label predictions before the live acceptance checks.

The hand tracker is Google’s [MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker).

The GIFs were sourced from [Tenor](https://tenor.com/) and feature footage from the *Jujutsu Kaisen* anime, animated by MAPPA. I do not own the footage. See [asset credits](ASSET_CREDITS.md) for details.
