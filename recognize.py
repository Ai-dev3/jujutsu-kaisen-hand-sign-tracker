from find_camera import CAMERA_INDEX, image_files
from camera_basics import csv_header, expected_hand_count, pose_row, palm_length
import cv2
import time
from pathlib import Path

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import joblib

import numpy as np
from PIL import Image, ImageSequence


MAX_DIST = 1.0
EXTRA_CUTOFF = 1.4

playing_label = None
play_until = 0.0

#finding the model
model_path = (Path(__file__).resolve().parent/ "Models" / "hand_landmarker.task")
#how to run the model
options = vision.HandLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=str(model_path)),
    running_mode=vision.RunningMode.VIDEO,num_hands=2
)

landmarker = vision.HandLandmarker.create_from_options(options)
last_timestamp = -1



root = Path(__file__).resolve().parent
classifier = joblib.load(root / "Models" / "sign_classifier.joblib")
if classifier.n_features_in_ != len(csv_header) - 1:
    raise SystemExit("Collect the new wrist-distance samples and run python train.py first.")

animations = {}
pictures = {}
#loading pictures / GIFS
for label, filename in image_files.items():
    path = root / "images" / filename
    picture = cv2.imread(str(path))
    if picture is None:
        raise FileNotFoundError(f"Couldn't read this picture: {path}")
    pictures[label] = picture

    if path.suffix.lower() == ".gif":
        frames =[]
        end_times = []
        total = 0.0

        with Image.open(path) as gif:
            for gif_frame in ImageSequence.Iterator(gif):
                rgb = np.array(gif_frame.convert("RGB"))
                frames.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

                duration_ms = gif_frame.info.get("duration") or 100
                total += duration_ms / 1000
                end_times.append(total)

            animations[label] = (frames, end_times)
            print(f"{label}: {len(frames)} frames, {total:.2f}s")







camera = cv2.VideoCapture(CAMERA_INDEX) #stores camera connect. 0 is usually default. My webcam unfortunately does not work




print(camera.isOpened()) #returns True if camera opened false otherwise
while True:
    success, frame = camera.read() #(bool, captured image)

    if not success:
        print("Could not capture frame.")
        break
    frame = cv2.flip(frame, 1)

    height, width = frame.shape[:2]
    box_w = width * 2 // 3
    box_h = height // 2
    left = (width - box_w) //2
    top = (height - box_h) // 2
    #convert Open CV's BGR colors into RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    #VIDEO mode needs increasing timestamps in milliseconds.
    timestamp_ms = max(last_timestamp + 1,time.monotonic_ns() // 1_000_000)  
    last_timestamp = timestamp_ms
    result = landmarker.detect_for_video(mp_image, timestamp_ms)

    for hand in result.hand_landmarks:
        points = []
        #connvert the landmarks into pixel coordinates
        for landmark in hand:
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            points.append((x,y))
        #draws the lines(connection) between the joints
        for connection in vision.HandLandmarksConnections.HAND_CONNECTIONS:
            start = points[connection.start]
            end = points[connection.end]

            cv2.line(frame, start, end, (0, 255,0),2)

        for index, position in enumerate(points):
            color = (0, 255, 255)

            if index == 4:
                color = (0, 0, 255)  # Highlight the thumb tip.

            cv2.circle(frame, position, 5, color, -1)

            cv2.putText(
            frame, str(index), position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4, (255, 255, 255), 1, cv2.LINE_AA
        )
        thumb_tip = hand[4]

        thumb_x = int(thumb_tip.x * width)
        thumb_y = int(thumb_tip.y * height)




    now = time.monotonic()
    if playing_label is not None and now >= play_until:
        playing_label = None

    # Build exactly the same measurements used in the saved samples.
    hands = result.hand_landmarks
    row = pose_row(hands)
    predicted_label = None
    if row is not None and playing_label is None:
        # IF I need this part of the code again to make it look nicer. Make an empty debug string each frame, make a check if one hand is on screen and then append that string to overlay.
        # if len(hands) == 1:
        #     palm_scale = palm_length(hands[0])
        #   largest_feature = max(abs(value)  for value in row)
        candidate = classifier.predict([row])[0]
        distances, _ = classifier.kneighbors([row], n_neighbors=3)
        third_dist = distances[0][-1]
        agreement = classifier.predict_proba([row])[0].max()
        hand_count_ok = len(hands) == expected_hand_count(candidate)
        cutoff = MAX_DIST
        if candidate in ("Malevolent Shrine", "black flash"):
            cutoff = EXTRA_CUTOFF
        
        if (candidate in pictures and hand_count_ok
                and agreement == 1.0 and third_dist <= cutoff):
            predicted_label = candidate

        cv2.putText(
            frame, f"{candidate} | KNN: {third_dist:.3f} | Wrist gap: {row[-1]:.2f} | Agreement: {agreement:.4f} | Hands: {hand_count_ok}",
            (10, height - 15), cv2.FONT_HERSHEY_SIMPLEX,
            0.45, (255, 255, 255), 1, cv2.LINE_AA,
        )


    #GIF Playing
    if playing_label is None and predicted_label in animations:
        playing_label = predicted_label
        play_started = now
        _, end_times = animations[playing_label]
        play_until = play_started +  max(2.0, end_times[-1])
    display_label = playing_label or predicted_label
    
    # 3. Use the predicted label to choose and draw its picture.
    if display_label is not None:
        picture = pictures[display_label]
        if playing_label is not None:
            frames, end_times = animations[playing_label]
            elapsed = now - play_started

            for index, end_time in enumerate(end_times):
                if elapsed < end_time:
                    picture = frames[index]
                    break
        pic_h, pic_w = picture.shape[:2]

        scale = max(box_w / pic_w, box_h / pic_h)
        
        w = max(box_w, int(pic_w * scale))
        h = max(box_h, int(pic_h * scale))
    # Making the gif fit inside the square
        resized = cv2.resize(picture, (w,h))

        crop_x = (w - box_w) //2
        crop_y = (h - box_h) //2
        cropped = resized[crop_y:crop_y + box_h, crop_x:crop_x + box_w]
        frame[top:top + box_h, left:left + box_w] = cropped

    status = display_label if display_label is not None else "Make a hand sign"
    cv2.putText(frame, status, (left, top - 8), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 255), 2, cv2.LINE_AA)
    

    cv2.rectangle(frame, (left,top), (left+box_w, top+box_h),(0,255,0), 2)
    cv2.imshow("My camera", frame)
    if cv2.waitKey(1) == ord("q"):
        break





camera.release() #closes connects and frees webcam
landmarker.close()
cv2.destroyAllWindows() #closes window