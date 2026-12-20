import cv2
import time
from pathlib import Path

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import csv
import math
from find_camera import CAMERA_INDEX, labels, TWO_HAND_SIGNS

feature_names = [
    f"hand{hand_num}_point{point_num}_{axis}"
    for hand_num in (1,2)
    for point_num in range(21)
    for axis in ("x","y","z")
    
]
csv_header = (
    ["label", "hand1_present"]
    + feature_names[:63]
    + ["hand2_present"]
    + feature_names[63:]
    + ["wrist_distance"]
)



def expected_hand_count(label):
    return 2 if label in TWO_HAND_SIGNS else 1


def palm_length(hand):
    wrist, middle_base = hand[0], hand[9]
    return math.hypot(middle_base.x - wrist.x, middle_base.y - wrist.y)


def wrist_distance(hands):
    if len(hands) != 2:
        return 0.0

    # Measure between the two original wrists before centering each hand.
    first, second = hands[0][0], hands[1][0]
    gap = math.hypot(second.x - first.x, second.y - first.y)
    average_palm = (palm_length(hands[0]) + palm_length(hands[1])) / 2
    return gap / max(average_palm, 0.00001)


def pose_row(hands):
    if len(hands) not in (1, 2):
        return None

    # Keep the same screen-left to screen-right feature order.
    ordered = sorted(hands, key=lambda hand: sum(p.x for p in hand) / len(hand))
    row = []
    for hand in ordered:
        wrist = hand[0]
        scale = palm_length(hand)
        if scale < 0.00001:
            return None
        row.append(1)
        for point in hand:
            row.extend([
                (point.x - wrist.x) / scale,
                (point.y - wrist.y) / scale,
                (point.z - wrist.z) / scale,
            ])

    if len(ordered) == 1:
        row.extend([0] + [0.0] * 63)

    # Both training and live prediction get this as the final input.
    row.append(wrist_distance(ordered))
    return row


def main():
    #finding the model
    model_path = (Path(__file__).resolve().parent/ "Models" / "hand_landmarker.task")
    #how to run the model
    options = vision.HandLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,num_hands=2
    )

    landmarker = vision.HandLandmarker.create_from_options(options)
    last_timestamp = -1


    data_folder = Path(__file__).resolve().parent / "data"
    data_folder.mkdir(exist_ok=True)
    csv_path = data_folder / "sample.csv"


    if not csv_path.exists() or csv_path.stat().st_size == 0:
        with csv_path.open("w", newline="") as file:
            csv.writer(file).writerow(csv_header)
    else:
        with csv_path.open(newline="") as file:
            if next(csv.reader(file), None) != csv_header:
                raise SystemExit("sample.csv has an incompatible feature header.")
    current_label = None

    camera = cv2.VideoCapture(CAMERA_INDEX) #stores camera connect. 0 is usually default. My webcam unfortunately does not work



    capture_deadline = None
    capture_label = None
    print(camera.isOpened()) #returns True if camera opened false otherwise
    while True:
        success, frame = camera.read() #(bool, captured image)

        if not success:
            print("Could not capture frame.")
            break
        frame = cv2.flip(frame, 1)

        height, width = frame.shape[:2]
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


        left = width//4
        right = width *3 // 4
        top = height // 6
        bottom = height *5//6

        cv2.rectangle(frame, (left, top), (right, bottom), (0,0,255),3)  #creates a red border (point1, point 2, color, thickness)
        cv2.circle(frame, (width//2, height//2), 5, (0, 255, 0), -1) #tiny circle
        cv2.putText(
        frame,
        f"Hands: {len(result.hand_landmarks)} | "
        f"Label: {current_label or 'press 1-5'} | S: save now | T: timer"
        "    S: save, Q: quit",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )
        if capture_deadline is not None:
            seconds_left = max(0, capture_deadline - time.monotonic())
            cv2.putText(
            frame,
            f"Saving {capture_label} in {seconds_left:.1f}s",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )
     #creates a green border (point1, point 2, color, thickness)
        cv2.imshow("My camera", frame)
        key = cv2.waitKey(1)

        # Number keys select the sign label.
        if key in range(ord("1"), ord("9") + 1) and int(chr(key)) in labels:
            current_label = labels[int(chr(key))]
            print(f"Selected: {current_label}")

        # S saves the current pose immediately.
        if key in (ord("s"), ord("S")) and current_label:
            label_to_save = current_label
            save_now = True

        # T starts a 3-second timer.
        elif key in (ord("t"), ord("T")) and current_label and capture_deadline is None:
            capture_label = current_label
            capture_deadline = time.monotonic() + 3
            print(f"Timer started for {capture_label}")
            save_now = False
        else:
            save_now = False

        # When the timer reaches zero, save the pose using the label captured when T was pressed.
        if capture_deadline is not None and time.monotonic() >= capture_deadline:
            label_to_save = capture_label
            save_now = True
            capture_deadline = None
            capture_label = None

        if save_now:
            hands = result.hand_landmarks
            expected = expected_hand_count(label_to_save)
            if len(hands) != expected:
                print(f"Not saved: {label_to_save} needs {expected} visible hand(s).")
            else:
                row = pose_row(hands)
                if row is None:
                    print("Not saved: couldn't measure this pose. Try again.")
                else:
                    with csv_path.open("a", newline="") as file:
                        csv.writer(file).writerow([label_to_save, *row])
                    print(f"Saved {label_to_save} to {csv_path}")

        if key == ord("q"):
            break





    camera.release() #closes connects and frees webcam
    landmarker.close()
    cv2.destroyAllWindows() #closes window


if __name__ == "__main__":
    main()
