# My webcam is broken(camera 0), so this is to test what camera number I'm using.
# I'm also gonna use this to store global variables to save time
# AUTHOR: AIDEN ZHU
import cv2
CAMERA_INDEX = 0

labels = {
    1 : "Infinite Void",
    2 : "Malevolent Shrine",
    3 : "black flash",
    4 : "pure love",
    5 : "Toad"
}
image_files = {
    "Infinite Void": "Gojo_Domain.gif",
    "Malevolent Shrine": "Sukuna_Domain.gif",
    "black flash": "black_flash.gif",
    "pure love": "pure_love.gif",
    "Toad" : "Toad.gif",
    #"Fuga" : "fuga.gif" #track multiple motions
}
# Both the collector and recognizer use the same hand-count rules.
TWO_HAND_SIGNS = {"Malevolent Shrine", "Toad"}

def main():

    camera_working = []

    for i in range(5):
        camera = cv2.VideoCapture(i)
        success, frame = camera.read()

        if success:
            camera_working.append(i)

        camera.release()

    print(f"working cameras:  {camera_working}")

if __name__ == "__main__":
    main()