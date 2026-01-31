import string
import time
from typing import Any, Sequence
import cv2
import mediapipe as mp
from cv2 import Mat
from mediapipe.tasks.python.components.containers import NormalizedLandmark
from numpy import ndarray, dtype

# Source of which camera to use for detection
# The argument '0' refers to the first connected camera.
# If you have multiple cameras, try '1', '2', etc.
# camera_src = "<Source>"
camera_src = 0
cap = cv2.VideoCapture(camera_src)

# Setting path to model
model_path = "hand_landmarker.task"



# Mapping for the landmark points returned by the model
landmark_map = {
    "WRIST": 0,
    "THUMB_CMC": 1,
    "THUMB_MCP": 2,
    "THUMB_IP": 3,
    "THUMB_TIP": 4,
    "INDEX_FINGER_MPC": 5,
    "INDEX_FINGER_PIP": 6,
    "INDEX_FINGER_DIP": 7,
    "INDEX_FINGER_TIP": 8,
    "MIDDLE_FINGER_MPC": 9,
    "MIDDLE_FINGER_PIP": 10,
    "MIDDLE_FINGER_DIP": 11,
    "MIDDLE_FINGER_TIP": 12,
    "RING_FINGER_MPC": 13,
    "RING_FINGER_PIP": 14,
    "RING_FINGER_DIP": 15,
    "RING_FINGER_TIP": 16,
    "PINKY_FINGER_MPC": 17,
    "PINKY_FINGER_PIP": 18,
    "PINKY_FINGER_DIP": 19,
    "PINKY_FINGER_TIP": 20
}

# An array of finger names for ease of access and iterations
finger_names = ["THUMB", "INDEX_FINGER", "MIDDLE_FINGER", "RING_FINGER", "PINKY_FINGER"]

class gesture_recongnition():
    """"
        A class used to statically recognise gestures based on the results
    """
    def __init__(self):
        pass

    def which_hand(self, hand_landmarks: list[NormalizedLandmark]) -> string:
        """A method used to determine which hand is related to the landmarks either LEFT|RIGHT"""
        if hand_landmarks:
            # Retrieve coordinates for the landmarks
            x2, y2 = hand_landmarks[17].x, hand_landmarks[17].y
            x1, y1 = hand_landmarks[1].x, hand_landmarks[1].y
            if x2 > x1:
                return "RIGHT"
        return "LEFT"

    def detect_gestures(self, frame: Mat | ndarray[Any, dtype], result: mp.tasks.vision.HandLandmarkerResult):
        """A function used to run through all gestures to be recognised."""
        self.finger_count(frame, result)

    def finger_count(self, frame: Mat | ndarray[Any, dtype], result: mp.tasks.vision.HandLandmarkerResult):
        """A function to count fingers where the finger's tip needs to be above pip
            or for thumbs to the left of the thumb's ip"""
        # Check if results are present
        if result and hasattr(result, "hand_landmarks"):
            number_of_fingers = 0
            for hand_landmarks in result.hand_landmarks:
                if hand_landmarks:
                    hand = self.which_hand(hand_landmarks)
                    for finger in finger_names:
                        # Get TIP position for the finger
                        tip_key = landmark_map[finger+"_TIP"]
                        # Get the comparator position for the finger
                        control_key = landmark_map[finger + ("_PIP" if finger != "THUMB" else "_IP")]

                        # Retrieve coordinates for the landmarks
                        x2, y2 = hand_landmarks[tip_key].x, hand_landmarks[tip_key].y
                        x1, y1 = hand_landmarks[control_key].x, hand_landmarks[control_key].y

                        # Compare and add to number_of_fingers if the finger's tip is above its pip or
                        # for thumb's tip to be left of its ip
                        if finger != "THUMB":
                            if y2 <= y1:
                                number_of_fingers += 1
                        else:
                            if hand == "RIGHT" and x2 < x1:
                                number_of_fingers += 1
                            elif hand == "LEFT" and x2 > x1:
                                number_of_fingers += 1


            # Display of the number of fingers on the screen
            cv2.rectangle(frame, (25, 150), (100, 400), (0, 255, 0) , cv2.FILLED)
            cv2.putText(frame, f'{number_of_fingers}', (35, 300), cv2.FONT_HERSHEY_PLAIN,
                        6, (255, 0, 0) , 2)


class landmarker_and_result():
    """
        A class to set up detection model for landmark detections on palms as well as predict the results.
    """

    # 0: WRIST, 1: THUMB_CMC, 5: INDEX_FINGER_MCP, 9: MIDDLE_FINGER_MCP, 13: RING_FINGER_MCP, 17: PINKY_MCP
    HAND_CONNECTIONS = frozenset([
        (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
        (0, 5), (5, 6), (6, 7), (7, 8),  # Index finger
        (5, 9), (9, 10), (10, 11), (11, 12),  # Middle finger
        (9, 13), (13, 14), (14, 15), (15, 16),  # Ring finger
        (13, 17), (17, 18), (18, 19), (19, 20),  # Pinky finger
        (0, 17)  # Palm base connection
    ])

    def __init__(self):
        self.result = mp.tasks.vision.HandLandmarkerResult
        self.landmarker = mp.tasks.vision.HandLandmarker
        self.create_landmarker()

    def create_landmarker(self):
        """A function used to set up the initial model."""
        # callback function
        def update_result(result: mp.tasks.vision.HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
            self.result = result

        # HandLandmarkerOptions (details here: https://developers.google.com/mediapipe/solutions/vision/hand_landmarker/python#live-stream)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),  # path to model
            running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,  # running on a live stream
            num_hands=2,  # track both hands
            min_hand_detection_confidence=0.3,  # lower than value to get predictions more often
            min_hand_presence_confidence=0.3,  # lower than value to get predictions more often
            min_tracking_confidence=0.3,  # lower than value to get predictions more often
            result_callback=update_result)

        # initialize landmarker
        self.landmarker = self.landmarker.create_from_options(options)

    def detect_async(self, frame: Mat | ndarray[Any, dtype]):
        """A function to asynchronously run model detection"""

        # convert np frame to mp image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        # detect landmarks
        self.landmarker.detect_async(image=mp_image, timestamp_ms=int(time.time() * 1000))

    def draw_landmarks(self, frame: Mat | ndarray[Any, dtype], connections: frozenset[tuple[int, int]]=HAND_CONNECTIONS,
                       color: Sequence[float] | float=(0, 255, 0), thickness:int=2):
        """A function to draw landmarks on the frame provided as well as connect the landmarks based on the connection
            parameter"""
        # Check if results are present
        if self.result and hasattr(self.result, "hand_landmarks"):
            for hand_landmarks in self.result.hand_landmarks:
                if hand_landmarks:
                    # Convert normalized landmarks to image coordinates
                    landmark_coords = []
                    for landmark in hand_landmarks:
                        # Coordinates are normalized (0 to 1), convert to pixel values
                        x = int(landmark.x * frame.shape[1])
                        y = int(landmark.y * frame.shape[0])
                        landmark_coords.append((x, y))
                        # Draw a circle for each landmark point
                        cv2.circle(frame, (x, y), 5, color, thickness)  # Green circle

                    # Draw lines for connections
                    for connection in connections:
                        p1_idx, p2_idx = connection
                        if 0 <= p1_idx < len(landmark_coords) and 0 <= p2_idx < len(landmark_coords):
                            cv2.line(frame, landmark_coords[p1_idx], landmark_coords[p2_idx], color, thickness)

    def close(self):
        # close landmarker
        self.landmarker.close()



def process_video():
    """A function to process the web camera and produce results to the screen."""

    # Initial Setup
    hand_landmarker = landmarker_and_result()
    gesture_rec = gesture_recongnition()

    # Return if camera is not open
    if not cap.isOpened():
        print("Error: Could not open video stream.")
        return

    # While camera is open run detection per frame and records result.
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            break

        # Perform detections
        hand_landmarker.detect_async(frame)
        hand_landmarker.draw_landmarks(frame, color=(0, 255, 0), thickness=2)
        gesture_rec.detect_gestures(frame, hand_landmarker.result)

        # Display the frame
        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (640, 480))
        cv2.imshow('MediaPipe Palm Detection', frame)

        # Break loop with 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release resources after finishing.
    hand_landmarker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    process_video()