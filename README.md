# Hand-Gesture-Mouse
A real-time computer vision virtual mouse that translates hand movements into cursor motion and finger pinches into left/right clicks using MediaPipe, OpenCV, and PyAutoGUI.


##  How It Works (The Gestures)

The system captures your camera feed, maps your hand joints, and checks the distance between your fingertips to trigger actions:

*   **Move the Cursor:** Simply move your hand around the frame. The cursor mirrors your hand coordinates.
*   **Left Click:** Pinch your **Index Finger** and **Thumb** together. 
*   **Right Click:** Pinch your **Pinky Finger** and **Thumb** together.

---

##  The Tech Stack Under the Hood

*   **MediaPipe (Hand Landmarker):** The heavy lifter here. It tracks 21 distinct 3D points on the hand in real-time, giving us the exact coordinates of the fingertips.
*   **OpenCV (`cv2`):** Handles opening the webcam, capturing frames smoothly, and processing the video feed.
*   **PyAutoGUI:** Translates the hand math into actual OS-level mouse movements and button clicks.
*   **NumPy:** Used for quick array manipulation and math calculations to map camera coordinates cleanly to screen resolution.

---

##  File Layout

The repository is kept lightweight and modular:

```text
gesture/
├── requirements.txt         # The Python package dependencies
├── main.py                  # The core execution loop and gesture logic
├── util.py                  # Helper functions and clean geometric calculations
└── hand_landmarker.task     # The pre-trained MediaPipe model binary


