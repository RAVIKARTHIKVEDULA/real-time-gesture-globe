import cv2
import mediapipe as mp
import asyncio
import websockets
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Load model
model_path = "hand_landmarker.task"
base_options = python.BaseOptions(model_asset_path=model_path)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

connected_clients = set()
previous_zoom = 0

async def websocket_handler(websocket):
    connected_clients.add(websocket)
    try:
        await websocket.wait_closed()
    finally:
        connected_clients.remove(websocket)

async def send_zoom(value):
    if connected_clients:
        await asyncio.wait(
            [client.send(str(value)) for client in connected_clients]
        )

async def main():
    global previous_zoom
    async with websockets.serve(websocket_handler, "localhost", 8765):

        while True:
            success, frame = cap.read()
            if not success:
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            result = detector.detect(mp_image)

            if result.hand_landmarks:
              for hand_landmarks in result.hand_landmarks:

                h, w, _ = frame.shape

                thumb = hand_landmarks[4]
                index = hand_landmarks[8]

                thumb_x, thumb_y = int(thumb.x * w), int(thumb.y * h)
                index_x, index_y = int(index.x * w), int(index.y * h)

                distance = ((thumb_x - index_x)**2 + (thumb_y - index_y)**2) ** 0.5

                min_dist = 15
                max_dist = 110

                normalized = (distance - min_dist) / (max_dist - min_dist)
                normalized = max(0, min(1, normalized))

                 # --- SMOOTHING ---
                alpha = 0.2
                smoothed = previous_zoom + alpha * (normalized - previous_zoom)
                previous_zoom = smoothed

                # Normalize X position
                x_normalized = index.x  # already between 0 and 1

                if abs(smoothed - previous_zoom) > 0.01:  # Only send if there's a significant change
                 await send_zoom(f"{smoothed},{x_normalized}")


                cv2.putText(frame, f"Zoom: {round(smoothed,2)}",
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 0, 255), 2)


            cv2.imshow("Hand Tracking", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            await asyncio.sleep(0.01)

    cap.release()
    cv2.destroyAllWindows()

asyncio.run(main())
