import cv2
import base64
import socketio

SERVER_URL = "http://localhost:8000"  # Socket.IO server endpoint

# Create socket.io client
sio = socketio.Client()

@sio.event
def connect():
    print("[INFO] Connected to server")

@sio.event
def disconnect():
    print("[INFO] Disconnected from server")

# Receive "ready" message from server
@sio.on("status")
def on_status(data):
    print("[SERVER]", data)

# Receive prediction results
@sio.on("prediction")
def on_prediction(data):
    label = data["label"]
    score = data["score"]

    if label == "none":
        print("Detected: none")
    else:
        print(f"Detected: {label} ({score*100:.2f}%)")


def main():
    # Connect to Socket.IO server
    sio.connect(SERVER_URL)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FPS, 25)  # match original script

    print("Streaming webcam frames... Press Q to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Camera read failed")
            break

        # Encode frame → JPEG → Base64
        ok, buf = cv2.imencode(".jpg", frame)
        if not ok:
            continue

        frame_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

        # Send to server
        sio.emit("frame", {"image": frame_b64})

        # Display webcam feed locally
        cv2.imshow("Client Camera Feed (Press Q to exit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    sio.disconnect()


if __name__ == "__main__":
    main()
