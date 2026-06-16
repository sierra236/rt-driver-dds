import cv2


def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("cannot open webcam. please check your camera connection.")
        return

    print("webcam opened successfully. press 'q' to quit.")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("failed to read frame from webcam.")
            break

        frame = cv2.flip(frame, 1)
        cv2.imshow("Camera Test - Press 'q' to Quit", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("exiting...")
            break

    cap.release()
    cv2.destroyAllWindows()
    print("camera released. windows closed.")


if __name__ == "__main__":
    main()
