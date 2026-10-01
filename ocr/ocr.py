import cv2
import easyocr
import re


# Initialize webcam
cameraFeed = cv2.VideoCapture(0)


# Initialize EasyOCR
reader = easyocr.Reader(['en'])


# Extract weight from OCR text
def extractWeight(text):

    text = text.strip()

    match = re.fullmatch(
        r"(\d+)\s*(LB|LBS)",
        text,
        re.IGNORECASE
    )

    if match:

        weight = int(match.group(1))

        return weight

    return None


while cameraFeed.isOpened():

    cameraStatus, cameraFrame = cameraFeed.read()

    if not cameraStatus:

        print("Could not get camera frame")
        break


    # Show webcam
    cv2.imshow(
        "Webcam",
        cameraFrame
    )


    # Get keyboard input
    key = cv2.waitKey(1) & 0xFF


    # Press S to scan
    if key == ord("s"):

        print("Scanning...")

        textResults = reader.readtext(
            cameraFrame
        )


        if len(textResults) == 0:

            print("No text detected")

        else:

            foundWeight = False

            for detection in textResults:

                detectedText = detection[1]
                confidence = detection[2]

                print(
                    "Text:",
                    detectedText
                )

                print(
                    "Confidence:",
                    confidence
                )


                weight = extractWeight(
                    detectedText
                )


                if weight is not None:

                    print("-------------------------")
                    print(
                        "VALID WEIGHT:",
                        weight,
                        "lb"
                    )
                    print("-------------------------")

                    foundWeight = True

                    # Close camera
                    break


            if foundWeight:

                break

            else:

                print("No valid weight found.")


    # Press Q to quit
    elif key == ord("q"):

        print("Closing camera...")
        break


cameraFeed.release()
cv2.destroyAllWindows()