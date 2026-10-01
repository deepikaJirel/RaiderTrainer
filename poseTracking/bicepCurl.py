import cv2
import math
import time
from ultralytics import YOLO


def calculateAngle(point1, point2, point3):

    x1, y1 = point1
    x2, y2 = point2
    x3, y3 = point3

    angle = math.degrees(
        math.atan2(y3 - y2, x3 - x2)
        - math.atan2(y1 - y2, x1 - x2)
    )

    angle = abs(angle)

    if angle > 180:
        angle = 360 - angle

    return angle


model = YOLO("yolov8n-pose.pt")



inputCamera = cv2.VideoCapture(0)


totalSets = 3
repsPerSet = 10
restTime = 30

currentSet = 1
repCount = 0

correctReps = 0
intermediateReps = 0
wrongReps = 0

armState = "down"

lowestLeftAngle = 180
lowestRightAngle = 180

leftStarted = False
rightStarted = False


startTime = time.time()
trackingStarted = False



resting = False
restStartTime = 0


while inputCamera.isOpened():

    success, frame = inputCamera.read()

    if not success:
        print("ERROR: Empty frame.")
        break


    poseResults = model(frame, stream=True)


    
    for r in poseResults:

        annotatedFrame = r.plot()

        keypoints = r.keypoints.xy[0]


        leftShoulder = keypoints[5]
        leftElbow = keypoints[7]
        leftWrist = keypoints[9]


        rightShoulder = keypoints[6]
        rightElbow = keypoints[8]
        rightWrist = keypoints[10]


        leftAngle = calculateAngle(
            leftShoulder,
            leftElbow,
            leftWrist
        )

        rightAngle = calculateAngle(
            rightShoulder,
            rightElbow,
            rightWrist
        )


        
        if not trackingStarted:

            elapsedTime = time.time() - startTime
            remainingTime = 5 - elapsedTime

            if remainingTime <= 0:

                trackingStarted = True

            else:

                cv2.putText(
                    annotatedFrame,
                    "GET READY",
                    (220, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.5,
                    (0, 255, 255),
                    3
                )

                cv2.putText(
                    annotatedFrame,
                    str(math.ceil(remainingTime)),
                    (300, 180),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    2,
                    (0, 255, 255),
                    4
                )

                cv2.imshow(
                    "Bicep Curl Tracking",
                    annotatedFrame
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

                continue


        if resting:

            elapsedRest = time.time() - restStartTime
            remainingRest = restTime - elapsedRest

            if remainingRest <= 0:

                resting = False

                currentSet += 1
                repCount = 0

                correctReps = 0
                intermediateReps = 0
                wrongReps = 0

                armState = "down"

                lowestLeftAngle = 180
                lowestRightAngle = 180

                leftStarted = False
                rightStarted = False

            else:

                cv2.putText(
                    annotatedFrame,
                    "REST",
                    (250, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.5,
                    (0, 255, 255),
                    3
                )

                cv2.putText(
                    annotatedFrame,
                    "Time: " + str(math.ceil(remainingRest)),
                    (220, 160),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 255, 255),
                    3
                )

                cv2.putText(
                    annotatedFrame,
                    "Set: " + str(currentSet) + "/" + str(totalSets),
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    annotatedFrame,
                    "Correct: " + str(correctReps),
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    annotatedFrame,
                    "Intermediate: " + str(intermediateReps),
                    (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    annotatedFrame,
                    "Wrong: " + str(wrongReps),
                    (20, 145),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                cv2.imshow(
                    "Bicep Curl Tracking",
                    annotatedFrame
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

                continue


        if armState == "down":

            if leftAngle < 140 and rightAngle < 140:

                armState = "up"

                lowestLeftAngle = leftAngle
                lowestRightAngle = rightAngle

                leftStarted = True
                rightStarted = True

        elif armState == "up":

            if leftAngle < lowestLeftAngle:
                lowestLeftAngle = leftAngle

            if rightAngle < lowestRightAngle:
                lowestRightAngle = rightAngle


            if leftAngle > 150 and rightAngle > 150:

                
                if (
                    lowestLeftAngle <= 30
                    and
                    lowestRightAngle <= 30
                ):

                    quality = "CORRECT"
                    correctReps += 1

                elif (
                    lowestLeftAngle <= 50
                    and
                    lowestRightAngle <= 50
                ):

                    quality = "INTERMEDIATE"
                    intermediateReps += 1

                else:

                    quality = "WRONG"
                    wrongReps += 1


                repCount += 1

                print("--------------------------------")
                print("Set:", currentSet)
                print("Rep:", repCount)

                print(
                    "Left lowest angle:",
                    round(lowestLeftAngle, 1)
                )

                print(
                    "Right lowest angle:",
                    round(lowestRightAngle, 1)
                )

                print("Result:", quality)


                armState = "down"

                lowestLeftAngle = 180
                lowestRightAngle = 180

                leftStarted = False
                rightStarted = False


                
                if repCount >= repsPerSet:

                    print("--------------------------------")
                    print("SET FINISHED")
                    print("Set:", currentSet)

                    print(
                        "Correct:",
                        correctReps
                    )

                    print(
                        "Intermediate:",
                        intermediateReps
                    )

                    print(
                        "Wrong:",
                        wrongReps
                    )

                    if currentSet >= totalSets:

                        print("--------------------------------")
                        print("WORKOUT COMPLETE")
                        print("Total sets:", totalSets)

                        break

                    # Start rest
                    resting = True
                    restStartTime = time.time()



        cv2.putText(
            annotatedFrame,
            "Set: " + str(currentSet) + "/" + str(totalSets),
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.putText(
            annotatedFrame,
            "Rep: " + str(repCount) + "/" + str(repsPerSet),
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.putText(
            annotatedFrame,
            "Left Angle: " + str(round(leftAngle)),
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            annotatedFrame,
            "Right Angle: " + str(round(rightAngle)),
            (20, 145),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            annotatedFrame,
            "Correct: " + str(correctReps),
            (20, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            annotatedFrame,
            "Intermediate: " + str(intermediateReps),
            (20, 215),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            annotatedFrame,
            "Wrong: " + str(wrongReps),
            (20, 250),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )


    
    cv2.imshow(
        "Bicep Curl Tracking",
        annotatedFrame
    )



    if cv2.waitKey(1) & 0xFF == ord("q"):
        break



inputCamera.release()
cv2.destroyAllWindows()
