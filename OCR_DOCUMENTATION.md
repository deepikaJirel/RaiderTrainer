RaiderTrainer – OCR Weight Scanner

Overview

The OCR weight scanner allows users to detect dumbbell weights using a webcam instead of manually entering the weight.

Technologies Used

Python – Application logic.

OpenCV – Camera access and image preprocessing.

EasyOCR – Text recognition from images.

CustomTkinter – Graphical user interface.

Regular expressions – Weight extraction and validation.

Unittest – Automated testing.

Scanner Workflow

Detect available cameras.

Open the selected camera.

Capture an image of the dumbbell label.

Preprocess the image to improve readability.

Recognize text using EasyOCR.

Extract and validate the weight and unit.

Display the detected weight in the application.

Image Preprocessing

The scanner uses image resizing, grayscale conversion, contrast enhancement, sharpening, and adaptive thresholding to improve text readability.

Weight Validation

The scanner supports pounds, kilograms, decimal values, and number-only labels with a selected default unit.

Invalid inputs, negative weights, empty strings, and values outside the supported range are rejected by the weight extraction function.

Error Handling

Camera availability checks and OCR exception handling help prevent unexpected application crashes.

Automated Testing

Unit tests cover valid weights, invalid inputs, decimal values, default units, and weight range validation.

Limitations

OCR accuracy depends on lighting, camera quality, image clarity, and label positioning. Users should verify the detected weight before starting a workout.