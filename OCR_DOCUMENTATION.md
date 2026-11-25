# RaiderTrainer – OCR Technical Documentation

## 1. Project Overview

The OCR weight scanner is a feature of RaiderTrainer that
allows users to recognize dumbbell weight labels using
a webcam instead of manually entering weights.

OCR stands for Optical Character Recognition.

## 2. Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Application development and logic |
| EasyOCR | Text and number recognition |
| OpenCV | Camera access and image processing |
| CustomTkinter | Graphical user interface |
| Regular Expressions | Weight extraction and validation |
| unittest | Automated software testing |
| Git and GitHub | Version control and collaboration |

## 3. System Workflow

1. Detect available camera devices.
2. Initialize the selected camera.
3. Capture an image of the dumbbell label.
4. Preprocess the captured image.
5. Recognize text using EasyOCR.
6. Extract the numerical weight and measurement unit.
7. Validate the extracted information.
8. Display the detected weight in the user interface.

## 4. Core Functions

| Function | Responsibility |
|----------|----------------|
| `detect_available_cameras()` | Identifies available cameras |
| `_open_camera_capture()` | Opens the selected camera |
| `scanWeight()` | Initializes the scanner interface |
| `preprocess_for_ocr()` | Enhances image readability |
| `read_weight_from_image()` | Performs OCR recognition |
| `extract_weight()` | Extracts and validates weights |
| `capture_and_scan_weight()` | Captures and scans an image |
| `update_scanner_feed()` | Updates the camera preview |
| `close_scanner()` | Closes the scanner |

## 5. Image Preprocessing

Image preprocessing helps improve OCR recognition.

| Technique | Purpose |
|-----------|---------|
| Image Upscaling | Enlarges small text |
| Grayscale Conversion | Removes unnecessary color information |
| CLAHE | Improves local image contrast |
| Gaussian Blur | Supports image sharpening |
| Image Sharpening | Improves text edge clarity |
| Adaptive Thresholding | Separates text from the background |

## 6. Weight Input Validation

The extraction function supports pounds, kilograms,
decimal values, and number-only weight labels.

| Input | Expected Output |
|-------|-----------------|
| 5 LB | 5 lb |
| 10 KG | 10 kg |
| 12.5 LB | 12.5 lb |
| 7,5 KG | 7.5 kg |
| 15 | 15 lb with default lb |
| -10 LB | Rejected |
| 0 | Rejected |
| 2000 LB | Rejected |
| Empty input | Rejected |
| None | Rejected |

Supported numerical range: 0.5 to 1500.

## 7. Error Handling Improvements

### 7.1 Camera Availability

Checks whether a camera is available before accessing
the camera list.

### 7.2 Input Validation

Handles empty inputs, invalid default units, negative
numbers, and unsupported weight values.

### 7.3 OCR Exception Handling

Uses try-except statements to handle unexpected
recognition and image-processing errors.

### 7.4 Empty Image Validation

Checks whether a captured image is empty before
performing image processing.

## 8. Automated Testing

Automated tests are implemented in:

`test_weight_scanner.py`

Run the tests using:

`python -m unittest test_weight_scanner -v`

| Metric | Result |
|--------|--------|
| Total Tests | 13 |
| Passed | 13 |
| Failed | 0 |
| Pass Rate | 100% |

These tests verify the weight extraction function.

## 9. Development Contributions

| Commit ID | Improvement |
|-----------|-------------|
| 020a2c9 | Camera availability error handling |
| 85c48da | OCR weight input validation |
| 2a31778 | OCR exception handling and image validation |
| bd0b5b9 | Automated weight extraction unit tests |
| f3af4a4 | Initial OCR technical documentation |

## 10. Known Limitations

- Recognition accuracy depends on lighting.
- Blurry images may produce incorrect results.
- Camera quality affects recognition performance.
- Multiple numbers in an image may cause ambiguity.
- Users should verify detected weights before workouts.
- Manual integration testing is still required.

## 11. Future Improvements

- Improve recognition confidence evaluation.
- Add automated camera and OCR integration tests.
- Improve recognition under low-light conditions.
- Evaluate recognition accuracy using sample images.

## 12. Conclusion

The OCR scanner combines image processing, text recognition,
input validation, and error handling to support automated
dumbbell weight recognition.

All 13 weight extraction unit tests passed successfully.
Further integration testing is required to evaluate
overall scanner reliability and recognition accuracy.