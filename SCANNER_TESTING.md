
# RaiderTrainer – Scanner Testing Guide

## 1. Objective

Verify the functionality, reliability, and accuracy of the
OCR dumbbell weight scanner.

## 2. Testing Environment

- Programming Language: Python
- Testing Framework: unittest
- OCR Library: EasyOCR
- Image Processing: OpenCV
- Development Environment: Visual Studio Code
- Operating System: Windows

## 3. Manual Test Cases

| Test ID | Test Scenario | Expected Result | Status |
|---------|---------------|-----------------|--------|
| TC-01 | Scan a 5 LB label | Displays 5 lb | Pending |
| TC-02 | Scan a 10 LB label | Displays 10 lb | Pending |
| TC-03 | Scan a 15 LB label | Displays 15 lb | Pending |
| TC-04 | Scan a 10 KG label | Displays 10 kg | Pending |
| TC-05 | Scan a decimal weight | Displays correct decimal value | Pending |
| TC-06 | Scan a blank image | Displays recognition failure message | Pending |
| TC-07 | Open scanner without a camera | Displays camera error message | Pending |
| TC-08 | Cancel scanning | Closes scanner and releases camera | Pending |
| TC-09 | Scan an invalid weight | Rejects invalid weight | Pending |
| TC-10 | Reopen the scanner | Scanner initializes successfully | Pending |

## 4. Automated Unit Testing

Run the following command from the project directory:

```bash
python -m unittest test_weight_scanner -v
```

### Test Results

| Metric | Result |
|--------|--------|
| Total Tests | 13 |
| Passed | 13 |
| Failed | 0 |
| Pass Rate | 100% |
| Execution Time | 0.005 seconds |

## 5. Improvements Implemented

- Camera availability validation.
- OCR weight input validation.
- Negative weight rejection in the extraction function.
- Empty image validation.
- OCR exception handling.
- Automated weight extraction tests.

## 6. Testing Limitations

Automated unit tests verify the weight extraction function.
Manual testing is still required to verify camera integration,
OCR accuracy, error handling, and interface functionality.

OCR accuracy may depend on lighting, camera quality,
and label positioning.

## 7. Conclusion

All 13 automated weight extraction tests passed successfully.
Manual test results will be recorded after testing the
scanner functionality.

