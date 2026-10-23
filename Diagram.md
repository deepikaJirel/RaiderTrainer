```mermaid
graph TD
    subgraph Actors
        User[Regular User]
        Admin[Administrator]
    end

    subgraph Desktop Environment
        HW[Webcam Hardware]
        Storage[(Local users.json)]
    end

    subgraph RaiderTrainer Application
        GUI[CustomTkinter Interface]
        Auth[Authentication & Security]
        State[Workout State & Logic]
        
        subgraph AI & Vision Subsystem
            CV[OpenCV Module]
            OCR[EasyOCR Engine]
            YOLO[YOLOv8 Pose Tracker]
        end
    end

    %% Actor Interactions
    User -->|Logs in & exercises| GUI
    Admin -->|Unlocks accounts| GUI

    %% Core Application Flow
    GUI <-->|Credentials| Auth
    Auth <-->|Read/Write/Hash| Storage
    GUI <-->|Configuration| State
    
    %% Hardware to Software Flow
    HW -->|Video Stream| CV
    CV -->|Capture Single Frame| OCR
    CV -->|Continuous Streaming| YOLO
    
    %% Data Processing Flow
    OCR -->|Extracted Weight lb/lbs| State
    YOLO -->|Skeletal Keypoint Angles| State
    State -->|Live Reps & Form Status| GUI
    State -->|Save Workout Data| Storage
```
