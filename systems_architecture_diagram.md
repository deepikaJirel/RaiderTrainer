# RaiderTrainer System Architecture Diagram

```mermaid
flowchart TD
    subgraph Hardware["Hardware & Windows OS Interfaces"]
        CAM["USB / Built-in Webcam<br/>(OpenCV VideoCapture)"]
        SPK["Windows Audio Output<br/>(winsound PCM WAV)"]
    end

    subgraph UI["Presentation Layer — frontend.py (CustomTkinter)"]
        AUTH["Sign In, Registration &<br/>Account Security"]
        HUB["User Hub<br/>(Dashboard, Weekly Goals,<br/>Trends, Routines & History)"]
        SETUP["Workout Setup &<br/>OCR Scanner Modal"]
        GUIDE["3D Biomechanical<br/>Form Guide"]
        LIVE["Active Workout,<br/>Rest Timer & Analytics"]
        ADMIN["Administrator Dashboard<br/>(Users, Backup/Restore & Audit)"]
    end

    subgraph Core["Backend Processing Engines — core/"]
        CV["exercises.py<br/>(YOLOv8n-Pose, 3-Stage Calibration,<br/>EMA Smoothing & Form Gates)"]
        OCR["Dumbbell OCR Engine<br/>(OpenCV ROI + EasyOCR)"]
        HUD["hud_overlay.py<br/>(Joint Arcs, ROM Gauge & PiP Ref)"]
        MAN["mannequin_3d.py<br/>(3D Projection & Body Scaling)"]
        AUD["audio_engine.py<br/>(22.05 kHz Tone Synthesis)"]
        STR["storage.py<br/>(Salted SHA-256 Auth,<br/>JSON Persistence & CSV Export)"]
    end

    subgraph Data["Local JSON Persistence — data/"]
        UJSON[("users.json<br/>(Accounts, Roles, Goals & Body Profile)")]
        EJSON[("exercise.json<br/>(Sessions & Per-Rep Telemetry)")]
        RJSON[("routines.json<br/>(Saved Workout Presets)")]
        AJSON[("admin_audit.json<br/>(Security Audit Trail)")]
    end

    CAM -->|"Live Frames"| OCR
    CAM -->|"Live Frames"| CV
    AUD -->|"Audio Cues"| SPK

    AUTH <--> STR
    HUB <--> STR
    ADMIN <--> STR

    SETUP -->|"ROI Crop"| OCR
    OCR -->|"Detected Weight"| SETUP
    SETUP --> GUIDE
    GUIDE <--> MAN
    GUIDE --> LIVE

    CV --> HUD
    HUD -->|"Annotated Frame"| LIVE
    CV -->|"Rep & Phase Events"| AUD
    CV -->|"Per-Rep Telemetry"| STR

    STR <--> UJSON
    STR <--> EJSON
    STR <--> RJSON
    STR <--> AJSON
```
