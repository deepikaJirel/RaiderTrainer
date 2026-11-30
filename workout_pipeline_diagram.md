# RaiderTrainer Active Workout & Pose-Tracking Pipeline

```mermaid
flowchart LR
    A["1. Workout Setup<br/>(Exercise, Weight via OCR/Manual,<br/>Reps, Sets, Rest)"] --> B["2. 3D Form Guide<br/>(360° Mannequin &<br/>Body Profile Scaling)"]
    B --> C["3. Stage 1: Position<br/>(5.0s Setup Buffer)"]
    C --> D["4. Stage 2: Calibrate<br/>(2.0s Framing & ±14° Lock)"]
    D --> E["5. Stage 3: Ready<br/>(3.0s Countdown)"]
    E --> F["6. Live Rep Tracking<br/>(YOLOv8 Keypoints + EMA +<br/>Form-Plane Gates)"]
    F --> G["7. Immediate Save & Feedback<br/>(HUD Arcs, Audio Cue &<br/>Write to exercise.json)"]
    G -->|"More Reps"| F
    G -->|"Set Complete"| H["8. Rest Countdown<br/>(-15s / +15s / Skip)"]
    H -->|"Next Set"| C
    G -->|"Workout Done"| I["9. Post-Workout Analytics<br/>(Form Score, Volume, TUT &<br/>Tempo Split)"]
```
