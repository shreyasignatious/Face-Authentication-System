# Webcam Face Authentication with Estimated-Depth Comparison

This experimental Streamlit application uses an ordinary RGB webcam, MTCNN/FaceNet
identity matching, and three trainable spoof classifiers:

- **rgb:** RGB face crops only; authentication skips MiDaS.
- **depth:** MiDaS estimated-depth patches only.
- **rgb_depth:** paired RGB and estimated-depth inputs.

No depth camera or additional sensor is required. MiDaS predicts relative depth from
image appearance, not measured physical geometry. Photos and screens can also receive
face-like predicted depth. The controlled comparison measures whether this representation
helps; the software does not assume or guarantee that it does.

## Setup and run

Use the existing virtual environment (Python 3.12), or create a Python 3.12 environment:

```powershell
venv\Scripts\python.exe -m pip install -r requirements.txt
venv\Scripts\python.exe -m streamlit run app.py
```

FaceNet and MiDaS download pretrained weights on first use. The camera is the local
Windows webcam opened by OpenCV (not a remote browser camera).

## Workflow

1. **Enroll User:** capture a trusted person's face samples. Existing enrollments remain usable.
   Enrollment is an operator-managed step, not itself a liveness-verified enrollment protocol.
2. **Collect Liveness Data:** enter a stable subject ID for the person depicted (including
   that person's printed photos and videos). Select train, validation, or test.
   A subject is restricted to one split. Use at least three distinct people to cover
   the three splits, and preferably many more people and independent recording sessions.
3. Capture **live**, **printed_photo**, **screen_photo**, and **video_replay** examples in
   every split. Collect different lighting, poses, distances, papers, screens, and devices.
   Start a new capture session for a new recording occasion or before changing subject/split.
   Both RGB and estimated depth are saved from the same frame.
4. **Train Spoof Model:** train all three models together. Each split requires all four
   presentation types and at least 10 live plus 10 spoof samples. These are only workflow
   minimums, not evidence of sufficient data or security.
5. **Authenticate:** select a trained mode and start a verification. Access requires the same
   recognized identity with passing liveness for at least five consecutive frames spanning
   at least one second. Face loss, multiple faces, identity change, failed liveness or a gap
   over three seconds resets evidence. An attempt times out after 20 seconds.
   If first-use model loading exceeds that time, retry after the models finish loading.
6. Label each completed attempt with the actual presentation type and optionally identity
   correctness. Labels remain attached to that attempt rather than a changing video frame.
7. **Evaluate:** inspect the paired held-out comparison and download predictions/report.
   Live verification logs are reported separately from single-sample classifier results.

## Experimental design and metrics

All three models train on the same explicit split files, with a fixed random seed.
Subject and capture-session overlap between splits is rejected. The best epoch is
selected using validation loss. Each mode gets its own stored threshold minimizing
validation balanced error; ties favor fewer accepted attacks. No threshold is selected
using test results. A reject-all threshold is allowed if validation supports it.

After weights and thresholds are fixed, the models score the same test samples.
The report includes:

- Attack acceptance rate (spoof samples classified as live).
- Genuine rejection rate (live samples classified as spoof).
- Balanced error (the mean of those two rates).
- Accuracy, precision, recall and F1 (spoof is the positive class).
- Counts for each presentation type, thresholds, split subjects and exact sample files.
- CPU classifier/tensor-preparation latency, excluding camera, face detection and MiDaS.
- Paired per-sample predictions, run ID and dataset fingerprint.

Live logs provide mean processed-face frame latency including the applicable depth and
identity pipeline. This is not camera FPS or end-to-end verification duration. Do not
compare it directly with the classifier-only benchmark. Live-not-granted rates also
include unknown identities and incomplete attempts, so use enrolled subjects for
genuine-user authentication experiments.

Sample-level results are correlated within a capture session. Use many independent
people and sessions; do not claim significance from many adjacent frames. Test subjects
may be enrolled for the identity experiment, but their samples must not train the spoof
classifier. Do not tune parameters using test reports; after exploratory tuning use a
new held-out test set. No statistical significance or universal spoof resistance is claimed.

These small CNNs are research baselines, not validated production anti-spoofing models.
Multi-frame consistency reduces single-frame grants but does not itself defeat video
replay. Randomized action challenges are not included in this comparison.

## Compatibility and storage

Existing users and logs are preserved. SQLite adds nullable fields for model mode,
model run, presentation type, and verification ID. Legacy frame logs are excluded from
new attempt-level metrics but remain downloadable.

Old depth-only .npy samples and liveness_cnn.pt are preserved but are not used by the
new workflow: they lack paired RGB/session data and validation-calibrated thresholds.
Collect new paired samples and retrain before authenticating.

- data/liveness_dataset/paired/*.npz: RGB/depth samples and metadata.
- data/models/liveness_{rgb,depth,rgb_depth}_v2.pt: trained checkpoints.
- data/models/comparison_v2.json: held-out evaluation and split manifest.

Training replaces the three version-2 models and comparison report. Authentication
checks that a model belongs to the completed report. Missing/corrupt/incompatible models
leave authentication unavailable; there is no heuristic access fallback.

## Checks

```powershell
venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests use temporary datasets/databases and synthetic images. They verify workflow,
split isolation, threshold selection, checkpoint loading, verification gating, migration,
and Streamlit page rendering. They do not measure real-world spoof-detection accuracy.
