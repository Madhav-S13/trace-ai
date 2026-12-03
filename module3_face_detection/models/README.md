# Model weights go here (not shipped, never downloaded automatically)

The file is **not installed with pip**. Download it once and put it in this folder.

File: `face_detection_yunet_2023mar.onnx` (use this one, not the `int8bq` variant).
Official source: Hugging Face repository `opencv/face_detection_yunet` (also in the OpenCV Zoo on GitHub,
`opencv/opencv_zoo`, folder `models/face_detection_yunet`). MIT licence per the OpenCV Zoo; re-check on the page.

## Option 1: browser
1. Open https://huggingface.co/opencv/face_detection_yunet
2. Click the **Files and versions** tab, then `face_detection_yunet_2023mar.onnx`, then the download arrow.
3. Save it into this `models/` folder.

## Option 2: command line (Windows 10/11, from the module folder)
    curl.exe -L -o models\face_detection_yunet_2023mar.onnx https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx

(In PowerShell type `curl.exe`, not `curl`. If the link ever fails, use Option 1.)

## Other places the module looks
`--model <path>` on the command line, or the `TRACE_AI_YUNET_MODEL` environment variable. Keep the path ASCII-only on Windows.

## Check it
    python face_detection.py --check-model
    python face_detection.py --check-model --check-image path\to\photo_with_a_face.jpg

Use **OpenCV 4.x** (the requirements pin `<5`). This fixed-shape file does not work with OpenCV 5.x, which needs a
different YuNet variant. A tiny text file instead of the model (a Git LFS pointer or a failed download) is detected and reported.
