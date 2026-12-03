# Model weights go here (not shipped, never downloaded automatically)

The file is **not installed with pip**. Download it once and put it in this folder.

File: `face_recognition_sface_2021dec.onnx` (about **38.7 MB**; use this full-precision file, not the `_int8` or
`_int8bq` variants listed next to it).
Source: Hugging Face repository `opencv/face_recognition_sface` (also in the OpenCV Zoo, `opencv/opencv_zoo`,
folder `models/face_recognition_sface`). Licence: Apache 2.0 per the OpenCV Zoo README; re-check on the page.

## Option 1: browser
1. Open https://huggingface.co/opencv/face_recognition_sface
2. **Files and versions** tab, click `face_recognition_sface_2021dec.onnx`, click the download arrow.
3. Save it into this `models/` folder.

## Option 2: command line (Windows 10/11, from the module folder)
    curl.exe -L -o models\face_recognition_sface_2021dec.onnx https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx

(In PowerShell type `curl.exe`, not `curl`. If the link ever fails, use Option 1. A raw GitHub link may return a tiny
Git LFS pointer text file instead of the model; the module detects that and says so.)

## Other places the module looks
`--model <path>`, or the `TRACE_AI_SFACE_MODEL` environment variable. Keep the path ASCII-only on Windows.

## Check it
    python face_embedding_clustering.py --check-model
    python face_embedding_clustering.py --check-model --check-image faces\DET_000000.jpg faces\DET_000001.jpg

The output shows your file's size and SHA-256. (A third-party mirror lists `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79`
for this file; that is not an official checksum, so treat it only as a sanity comparison.)

Use **OpenCV 4.x** (the requirements pin `<5`).
