# TRACE-AI UI

## Layout
Put `backend/` and `frontend/` beside your pipeline, or set `TRACE_IMPL_DIR` to the folder containing `run_pipeline.py`.
Output goes to `<project>/output` (override with `TRACE_OUTPUT_DIR`). Uploaded videos go to `<project>/sample/uploads`.

## Run
    cd backend
    pip install -r requirements.txt
    uvicorn app:app --port 8000

    cd frontend
    npm install
    npm run dev      # http://localhost:5173

## If panels look empty
Open `frontend/src/adapters.js` and map the field names to those in your `evidence_index.json`
(cluster id, timestamp, crop path, confidence). It is the only file that depends on module output shapes.
