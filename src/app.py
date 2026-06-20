import os
import json
import pandas as pd
from typing import Dict, Any, List
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

app = FastAPI(title="Claims Review Dashboard")

# Serve the data/images directory as static files to display images on the frontend
if os.path.exists("data/images"):
    app.mount("/images", StaticFiles(directory="data/images"), name="images")

@app.get("/api/claims")
def get_claims() -> List[Dict[str, Any]]:
    """
    Reads the output predictions CSV and returns all records as a list of dictionaries.
    """
    output_path = "output/output.csv"
    if not os.path.exists(output_path):
        raise HTTPException(status_code=404, detail="Predictions output CSV not found. Please run the pipeline first.")
    
    try:
        df = pd.read_csv(output_path)
        # Handle NaN values
        df = df.fillna("")
        return df.to_dict(orient="records")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read predictions: {e}")

@app.get("/api/logs")
def get_logs(limit: int = 50) -> List[Dict[str, Any]]:
    """
    Reads and parses the logs/log.txt file to return the latest logs.
    """
    log_path = "logs/log.txt"
    if not os.path.exists(log_path):
        return []
    
    entries = []
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
            for line in reversed(lines):
                if line.strip():
                    try:
                        entries.append(json.loads(line.strip()))
                    except Exception:
                        pass
                if len(entries) >= limit:
                    break
        return entries
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to parse logs: {e}")

@app.get("/api/metrics")
def get_metrics() -> Dict[str, Any]:
    """
    Computes summary metrics dynamically based on output.csv.
    """
    output_path = "output/output.csv"
    if not os.path.exists(output_path):
        return {
            "total_claims": 0,
            "supported": 0,
            "contradicted": 0,
            "insufficient": 0
        }
    
    try:
        df = pd.read_csv(output_path)
        total = len(df)
        verdicts = df["verdict"].value_counts().to_dict()
        
        # Calculate risk prevalence
        quality_risks = int(df.get("image_quality_risk", pd.Series([0]*total)).sum())
        mismatches = int(df.get("object_mismatch", pd.Series([0]*total)).sum())
        auth_risks = int(df.get("authenticity_risk", pd.Series([0]*total)).sum())
        history_risks = int(df.get("history_risk", pd.Series([0]*total)).sum())
        
        return {
            "total_claims": total,
            "supported": int(verdicts.get("SUPPORTED", 0)),
            "contradicted": int(verdicts.get("CONTRADICTED", 0)),
            "insufficient": int(verdicts.get("INSUFFICIENT", 0)),
            "risks": {
                "quality": quality_risks,
                "mismatch": mismatches,
                "authenticity": auth_risks,
                "history": history_risks
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to calculate metrics: {e}")

@app.get("/", response_class=HTMLResponse)
def read_index():
    """
    Serves the dashboard index.html template file.
    """
    template_path = os.path.join(os.path.dirname(__file__), "templates", "index.html")
    if not os.path.exists(template_path):
        raise HTTPException(status_code=404, detail=f"Index HTML template not found at {template_path}")
    
    with open(template_path, "r", encoding="utf-8") as f:
        return f.read()

if __name__ == "__main__":
    print("Starting Claims Review Dashboard on http://localhost:8000")
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True, app_dir="src")
