"""
FastAPI application for HSCode prediction with AI Engine.
This module provides REST API endpoints using the unified AI Engine architecture.
"""

import os
import joblib
import re
from typing import Dict, Any, List, Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
from utils import preprocess_text
from compliance_service import compliance_service
from monitoring_service import monitoring_service
from session_manager import session_manager
from ai_engine.factory import get_engine, create_engine
import config


# Initialize FastAPI app
app = FastAPI(
    title="HSCode Prediction API with AI Engine",
    description="API for predicting HSCodes with unified AI Engine architecture",
    version="3.0.0"
)

# Global variables
model = None
vectorizer = None
ai_engine = None

# HS Chapter notes
HS_CHAPTER_NOTES = {
    "84": "Nuclear reactors, boilers, machinery and mechanical appliances; parts thereof",
    "85": "Electrical machinery and equipment and parts thereof; sound recorders and reproducers",
    "30": "Pharmaceutical products",
    "62": "Articles of apparel and clothing accessories, not knitted or crocheted",
    "39": "Plastics and articles thereof"
}


# ==================== Request/Response Models ====================

class PredictionRequest(BaseModel):
    """Request model for prediction endpoint."""
    item_description: str = Field(..., min_length=1, max_length=1000)
    language: Optional[str] = Field(None)
    include_rationale: Optional[bool] = Field(False)
    include_compliance: Optional[bool] = Field(False)
    destination_country: Optional[str] = Field(None)
    top_n: Optional[int] = Field(1, ge=1, le=10)


class PredictionResponse(BaseModel):
    """Response model for prediction endpoint."""
    hscode: str
    confidence: float
    rationale: Optional[str] = None
    compliance: Optional[Dict] = None


class PredictionWithRationaleRequest(BaseModel):
    """Request model for prediction with rationale endpoint."""
    item_description: str = Field(..., min_length=1, max_length=1000)
    top_n: Optional[int] = Field(3, ge=1, le=10)
    include_rationale: Optional[bool] = Field(True)
    language: Optional[str] = Field("en")


class PredictionWithRationaleResponse(BaseModel):
    """Response model for prediction with rationale endpoint."""
    predictions: List[Dict[str, Any]]


class ClarificationRequest(BaseModel):
    """Request model for clarification endpoint."""
    item_description: str = Field(..., min_length=1, max_length=1000)
    session_id: Optional[str] = None
    answer: Optional[str] = None


class ClarificationResponse(BaseModel):
    """Response model for clarification endpoint."""
    needs_clarification: bool
    questions: List[str] = Field(default_factory=list)
    session_id: str
    prediction: Optional[Dict[str, Any]] = None


class RefinementRequest(BaseModel):
    """Request model for description refinement endpoint."""
    item_description: str = Field(..., min_length=1, max_length=1000)
    target_language: Optional[str] = Field("en")


class RefinementResponse(BaseModel):
    """Response model for description refinement endpoint."""
    original: str
    refined: str
    suggestions: List[Dict[str, str]]
    missing_fields: List[str]


class ComplianceSummaryRequest(BaseModel):
    """Request model for compliance summary endpoint."""
    hscode: str
    destination_country: Optional[str] = Field("US")
    origin_country: Optional[str] = None


class ComplianceSummaryResponse(BaseModel):
    """Response model for compliance summary endpoint."""
    hscode: str
    destination_country: str
    duties: Dict[str, Any]
    permits: List[str]
    risk_flags: List[str]
    documentation: List[str]
    sources: List[str]
    summary: str
    last_updated: str


# ==================== Helper Functions ====================

def load_model_and_vectorizer():
    """Load the pre-trained model and vectorizer."""
    global model, vectorizer
    
    try:
        model_path = "models/hs_model.pkl"
        vectorizer_path = "models/tfidf_vectorizer.pkl"
        
        if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
            raise FileNotFoundError("Model files not found")
        
        print("Loading pre-trained model and vectorizer...")
        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
        print("Model and vectorizer loaded successfully!")
        
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        raise


def get_top_predictions(description: str, top_n: int = 3) -> List[Dict]:
    """Get top N predictions with probabilities."""
    if model is None or vectorizer is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    cleaned_text = preprocess_text(description)
    text_vector = vectorizer.transform([cleaned_text])
    
    probabilities = model.predict_proba(text_vector)[0]
    classes = model.classes_
    
    top_indices = probabilities.argsort()[-top_n:][::-1]
    
    predictions = []
    for idx in top_indices:
        predictions.append({
            "hscode": classes[idx],
            "confidence": float(probabilities[idx])
        })
    
    return predictions


def extract_keywords(description: str, top_k: int = 10) -> List[str]:
    """Extract keywords from description."""
    words = re.findall(r'\b\w+\b', description.lower())
    stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
    keywords = [w for w in words if w not in stop_words and len(w) > 2]
    return keywords[:top_k]


def get_chapter_notes(hscode: str) -> str:
    """Get HS chapter notes for a given HS code."""
    chapter = hscode[:2] if len(hscode) >= 2 else ""
    return HS_CHAPTER_NOTES.get(chapter, "")


# ==================== Startup Event ====================

@app.on_event("startup")
async def startup_event():
    """Initialize services on startup."""
    global ai_engine
    load_model_and_vectorizer()
    ai_engine = get_engine()
    session_manager.cleanup_expired_sessions()


# ==================== Root and Health Endpoints ====================

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "HSCode Prediction API with AI Engine",
        "version": "3.0.0",
        "engine_status": ai_engine.get_status() if ai_engine else None,
        "endpoints": {
            "predict": "/predict",
            "predict_with_rationale": "/predict/with-rationale",
            "clarify": "/predict/clarify",
            "refine": "/predict/refine",
            "compliance": "/compliance/summary",
            "monitoring": "/monitoring/changes",
            "health": "/health",
            "engine_status": "/engine/status"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    engine_healthy = ai_engine.health_check() if ai_engine else False
    
    return {
        "status": "healthy" if engine_healthy else "degraded",
        "model_loaded": model is not None,
        "vectorizer_loaded": vectorizer is not None,
        "ai_engine": ai_engine.get_status() if ai_engine else None
    }


@app.get("/engine/status")
async def engine_status():
    """Get AI Engine status and metrics."""
    if not ai_engine:
        raise HTTPException(status_code=503, detail="AI Engine not initialized")
    
    return ai_engine.get_status()


# ==================== Enhanced Prediction Endpoint ====================

@app.post("/predict", response_model=PredictionResponse)
async def predict_hscode(request: PredictionRequest) -> PredictionResponse:
    """Predict HSCode with optional AI features."""
    if model is None or vectorizer is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Detect language
        translation_plugin = ai_engine.plugins.get("translation")
        detected_lang = request.language
        if not detected_lang:
            detected_lang = translation_plugin.detect_language(request.item_description)
        
        # Translate if needed
        description = request.item_description
        if detected_lang != "en":
            result = ai_engine.execute("translation", text=description, source_lang=detected_lang, target_lang="en")
            if result.get("success"):
                description = result["result"]["translated"]
        
        # Get prediction
        predictions = get_top_predictions(description, request.top_n or 1)
        top_prediction = predictions[0]
        
        result = PredictionResponse(
            hscode=top_prediction["hscode"],
            confidence=top_prediction["confidence"]
        )
        
        # Add rationale if requested
        if request.include_rationale and ai_engine:
            keywords = extract_keywords(description)
            chapter_notes = get_chapter_notes(top_prediction["hscode"])
            
            rationale_result = ai_engine.execute(
                "rationale",
                hscode=top_prediction["hscode"],
                description=description,
                keywords=keywords,
                confidence=top_prediction["confidence"],
                chapter_notes=chapter_notes
            )
            
            if rationale_result.get("success"):
                rationale = rationale_result["result"]["rationale"]
                
                # Translate back if needed
                if detected_lang != "en":
                    trans_result = ai_engine.execute("translation", text=rationale, source_lang="en", target_lang=detected_lang)
                    if trans_result.get("success"):
                        rationale = trans_result["result"]["translated"]
                
                result.rationale = rationale
        
        # Add compliance if requested
        if request.include_compliance:
            destination = request.destination_country or config.DEFAULT_DESTINATION_COUNTRY
            compliance = compliance_service.get_compliance_summary(
                top_prediction["hscode"],
                destination
            )
            result.compliance = compliance
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error during prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


# ==================== Prediction with Rationale Endpoint ====================

@app.post("/predict/with-rationale", response_model=PredictionWithRationaleResponse)
async def predict_with_rationale(request: PredictionWithRationaleRequest):
    """Get predictions with AI-generated rationales."""
    if model is None or vectorizer is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Detect and translate if needed
        translation_plugin = ai_engine.plugins.get("translation")
        detected_lang = request.language or translation_plugin.detect_language(request.item_description)
        description = request.item_description
        
        if detected_lang != "en":
            result = ai_engine.execute("translation", text=description, source_lang=detected_lang, target_lang="en")
            if result.get("success"):
                description = result["result"]["translated"]
        
        # Get top predictions
        predictions = get_top_predictions(description, request.top_n)
        
        # Generate rationales
        keywords = extract_keywords(description)
        results = []
        
        for pred in predictions:
            chapter_notes = get_chapter_notes(pred["hscode"])
            rationale_result = ai_engine.execute(
                "rationale",
                hscode=pred["hscode"],
                description=description,
                keywords=keywords,
                confidence=pred["confidence"],
                chapter_notes=chapter_notes
            )
            
            rationale = rationale_result["result"]["rationale"] if rationale_result.get("success") else ""
            
            # Translate back if needed
            if detected_lang != "en":
                trans_result = ai_engine.execute("translation", text=rationale, source_lang="en", target_lang=detected_lang)
                if trans_result.get("success"):
                    rationale = trans_result["result"]["translated"]
            
            results.append({
                "hscode": pred["hscode"],
                "confidence": pred["confidence"],
                "rationale": rationale
            })
        
        return PredictionWithRationaleResponse(predictions=results)
        
    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Clarification Endpoint ====================

@app.post("/predict/clarify", response_model=ClarificationResponse)
async def clarify_description(request: ClarificationRequest):
    """Interactive clarification for ambiguous descriptions."""
    if model is None or vectorizer is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Get or create session
        session = session_manager.get_or_create_session(request.session_id)
        
        # Add user message
        if request.answer:
            session.add_message("user", request.answer)
        else:
            session.add_message("user", request.item_description)
        
        # If we have an answer, try prediction
        if request.answer:
            enhanced_description = f"{request.item_description} {request.answer}"
            predictions = get_top_predictions(enhanced_description, 1)
            
            if predictions:
                session.add_message("assistant", f"Predicted HS code: {predictions[0]['hscode']}")
                return ClarificationResponse(
                    needs_clarification=False,
                    questions=[],
                    session_id=session.session_id,
                    prediction=predictions[0]
                )
        
        # Check for ambiguity using AI Engine
        clarification_result = ai_engine.execute("clarification", description=request.item_description)
        
        if clarification_result.get("success"):
            result = clarification_result["result"]
            needs_clarification = result.get("needs_clarification", False)
            questions = result.get("questions", [])
            
            if needs_clarification and questions:
                session.add_message("assistant", f"Clarification needed: {', '.join(questions)}")
                return ClarificationResponse(
                    needs_clarification=True,
                    questions=questions,
                    session_id=session.session_id
                )
        
        # No clarification needed
        predictions = get_top_predictions(request.item_description, 1)
        if predictions:
            return ClarificationResponse(
                needs_clarification=False,
                questions=[],
                session_id=session.session_id,
                prediction=predictions[0]
            )
        else:
            raise HTTPException(status_code=500, detail="Failed to generate prediction")
        
    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Description Refinement Endpoint ====================

@app.post("/predict/refine", response_model=RefinementResponse)
async def refine_description(request: RefinementRequest):
    """Auto-enhance product descriptions."""
    try:
        # Detect language
        translation_plugin = ai_engine.plugins.get("translation")
        detected_lang = translation_plugin.detect_language(request.item_description)
        
        # Translate to English for processing
        description_en = request.item_description
        if detected_lang != "en":
            result = ai_engine.execute("translation", text=request.item_description, source_lang=detected_lang, target_lang="en")
            if result.get("success"):
                description_en = result["result"]["translated"]
        
        # Refine description
        refinement_result = ai_engine.execute("refinement", description=description_en, target_language=request.target_language or "en")
        
        if refinement_result.get("success"):
            result = refinement_result["result"]
            
            # Translate refined description back if needed
            refined = result.get("refined", description_en)
            if detected_lang != "en" and request.target_language == detected_lang:
                trans_result = ai_engine.execute("translation", text=refined, source_lang="en", target_lang=detected_lang)
                if trans_result.get("success"):
                    refined = trans_result["result"]["translated"]
            
            return RefinementResponse(
                original=request.item_description,
                refined=refined,
                suggestions=result.get("suggestions", []),
                missing_fields=result.get("missing_fields", [])
            )
        else:
            raise HTTPException(status_code=500, detail="Refinement failed")
        
    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Compliance Summary Endpoint ====================

@app.post("/compliance/summary", response_model=ComplianceSummaryResponse)
async def get_compliance_summary(request: ComplianceSummaryRequest):
    """Get compliance summary for an HS code."""
    try:
        summary = compliance_service.get_compliance_summary(
            request.hscode,
            request.destination_country,
            request.origin_country
        )
        
        return ComplianceSummaryResponse(**summary)
        
    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Monitoring Endpoints ====================

@app.get("/monitoring/changes")
async def get_rule_changes(impact: Optional[str] = None, days: Optional[int] = 30):
    """Get detected rule changes."""
    try:
        if impact:
            changes = monitoring_service.get_changes_by_impact(impact)
        else:
            changes = monitoring_service.get_recent_changes(days or 30)
        
        return {
            "changes": changes,
            "count": len(changes),
            "last_check": monitoring_service.last_check
        }
        
    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/monitoring/check")
async def check_for_changes(background_tasks: BackgroundTasks):
    """Manually trigger rule change check."""
    try:
        def check_changes():
            new_changes = monitoring_service.check_for_changes()
            print(f"Detected {len(new_changes)} new changes")
        
        background_tasks.add_task(check_changes)
        
        return {
            "status": "check_initiated",
            "message": "Rule change check has been initiated in the background"
        }
        
    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

