"""
FastAPI application for HSCode prediction with GenAI enhancements.
This module provides REST API endpoints for HS code prediction, rationale generation,
clarification, description refinement, compliance summaries, and rule change monitoring.
"""

import os
import joblib
import re
from typing import Dict, Any, List, Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
from utils import preprocess_text
from genai_service import genai_service
from compliance_service import compliance_service
from monitoring_service import monitoring_service
from session_manager import session_manager
import config


# Initialize FastAPI app
app = FastAPI(
    title="HSCode Prediction API with GenAI",
    description="API for predicting HSCodes with GenAI-powered explanations, compliance summaries, and more",
    version="2.0.0"
)

# Global variables to store loaded model and vectorizer
model = None
vectorizer = None

# HS Chapter notes (simplified - in production, load from official sources)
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
    item_description: str = Field(
        ..., 
        description="Text description of the item to classify",
        min_length=1,
        max_length=1000
    )
    language: Optional[str] = Field(None, description="Language code (auto-detected if not provided)")
    include_rationale: Optional[bool] = Field(False, description="Include GenAI-generated rationale")
    include_compliance: Optional[bool] = Field(False, description="Include compliance summary")
    destination_country: Optional[str] = Field(None, description="Destination country code")
    top_n: Optional[int] = Field(1, description="Number of top predictions to return", ge=1, le=10)


class PredictionResponse(BaseModel):
    """Response model for prediction endpoint."""
    hscode: str = Field(..., description="Predicted HS code")
    confidence: float = Field(..., description="Confidence score of the prediction (0-1)")
    rationale: Optional[str] = Field(None, description="GenAI-generated rationale")
    compliance: Optional[Dict] = Field(None, description="Compliance summary")


class PredictionWithRationaleRequest(BaseModel):
    """Request model for prediction with rationale endpoint."""
    item_description: str = Field(..., min_length=1, max_length=1000)
    top_n: Optional[int] = Field(3, ge=1, le=10)
    include_rationale: Optional[bool] = Field(True)
    language: Optional[str] = Field("en")


class PredictionWithRationaleResponse(BaseModel):
    """Response model for prediction with rationale endpoint."""
    predictions: List[Dict[str, Any]] = Field(..., description="List of predictions with rationales")


class ClarificationRequest(BaseModel):
    """Request model for clarification endpoint."""
    item_description: str = Field(..., min_length=1, max_length=1000)
    session_id: Optional[str] = Field(None, description="Session ID for multi-turn conversation")
    answer: Optional[str] = Field(None, description="Answer to previous clarification question")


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
    hscode: str = Field(..., description="HS code to get compliance information for")
    destination_country: Optional[str] = Field("US", description="Destination country code")
    origin_country: Optional[str] = Field(None, description="Origin country code")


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
    """Load the pre-trained model and vectorizer from disk."""
    global model, vectorizer
    
    try:
        model_path = "models/hs_model.pkl"
        vectorizer_path = "models/tfidf_vectorizer.pkl"
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        if not os.path.exists(vectorizer_path):
            raise FileNotFoundError(f"Vectorizer file not found: {vectorizer_path}")
        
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
    
    # Get top N predictions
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
    # Simple keyword extraction (can be enhanced)
    words = re.findall(r'\b\w+\b', description.lower())
    # Filter out common stop words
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
    """Load model and services when the application starts."""
    load_model_and_vectorizer()
    # Cleanup expired sessions periodically
    session_manager.cleanup_expired_sessions()


# ==================== Root and Health Endpoints ====================

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "HSCode Prediction API with GenAI",
        "version": "2.0.0",
        "endpoints": {
            "predict": "/predict",
            "predict_with_rationale": "/predict/with-rationale",
            "clarify": "/predict/clarify",
            "refine": "/predict/refine",
            "compliance": "/compliance/summary",
            "monitoring": "/monitoring/changes",
            "health": "/health"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint to verify API status."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "vectorizer_loaded": vectorizer is not None,
        "genai_service": genai_service.client is not None if hasattr(genai_service, 'client') else False,
        "compliance_service": compliance_service is not None,
        "monitoring_service": monitoring_service is not None
    }


# ==================== Enhanced Prediction Endpoint ====================

@app.post("/predict", response_model=PredictionResponse)
async def predict_hscode(request: PredictionRequest) -> PredictionResponse:
    """
    Predict HSCode for a given item description with optional GenAI features.
    """
    if model is None or vectorizer is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Detect language if not provided
        detected_lang = request.language or genai_service.detect_language(request.item_description)
        
        # Translate if needed
        description = request.item_description
        if detected_lang != "en":
            description = genai_service.translate_text(description, detected_lang, "en")
        
        # Get prediction
        predictions = get_top_predictions(description, request.top_n or 1)
        top_prediction = predictions[0]
        
        result = PredictionResponse(
            hscode=top_prediction["hscode"],
            confidence=top_prediction["confidence"]
        )
        
        # Add rationale if requested
        if request.include_rationale:
            keywords = extract_keywords(description)
            chapter_notes = get_chapter_notes(top_prediction["hscode"])
            rationale = genai_service.generate_rationale(
                top_prediction["hscode"],
                description,
                keywords,
                top_prediction["confidence"],
                chapter_notes
            )
            
            # Translate rationale back if needed
            if detected_lang != "en":
                rationale = genai_service.translate_text(rationale, "en", detected_lang)
            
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
    """
    Get HS code predictions with GenAI-generated rationales for top-N predictions.
    """
    if model is None or vectorizer is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Detect and translate if needed
        detected_lang = request.language or genai_service.detect_language(request.item_description)
        description = request.item_description
        if detected_lang != "en":
            description = genai_service.translate_text(description, detected_lang, "en")
        
        # Get top predictions
        predictions = get_top_predictions(description, request.top_n)
        
        # Generate rationales
        keywords = extract_keywords(description)
        results = []
        
        for pred in predictions:
            chapter_notes = get_chapter_notes(pred["hscode"])
            rationale = genai_service.generate_rationale(
                pred["hscode"],
                description,
                keywords,
                pred["confidence"],
                chapter_notes
            )
            
            # Translate back if needed
            if detected_lang != "en":
                rationale = genai_service.translate_text(rationale, "en", detected_lang)
            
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
    """
    Interactive clarification for ambiguous product descriptions.
    """
    if model is None or vectorizer is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Get or create session
        session = session_manager.get_or_create_session(request.session_id)
        
        # Add user message to session
        if request.answer:
            session.add_message("user", request.answer)
        else:
            session.add_message("user", request.item_description)
        
        # If we have an answer, try to make prediction with enhanced description
        if request.answer:
            # Combine original description with answers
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
        
        # Check for ambiguity
        needs_clarification, questions = genai_service.detect_ambiguity(request.item_description)
        
        if needs_clarification and questions:
            session.add_message("assistant", f"Clarification needed: {', '.join(questions)}")
            return ClarificationResponse(
                needs_clarification=True,
                questions=questions,
                session_id=session.session_id
            )
        else:
            # No clarification needed, make prediction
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
    """
    Auto-correct and enhance product descriptions for HS classification compliance.
    """
    try:
        # Detect language
        detected_lang = genai_service.detect_language(request.item_description)
        
        # Translate to English for processing
        description_en = request.item_description
        if detected_lang != "en":
            description_en = genai_service.translate_text(request.item_description, detected_lang, "en")
        
        # Refine description
        result = genai_service.refine_description(description_en, request.target_language or "en")
        
        # Translate refined description back if needed
        if detected_lang != "en" and request.target_language == detected_lang:
            result["refined"] = genai_service.translate_text(result["refined"], "en", detected_lang)
        
        return RefinementResponse(
            original=request.item_description,
            refined=result["refined"],
            suggestions=result.get("suggestions", []),
            missing_fields=result.get("missing_fields", [])
        )
        
    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Compliance Summary Endpoint ====================

@app.post("/compliance/summary", response_model=ComplianceSummaryResponse)
async def get_compliance_summary(request: ComplianceSummaryRequest):
    """
    Get compliance summary for an HS code including duties, permits, and restrictions.
    """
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


# ==================== Monitoring Endpoint ====================

@app.get("/monitoring/changes")
async def get_rule_changes(impact: Optional[str] = None, days: Optional[int] = 30):
    """
    Get detected rule changes (admin endpoint).
    """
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
    """
    Manually trigger a check for rule changes.
    """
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
