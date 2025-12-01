# GenAI Feature Requirements for HS Code Prediction System

## Document Overview

This document outlines the requirements for integrating Generative AI (GenAI) capabilities into the existing HS Code prediction system. The enhancements focus on improving transparency, compliance, input quality, and user experience through Large Language Models (LLMs).

**Document Version:** 1.0  
**Date:** 2024  
**Branch:** gen-ai

## Executive Summary

The current HS Code prediction system uses traditional ML/NLP models (e.g., BERT, SVM) for classification. This requirements document specifies GenAI enhancements that will:

- **Improve Trust**: Provide transparent explanations for predictions
- **Enhance Input Quality**: Proactively refine and validate user descriptions
- **Ensure Compliance**: Generate actionable regulatory summaries
- **Maintain Currency**: Automatically detect and integrate rule changes

## Problem Statement

HS Code classification presents several challenges:

1. **Low Trust**: Users cannot understand why a specific code was selected
2. **Complexity**: HS nomenclature is highly technical and ambiguous
3. **Poor Input Quality**: Incomplete or non-compliant descriptions lead to errors
4. **Regulatory Complexity**: Users need to navigate tariffs, restrictions, and compliance requirements
5. **Maintenance Burden**: HS system updates every 5 years with interim changes

## Solution Overview

GenAI integration will address these challenges through four major feature categories:

1. **Conversational Classification Assistant** - The "Why"
2. **Smart Description Refinement** - The "Input"
3. **Regulatory and Compliance Summary** - The "Action"
4. **Continuous Knowledge Integration** - The "Maintenance"

---

## 1. Conversational Classification Assistant

### 1.1 Overview

The most critical UX issue in HS classification is low trust and complexity. Users need to understand why a specific 6-to-10-digit code was chosen and may require clarification when their input is ambiguous.

### 1.2 Feature: Prediction Rationale Generator

#### 1.2.1 Functional Requirements

**FR-1.2.1.1**: The system SHALL generate plain-language explanations for the top-N predicted HS codes.

**FR-1.2.1.2**: The rationale SHALL reference specific keywords from the user's description.

**FR-1.2.1.3**: The rationale SHALL cross-reference the official HS Chapter and Section Notes.

**FR-1.2.1.4**: The explanation SHALL follow this format:
- Reference to the relevant HS Heading (e.g., "Heading 8471")
- Specific criteria match (e.g., "Portable automatic data processing machines, weighing not more than 10 kg...")
- Keyword mapping from user description to HS criteria

**FR-1.2.1.5**: The system SHALL provide rationales for a configurable number of top predictions (default: top 3).

**FR-1.2.1.6**: Each rationale SHALL include a confidence score explanation.

#### 1.2.2 Technical Requirements

**TR-1.2.1.1**: The system SHALL use an LLM (e.g., GPT-4, Claude, or open-source alternative) to generate rationales.

**TR-1.2.1.2**: The system SHALL maintain access to official HS Chapter and Section Notes in a structured format.

**TR-1.2.1.3**: The rationale generation SHALL complete within 3 seconds for a single prediction.

**TR-1.2.1.4**: The system SHALL cache frequently requested rationales to improve performance.

#### 1.2.3 Example Output

```
Prediction: 8471.30.00

Rationale: "Code 8471.30 was selected because your description 'portable computer' 
matches the criteria for Heading 8471, specifically 'Portable automatic data processing 
machines, weighing not more than 10 kg, consisting of at least a central processing unit, 
a keyboard and a display.' The keyword 'portable' aligns with the weight requirement 
(≤10 kg), and 'computer' matches the automatic data processing machine classification."
```

### 1.3 Feature: Interactive Clarification

#### 1.3.1 Functional Requirements

**FR-1.3.1.1**: The system SHALL detect when a user's initial description is vague or ambiguous.

**FR-1.3.1.2**: The system SHALL identify the most critical differentiating question required by HS nomenclature.

**FR-1.3.1.3**: The system SHALL prompt the user with a specific, actionable question.

**FR-1.3.1.4**: The system SHALL support multi-turn conversations to gather all necessary information.

**FR-1.3.1.5**: The system SHALL provide context-aware follow-up questions based on previous answers.

#### 1.3.2 Technical Requirements

**TR-1.3.1.1**: The system SHALL use an LLM to analyze input ambiguity and generate clarifying questions.

**TR-1.3.1.2**: The system SHALL maintain conversation context within a session (timeout: 15 minutes).

**TR-1.3.1.3**: The clarification process SHALL complete within 2 seconds per question.

#### 1.3.3 Example Interaction

```
User Input: "plastic tubes"

System Response: "To accurately classify your product, I need additional information:
- Are the tubes flexible or rigid?
- What is their internal diameter?
- What is the primary material composition (e.g., PVC, polyethylene)?
- What is the intended use (e.g., plumbing, medical, automotive)?"

[User provides answers]

System: "Based on your responses, I recommend HS Code 3917.23.00 for 'Rigid tubes, 
pipes and hoses, of plastics, having a minimum burst pressure of 27.6 MPa'..."
```

---

## 2. Smart Description Refinement and Optimization

### 2.1 Overview

Incorrect classification often stems from poor or non-compliant input descriptions. GenAI can proactively fix and enrich user input to ensure compliance with HS standards.

### 2.2 Feature: Auto-Correction and Compliance Check

#### 2.2.1 Functional Requirements

**FR-2.2.1.1**: The system SHALL analyze user input descriptions for completeness and compliance with HS standards.

**FR-2.2.1.2**: The system SHALL identify missing mandatory information required for accurate classification.

**FR-2.2.1.3**: The system SHALL suggest specific additions or corrections based on HS nomenclature requirements.

**FR-2.2.1.4**: The system SHALL provide a refined, compliant description that can be used for classification.

**FR-2.2.1.5**: The system SHALL explain why each suggested addition is necessary.

**FR-2.2.1.6**: The system SHALL allow users to accept or modify suggested refinements.

#### 2.2.2 Technical Requirements

**TR-2.2.1.1**: The system SHALL use an LLM trained on HS classification requirements to identify gaps.

**TR-2.2.1.2**: The refinement process SHALL complete within 2 seconds.

**TR-2.2.1.3**: The system SHALL maintain a knowledge base of mandatory attributes by product category.

#### 2.2.3 Example

```
User Input: "shirt"

System Analysis:
- Missing: Material composition
- Missing: Gender specification
- Missing: Knit/woven type
- Missing: Sleeve length

Suggested Refinement: "Men's woven cotton shirt, long sleeve, 100% cotton"

Explanation: "HS classification for garments requires material composition (cotton), 
gender (men's), construction type (woven), and sleeve length (long sleeve) to determine 
the correct heading under Chapter 62."
```

### 2.3 Feature: Multilingual Input/Output

#### 2.3.1 Functional Requirements

**FR-2.3.1.1**: The system SHALL accept product descriptions in any language.

**FR-2.3.1.2**: The system SHALL detect the input language automatically.

**FR-2.3.1.3**: The system SHALL translate the description to English before classification.

**FR-2.3.1.4**: The system SHALL translate the final rationale and compliance notes back to the user's native language.

**FR-2.3.1.5**: The system SHALL support at least the following languages:
- English (primary)
- Spanish
- Chinese (Simplified and Traditional)
- French
- German
- Japanese
- Portuguese
- Arabic

**FR-2.3.1.6**: The system SHALL preserve technical terms and HS-specific terminology during translation.

#### 2.3.2 Technical Requirements

**TR-2.3.1.1**: The system SHALL use a multilingual LLM or translation service with domain-specific training.

**TR-2.3.1.2**: Translation SHALL maintain accuracy for technical and trade terminology.

**TR-2.3.1.3**: The translation process SHALL add no more than 1 second to the total response time.

#### 2.3.3 Example

```
User Input (Spanish): "cámara digital electrónica con lente intercambiable"

System Processing:
1. Language detected: Spanish
2. Translated to English: "Electronic digital camera with interchangeable lens"
3. Classification performed
4. Rationale generated in English
5. Rationale translated to Spanish

Output (Spanish): "El código 8525.80 fue seleccionado porque su descripción 'cámara 
digital electrónica con lente intercambiable' coincide con los criterios del Capítulo 
8525, específicamente 'Cámaras digitales y videocámaras digitales'..."
```

---

## 3. Regulatory and Compliance Summary

### 3.1 Overview

Once an HS code is selected, users need to check tariffs and restrictions. GenAI can condense complex legal text into actionable information using Retrieval-Augmented Generation (RAG).

### 3.2 Feature: Customized Compliance Summarization

#### 3.2.1 Functional Requirements

**FR-3.2.1.1**: The system SHALL provide an instant compliance summary for the final predicted HS code.

**FR-3.2.1.2**: The summary SHALL include country-specific information based on user selection or default destination.

**FR-3.2.1.3**: The summary SHALL include the following components:
- **Duties and Taxes**: Applicable tariff rates
- **Required Permits**: Necessary import/export permits (e.g., "Requires an FDA import permit for Chapter 30 goods")
- **Restrictions**: Trade restrictions or embargoes
- **Documentation**: Required customs documentation
- **Risk Flags**: High-risk classifications based on current trade restrictions or customs scrutiny

**FR-3.2.1.4**: The system SHALL highlight time-sensitive information (e.g., temporary restrictions, seasonal tariffs).

**FR-3.2.1.5**: The system SHALL provide source citations for regulatory information.

**FR-3.2.1.6**: The system SHALL update compliance information in real-time or near-real-time.

#### 3.2.2 Technical Requirements

**TR-3.2.1.1**: The system SHALL implement RAG (Retrieval-Augmented Generation) architecture.

**TR-3.2.1.2**: The system SHALL maintain a database of country-specific tariffs and regulations.

**TR-3.2.1.3**: The database SHALL be updated regularly (minimum: weekly) from official sources.

**TR-3.2.1.4**: The system SHALL use vector embeddings for semantic search of regulatory documents.

**TR-3.2.1.5**: The compliance summary generation SHALL complete within 5 seconds.

**TR-3.2.1.6**: The system SHALL support at least the top 20 trading countries initially.

#### 3.2.3 Data Sources

The system SHALL integrate with or maintain data from:
- World Customs Organization (WCO) publications
- National customs authorities (e.g., CBP, HMRC, EU customs)
- Trade agreement databases (e.g., USMCA, EU trade agreements)
- Regulatory agency databases (FDA, USDA, etc.)

#### 3.2.4 Example Output

```
HS Code: 3004.90.90
Destination: United States

Compliance Summary:

📋 Required Permits:
- FDA import permit required (Chapter 30 - Pharmaceutical products)
- DEA registration may be required for controlled substances

💰 Duties and Taxes:
- General tariff rate: 6.5%
- Additional fees may apply based on value

⚠️ Risk Flags:
- HIGH RISK: This classification is subject to increased customs scrutiny
- Recent changes in classification rules (effective Jan 2024)

📄 Required Documentation:
- Commercial invoice
- Packing list
- Certificate of Analysis (for pharmaceutical products)
- FDA Form 2877

🔗 Sources:
- FDA Import Regulations (21 CFR Part 1)
- HTSUS Chapter 30 Notes
- Updated: 2024-01-15
```

---

## 4. Continuous Knowledge Integration

### 4.1 Overview

The HS system is updated every five years, with interim changes. GenAI can simplify the model maintenance process by automatically detecting and integrating rule changes.

### 4.2 Feature: Automated Rule Change Detection

#### 4.2.1 Functional Requirements

**FR-4.2.1.1**: The system SHALL monitor official WCO (World Customs Organization) publications for rule changes.

**FR-4.2.1.2**: The system SHALL monitor national customs circulars for country-specific changes.

**FR-4.2.1.3**: The system SHALL automatically detect and classify rule changes (e.g., new headings, modified criteria, deleted codes).

**FR-4.2.1.4**: The system SHALL automatically draft training data augmentation examples based on rule changes.

**FR-4.2.1.5**: The system SHALL flag existing product descriptions that need re-evaluation under new rules.

**FR-4.2.1.6**: The system SHALL generate a summary report of detected changes for review by domain experts.

**FR-4.2.1.7**: The system SHALL prioritize changes by impact (high/medium/low).

#### 4.2.2 Technical Requirements

**TR-4.2.1.1**: The system SHALL implement automated document monitoring (web scraping, RSS feeds, API integration).

**TR-4.2.1.2**: The system SHALL use an LLM to extract and classify changes from official documents.

**TR-4.2.1.3**: The system SHALL maintain a versioned history of rule changes.

**TR-4.2.1.4**: The system SHALL run monitoring processes on a scheduled basis (minimum: daily).

**TR-4.2.1.5**: The system SHALL generate synthetic training examples that reflect new rules.

**TR-4.2.1.6**: The system SHALL integrate with the model retraining pipeline.

#### 4.2.3 Change Classification

The system SHALL classify changes into the following categories:

1. **New Heading**: Addition of a new HS heading
2. **Modified Criteria**: Changes to existing heading descriptions
3. **Deleted Code**: Removal of an HS code
4. **Split Code**: One code divided into multiple codes
5. **Merged Code**: Multiple codes combined into one
6. **Clarification**: Official interpretation changes

#### 4.2.4 Example Workflow

```
1. System monitors WCO website daily
2. Detects new publication: "HS 2027 Amendment Circular No. 15"
3. LLM extracts changes:
   - New heading: 8471.95 (AI-enabled portable computers)
   - Modified: 8471.30 criteria updated (weight limit changed from 10kg to 12kg)
4. System generates training examples:
   - "AI-enabled laptop with neural processing unit, 11kg" → 8471.95.00
   - "Portable computer with touchscreen, 11.5kg" → 8471.30.00 (updated criteria)
5. System flags existing predictions that may be affected
6. System generates impact report for review
7. Domain expert reviews and approves
8. Model retraining pipeline triggered
```

---

## 5. API Requirements

### 5.1 New Endpoints

#### 5.1.1 POST /predict/with-rationale

**Purpose**: Get HS code prediction with GenAI-generated rationale

**Request**:
```json
{
  "item_description": "portable computer",
  "top_n": 3,
  "include_rationale": true
}
```

**Response**:
```json
{
  "predictions": [
    {
      "hscode": "8471.30.00",
      "confidence": 0.95,
      "rationale": "Code 8471.30 was selected because..."
    }
  ]
}
```

#### 5.1.2 POST /predict/clarify

**Purpose**: Interactive clarification for ambiguous descriptions

**Request**:
```json
{
  "item_description": "plastic tubes",
  "session_id": "optional-session-id"
}
```

**Response**:
```json
{
  "needs_clarification": true,
  "questions": [
    "Are the tubes flexible or rigid?",
    "What is their internal diameter?"
  ],
  "session_id": "generated-session-id"
}
```

#### 5.1.3 POST /predict/refine

**Purpose**: Auto-correct and enhance product descriptions

**Request**:
```json
{
  "item_description": "shirt",
  "target_language": "en"
}
```

**Response**:
```json
{
  "original": "shirt",
  "refined": "Men's woven cotton shirt, long sleeve, 100% cotton",
  "suggestions": [
    {
      "field": "material",
      "reason": "Required for Chapter 62 classification"
    }
  ]
}
```

#### 5.1.4 POST /compliance/summary

**Purpose**: Get compliance summary for an HS code

**Request**:
```json
{
  "hscode": "3004.90.90",
  "destination_country": "US",
  "origin_country": "CN"
}
```

**Response**:
```json
{
  "hscode": "3004.90.90",
  "duties": {
    "rate": 6.5,
    "currency": "USD"
  },
  "permits": ["FDA import permit"],
  "risk_flags": ["HIGH RISK"],
  "documentation": ["Commercial invoice", "Certificate of Analysis"],
  "sources": ["FDA Import Regulations (21 CFR Part 1)"]
}
```

#### 5.1.5 GET /monitoring/changes

**Purpose**: Get detected rule changes (admin endpoint)

**Response**:
```json
{
  "changes": [
    {
      "id": "change-001",
      "type": "Modified Criteria",
      "hscode": "8471.30",
      "description": "Weight limit changed from 10kg to 12kg",
      "impact": "high",
      "date_detected": "2024-01-15",
      "affected_predictions": 150
    }
  ]
}
```

### 5.2 Enhanced Existing Endpoints

#### 5.2.1 POST /predict (Enhanced)

The existing `/predict` endpoint SHALL support optional GenAI features:

**Request**:
```json
{
  "item_description": "portable computer",
  "language": "es",
  "include_rationale": true,
  "include_compliance": true,
  "destination_country": "US"
}
```

---

## 6. Non-Functional Requirements

### 6.1 Performance Requirements

**NFR-6.1.1**: Prediction with rationale SHALL complete within 5 seconds (95th percentile).

**NFR-6.1.2**: Clarification questions SHALL be generated within 2 seconds.

**NFR-6.1.3**: Description refinement SHALL complete within 2 seconds.

**NFR-6.1.4**: Compliance summary SHALL be generated within 5 seconds.

**NFR-6.1.5**: The system SHALL support at least 100 concurrent requests.

### 6.2 Reliability Requirements

**NFR-6.2.1**: The system SHALL maintain 99.5% uptime.

**NFR-6.2.2**: The system SHALL gracefully degrade if LLM services are unavailable (fallback to basic predictions).

**NFR-6.2.3**: The system SHALL implement retry logic for external LLM API calls.

### 6.3 Security Requirements

**NFR-6.3.1**: All API endpoints SHALL require authentication (API keys or OAuth).

**NFR-6.3.2**: User input SHALL be sanitized before sending to LLM services.

**NFR-6.3.3**: The system SHALL not log or store sensitive product information beyond what is necessary.

**NFR-6.3.4**: Compliance data SHALL be encrypted at rest and in transit.

### 6.4 Scalability Requirements

**NFR-6.4.1**: The system SHALL scale horizontally to handle increased load.

**NFR-6.4.2**: LLM API calls SHALL be rate-limited and queued to manage costs.

**NFR-6.4.3**: The system SHALL implement caching for frequently requested predictions and rationales.

### 6.5 Cost Requirements

**NFR-6.5.1**: The system SHALL optimize LLM API usage to minimize costs (e.g., prompt optimization, caching).

**NFR-6.5.2**: The system SHALL provide cost tracking and alerts for LLM usage.

---

## 7. Implementation Phases

### Phase 1: Foundation (Weeks 1-4)
- Set up LLM integration infrastructure
- Implement basic prediction rationale generator
- Create API endpoints for rationale generation
- Testing and validation

### Phase 2: Input Enhancement (Weeks 5-8)
- Implement description refinement feature
- Add multilingual support
- Create clarification workflow
- Integration testing

### Phase 3: Compliance (Weeks 9-12)
- Set up RAG infrastructure
- Integrate compliance data sources
- Implement compliance summary generation
- Data validation and accuracy testing

### Phase 4: Automation (Weeks 13-16)
- Implement rule change monitoring
- Create automated training data generation
- Build impact analysis system
- Integration with retraining pipeline

### Phase 5: Optimization (Weeks 17-20)
- Performance optimization
- Caching implementation
- Cost optimization
- Production deployment

---

## 8. Success Metrics

### 8.1 User Experience Metrics
- **User Trust Score**: Measured through surveys (target: >80% trust in predictions)
- **Clarification Success Rate**: % of ambiguous inputs successfully resolved (target: >90%)
- **Description Quality Improvement**: % of inputs refined before classification (target: >70%)

### 8.2 Accuracy Metrics
- **Prediction Accuracy**: Maintain or improve current accuracy with rationale
- **Compliance Accuracy**: % of compliance summaries verified as correct (target: >95%)
- **Translation Accuracy**: BLEU score for multilingual translations (target: >0.85)

### 8.3 Operational Metrics
- **Rule Change Detection Rate**: % of official changes detected within 24 hours (target: >95%)
- **System Uptime**: Target 99.5%
- **Average Response Time**: Target <3 seconds for 95th percentile

### 8.4 Cost Metrics
- **LLM API Cost per Prediction**: Target <$0.10 per prediction with all features
- **Cost per Compliance Summary**: Target <$0.05 per summary

---

## 9. Dependencies and Assumptions

### 9.1 External Dependencies
- LLM API access (OpenAI, Anthropic, or self-hosted alternative)
- Translation service (if not included in LLM)
- Regulatory data sources (WCO, national customs authorities)
- Vector database for RAG (e.g., Pinecone, Weaviate, or self-hosted)

### 9.2 Assumptions
- LLM APIs will remain available and cost-effective
- Regulatory data sources will provide machine-readable updates
- Users will provide feedback to improve clarification questions
- Domain experts will review and validate automated rule change detections

### 9.3 Risks and Mitigations
- **Risk**: LLM API costs exceed budget
  - **Mitigation**: Implement aggressive caching, optimize prompts, consider self-hosted models
- **Risk**: Regulatory data not available in machine-readable format
  - **Mitigation**: Manual data entry pipeline, partnerships with data providers
- **Risk**: LLM generates inaccurate rationales
  - **Mitigation**: Human-in-the-loop validation, confidence thresholds, user feedback integration

---

## 10. Glossary

- **HS Code**: Harmonized System Code - international standard for classifying traded products
- **LLM**: Large Language Model - AI model capable of understanding and generating human-like text
- **RAG**: Retrieval-Augmented Generation - technique combining information retrieval with LLM generation
- **WCO**: World Customs Organization - international organization maintaining the HS system
- **TF-IDF**: Term Frequency-Inverse Document Frequency - text feature extraction method
- **Rationale**: Explanation of why a specific HS code was selected
- **Clarification**: Interactive process to gather missing information from users
- **Compliance Summary**: Actionable information about tariffs, permits, and restrictions

---

## 11. Appendices

### Appendix A: HS Code Structure
- 6-digit: International level (WCO)
- 8-digit: National level (country-specific)
- 10-digit: Statistical level (country-specific)

### Appendix B: Example HS Chapters
- Chapter 30: Pharmaceutical products
- Chapter 62: Articles of apparel and clothing accessories
- Chapter 84: Nuclear reactors, machinery and mechanical appliances
- Chapter 85: Electrical machinery and equipment

### Appendix C: Regulatory Data Sources
- WCO: https://www.wcoomd.org
- US Customs: https://www.cbp.gov
- EU Customs: https://ec.europa.eu/taxation_customs

---

**Document Status**: Draft for Review  
**Next Review Date**: TBD  
**Approved By**: TBD

