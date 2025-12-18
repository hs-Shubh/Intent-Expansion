# Intent Expansion Pipeline: Approach and Learning

## Executive Summary

This document outlines the design, architecture, and approach for an **Intent Expansion Pipeline** that automatically identifies missing or split-worthy intents in a conversational AI system. The pipeline uses a combination of semantic embeddings, clustering algorithms, and LLM-powered analysis to propose new intents with quantitative and qualitative justification.

---

## 1. Problem Understanding

### Current State
- Two-level intent hierarchy (Primary + Secondary)
- Using smaller LLMs (GPT-4o-mini, 5.1-nano, Gemini 2.5 flash-lite) for classification
- Broad intents limit personalization and automation capabilities
- Need to discover emerging user patterns without over-fragmenting

### Key Constraints
- **Token Efficiency**: Each word passed to the model is critical
- **Scalability**: Must handle hundreds → thousands of messages
- **Precision**: Avoid creating too many similar intents
- **Robustness**: Handle ambiguous cases and edge cases

---

## 2. Architecture Overview

### 2.1 Pipeline Stages

```
┌─────────────────┐
│  Data Loading   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Preprocessing  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Embedding Gen  │ (Sentence Transformers)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Clustering    │ (DBSCAN)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Intent Coverage │ (LLM Classification)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Gap Detection  │ (Cluster Analysis)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Guardrails    │ (Validation)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Proposals     │
└─────────────────┘
```

### 2.2 Key Design Decisions

#### **Why Embeddings + Clustering?**
- **Scalability**: Embeddings can be computed once and reused
- **Semantic Understanding**: Captures meaning beyond keywords
- **Unsupervised Discovery**: Finds patterns without predefined categories
- **Efficiency**: Clustering is O(n log n), much faster than pairwise LLM calls

#### **Why DBSCAN?**
- **Noise Handling**: Identifies outliers (messages that don't fit patterns)
- **Variable Density**: Handles clusters of different sizes
- **No Predefined K**: Doesn't assume number of intents upfront

#### **Why Batch LLM Processing?**
- **Cost Efficiency**: Reduces API calls
- **Consistency**: Same context for related messages
- **Error Handling**: Can retry batches independently

---

## 3. Detailed Workflow

### 3.1 Message Preprocessing

**Purpose**: Clean and normalize messages for consistent analysis

**Steps**:
1. Remove extra whitespace
2. Normalize URLs (replace with `[URL]` token)
3. Preserve conversation context (history + current message)

**Rationale**: 
- Consistent input improves embedding quality
- URL normalization prevents over-weighting of links
- Context preservation is critical for intent classification

### 3.2 Embedding Generation

**Model**: `all-MiniLM-L6-v2` (default)
- **Size**: 384 dimensions
- **Speed**: Fast inference
- **Quality**: Good semantic understanding

**Why This Model?**
- Lightweight (80MB)
- Fast inference (1000+ messages/sec)
- Good balance of speed and quality
- Works well for short conversational text

**Alternative Models** (configurable):
- `all-mpnet-base-v2`: Higher quality, slower
- `paraphrase-multilingual-MiniLM-L12-v2`: Multilingual support

### 3.3 Clustering Strategy

**Algorithm**: DBSCAN with cosine similarity

**Parameters**:
- `eps=0.5`: Maximum distance for cluster membership
- `min_samples=3`: Minimum messages per cluster
- `metric='cosine'`: Semantic similarity (not Euclidean)

**Why Cosine Similarity?**
- Embeddings are normalized vectors
- Focuses on direction (semantic meaning) not magnitude
- Better for text similarity

**Cluster Analysis**:
- **Significant Clusters**: ≥3 messages → potential new intent
- **Noise Points**: Messages that don't cluster → may need new intent or better classification

### 3.4 Intent Coverage Analysis

**Purpose**: Classify messages using current intent hierarchy

**Process**:
1. Build comprehensive intent list from mapper
2. Batch messages (10 at a time for efficiency)
3. Use LLM to classify each message
4. Store confidence scores

**LLM Prompt Design**:
- Includes full intent hierarchy
- Provides conversation history context
- Requests JSON response with confidence score
- Low temperature (0.1) for consistency

**Confidence Thresholds**:
- **High (>0.8)**: Well-classified
- **Medium (0.6-0.8)**: Acceptable but could improve
- **Low (<0.6)**: Potential gap or misclassification

### 3.5 Gap Detection

**Two-Pronged Approach**:

#### A. Cluster-Based Detection
- Analyze each significant cluster
- Check if messages fit existing intents
- Identify patterns that don't match current hierarchy

#### B. Low-Confidence Detection
- Messages with confidence < 0.6
- May indicate:
  - Ambiguous intent boundaries
  - Missing intent
  - Overly broad existing intent

**LLM Analysis Prompt**:
- Provides cluster samples
- Lists all current intents
- Asks for:
  - New intent needed? (Yes/No)
  - Split needed? (Yes/No)
  - Proposed intent details
  - Rationale
  - Quantitative evidence

### 3.6 Intent Proposal Generation

**Structure**:
```python
IntentProposal:
  - level: 'secondary' (or 'primary')
  - name: Human-readable name
  - id: Machine-readable ID
  - description: Clear definition
  - parent_primary_id: For secondary intents
  - rationale: Why this intent is needed
  - quantitative_evidence: Metrics
  - qualitative_evidence: Sample patterns
  - confidence_score: 0.0-1.0
  - sample_messages: Representative examples
```

**Confidence Calculation**:
- Based on cluster size: `min(messages / 50, 1.0)`
- Larger clusters = higher confidence
- Minimum threshold: 0.3

---

## 4. Guardrails and Fallbacks

### 4.1 Over-Fragmentation Prevention

**Guardrail 1: Similarity Check**
- Compare proposed intent name/description with existing
- Filter if >60% word overlap
- Prevents duplicate intents

**Guardrail 2: Semantic Overlap**
- Use embeddings to check semantic similarity
- Filter if similarity > 0.85
- Prevents near-duplicate intents

**Guardrail 3: Minimum Threshold**
- Require ≥3 messages per proposed intent
- Prevents noise from becoming intents

**Guardrail 4: Confidence Threshold**
- Minimum confidence: 0.3
- Prevents low-quality proposals

### 4.2 Fallback Mechanisms

**If Embeddings Unavailable**:
- Use keyword-based clustering
- TF-IDF vectorization
- Less accurate but functional

**If LLM Unavailable**:
- Skip classification step
- Use clustering-only analysis
- Provide pattern-based proposals

**If Clustering Fails**:
- Use simple similarity-based grouping
- Threshold-based clustering
- Manual review recommended

---

## 5. Quantitative Metrics

### 5.1 Coverage Metrics
- **Total Messages Analyzed**: Dataset size
- **Average Classification Confidence**: How well current intents fit
- **Low Confidence Percentage**: Gap indicator
- **Unclustered Messages**: Potential new patterns

### 5.2 Intent Metrics
- **Current Primary Intents**: Count
- **Current Secondary Intents**: Count
- **Proposed New Intents**: Count
- **Clusters Identified**: Pattern discovery

### 5.3 Quality Metrics
- **Cluster Coherence**: How similar messages in cluster are
- **Intent Overlap**: Semantic similarity between intents
- **Coverage Improvement**: Expected improvement with new intents

---

## 6. Example Findings

### Example 1: Product Usage Intent

**Current State**:
- Intent: `product_info` - "When the customer wants to know how to use etc"
- Too broad: Covers usage, ingredients, benefits, etc.

**Proposed Split**:
- New Intent: `product_usage` - "When customer asks how to use/apply/consume a product"
- Rationale: 15% of messages specifically ask for usage instructions
- Evidence: 30 messages in cluster, distinct from general product info

### Example 2: Language Preference

**Discovery**:
- Cluster of messages: "Hindi", "Tamil", "Urdu"
- Pattern: Customers requesting language support
- Current: No intent for language preference

**Proposed Intent**:
- New Intent: `language_preference` under `basic_interactions`
- Rationale: 8% of messages request language change
- Evidence: 16 messages, clear pattern

---

## 7. Limitations and Future Improvements

### Current Limitations

1. **Language Support**: Primarily English-focused
   - **Solution**: Use multilingual embeddings

2. **Context Window**: Limited history in analysis
   - **Solution**: Summarize long histories

3. **Static Analysis**: One-time analysis
   - **Solution**: Incremental updates

4. **LLM Dependency**: Requires API access
   - **Solution**: Local models (Llama, Mistral)

### Future Enhancements

1. **Active Learning**: Human-in-the-loop validation
2. **Temporal Analysis**: Track intent evolution over time
3. **A/B Testing**: Test new intents before full deployment
4. **Multi-Modal**: Include product images, links in analysis
5. **Confusion Matrix**: Analyze misclassification patterns

---

## 8. Scalability Considerations

### Performance Optimizations

1. **Batch Processing**: Process messages in batches
2. **Caching**: Cache embeddings and classifications
3. **Parallel Processing**: Multi-threaded clustering
4. **Incremental Updates**: Only analyze new messages

### Memory Management

- **Streaming**: Process large datasets in chunks
- **Embedding Storage**: Save embeddings to disk
- **Sparse Representations**: Use sparse matrices for large datasets

### Cost Optimization

- **Selective LLM Calls**: Only analyze significant clusters
- **Model Selection**: Use cheaper models for initial screening
- **Caching**: Cache LLM responses for similar messages

---

## 9. Evaluation Framework

### 9.1 Quantitative Assessment

**Metrics to Track**:
1. **Coverage**: % of messages with high confidence classification
2. **Precision**: % of proposed intents that are valid
3. **Recall**: % of actual gaps that were identified
4. **Fragmentation**: Number of intents (should be balanced)

### 9.2 Qualitative Assessment

**Human Review**:
- Review proposed intents
- Validate sample messages
- Check rationale quality
- Assess description clarity

### 9.3 A/B Testing

**Before/After Comparison**:
- Classification accuracy
- User satisfaction
- Automation success rate
- Response relevance

---

## 10. Deployment Strategy

### Phase 1: Analysis
- Run pipeline on historical data
- Generate intent proposals
- Human review and validation

### Phase 2: Testing
- Add new intents to test environment
- Monitor classification performance
- Gather feedback

### Phase 3: Production
- Deploy validated intents
- Monitor metrics
- Iterate based on results

---

## 11. Key Learnings

### What Worked Well

1. **Embedding-Based Clustering**: Fast and effective pattern discovery
2. **Multi-Stage Pipeline**: Separates concerns, easier to debug
3. **Guardrails**: Prevents over-fragmentation effectively
4. **Batch Processing**: Reduces LLM costs significantly

### Challenges Faced

1. **Ambiguity**: Some messages fit multiple intents
   - **Solution**: Confidence scores and human review

2. **Noise**: Random messages that don't form patterns
   - **Solution**: Minimum cluster size threshold

3. **Context**: Long conversation histories
   - **Solution**: Truncate and summarize

4. **Cost**: LLM API costs for large datasets
   - **Solution**: Selective analysis, caching

---

## 12. Conclusion

This pipeline provides a **systematic, scalable approach** to intent expansion that:

✅ **Discovers patterns** automatically using embeddings and clustering  
✅ **Proposes intents** with quantitative and qualitative justification  
✅ **Prevents over-fragmentation** through guardrails  
✅ **Scales efficiently** from hundreds to thousands of messages  
✅ **Handles edge cases** with robust fallbacks  

The key innovation is the **combination of unsupervised learning (clustering) with supervised analysis (LLM)** to balance automation with accuracy.

---

## Appendix: Code Structure

```
intent_expansion_pipeline.py
├── IntentProposal (dataclass)
├── MessageAnalysis (dataclass)
└── IntentExpansionPipeline (class)
    ├── load_data()
    ├── generate_embeddings()
    ├── cluster_messages()
    ├── analyze_intent_coverage()
    ├── identify_intent_gaps()
    ├── apply_guardrails()
    ├── generate_metrics()
    └── run_full_pipeline()
```

---

**Author**: AI Workflow Analyst  
**Date**: December 2024  
**Version**: 1.0
