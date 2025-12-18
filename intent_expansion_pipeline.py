"""
Intent Expansion Pipeline for Conversational AI
==============================================

This pipeline analyzes customer messages to identify missing or split-worthy intents
in a two-level intent hierarchy (Primary + Secondary).

Key Features:
- Scalable architecture (handles hundreds to thousands of messages)
- Embedding-based semantic clustering
- LLM-powered intent proposal with guardrails
- Quantitative and qualitative justification
- Robust fallbacks and error handling
"""

import json
import os
import re
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, asdict
from pathlib import Path
try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    print("Warning: NumPy not available. Some features will be limited.")
from datetime import datetime

# LLM imports - using OpenAI as default (can be swapped)
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("Warning: OpenAI not available. Install with: pip install openai")

# Embedding imports
try:
    from sentence_transformers import SentenceTransformer
    EMBEDDINGS_AVAILABLE = True
except ImportError:
    EMBEDDINGS_AVAILABLE = False
    print("Warning: SentenceTransformers not available. Install with: pip install sentence-transformers")

# Clustering
try:
    from sklearn.cluster import DBSCAN
    from sklearn.metrics import silhouette_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: scikit-learn not available. Install with: pip install scikit-learn")


@dataclass
class IntentProposal:
    """Represents a proposed new or refined intent"""
    level: str  # 'primary' or 'secondary'
    name: str
    id: str
    description: str
    parent_primary_id: Optional[str] = None  # For secondary intents
    rationale: str = ""
    quantitative_evidence: Dict = None
    qualitative_evidence: List[str] = None
    confidence_score: float = 0.0
    sample_messages: List[str] = None
    
    def __post_init__(self):
        if self.quantitative_evidence is None:
            self.quantitative_evidence = {}
        if self.qualitative_evidence is None:
            self.qualitative_evidence = []
        if self.sample_messages is None:
            self.sample_messages = []


@dataclass
class MessageAnalysis:
    """Analysis result for a single message"""
    message: str
    history: str
    current_intent_primary: Optional[str] = None
    current_intent_secondary: Optional[str] = None
    embedding: Optional[np.ndarray] = None
    cluster_id: Optional[int] = None
    confidence: float = 0.0
    suggested_intent: Optional[str] = None


class IntentExpansionPipeline:
    """
    Main pipeline for intent expansion analysis
    """
    
    def __init__(self, 
                 api_key: Optional[str] = None,
                 model: str = "gpt-4o-mini",
                 embedding_model: str = "all-MiniLM-L6-v2",
                 min_cluster_size: int = 3,
                 similarity_threshold: float = 0.7):
        """
        Initialize the pipeline
        
        Args:
            api_key: OpenAI API key (or set OPENAI_API_KEY env var)
            model: LLM model to use
            embedding_model: Sentence transformer model for embeddings
            min_cluster_size: Minimum messages in a cluster to consider
            similarity_threshold: Threshold for semantic similarity
        """
        self.model = model
        self.min_cluster_size = min_cluster_size
        self.similarity_threshold = similarity_threshold
        
        # Initialize LLM client
        if OPENAI_AVAILABLE:
            self.llm_client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        else:
            self.llm_client = None
            print("Warning: LLM client not available. Some features will be limited.")
        
        # Initialize embedding model
        if EMBEDDINGS_AVAILABLE:
            print(f"Loading embedding model: {embedding_model}...")
            self.embedding_model = SentenceTransformer(embedding_model)
        else:
            self.embedding_model = None
            print("Warning: Embedding model not available. Using fallback methods.")
        
        # Data storage
        self.intent_mapper = None
        self.messages = []
        self.message_analyses = []
        self.intent_proposals = []
        
    def load_data(self, data_path: str):
        """Load intent mapper and customer messages from JSON"""
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.intent_mapper = data.get('intent_mapper', [])
        self.prompt_template = data.get('prompt_for_classification', '')
        raw_messages = data.get('customer_messages', [])
        
        # Process messages
        self.messages = []
        for msg in raw_messages:
            self.messages.append({
                'history': msg.get('history', ''),
                'current_message': msg.get('current_human_message', '')
            })
        
        print(f"Loaded {len(self.intent_mapper)} primary intents")
        print(f"Loaded {len(self.messages)} customer messages")
        
        return self
    
    def _get_all_secondary_intents(self) -> Dict[str, Dict]:
        """Extract all secondary intents with their primary parents"""
        secondary_map = {}
        for primary in self.intent_mapper:
            for secondary in primary.get('secondary_intents', []):
                secondary_map[secondary['id']] = {
                    'id': secondary['id'],
                    'name': secondary['name'],
                    'description': secondary['description'],
                    'primary_id': primary['primary_intent_id'],
                    'primary_name': primary['primary_intent_name']
                }
        return secondary_map
    
    def _preprocess_message(self, text: str) -> str:
        """Clean and preprocess message text"""
        if not text:
            return ""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text.strip())
        # Remove URLs (keep domain context)
        text = re.sub(r'http\S+', '[URL]', text)
        return text
    
    def generate_embeddings(self):
        """Generate embeddings for all messages"""
        if not self.embedding_model:
            print("Warning: Embedding model not available. Skipping embedding generation.")
            return
        
        print("Generating embeddings for messages...")
        texts = []
        for msg in self.messages:
            # Combine history and current message for context
            combined = f"{msg['history']} {msg['current_message']}"
            texts.append(self._preprocess_message(combined))
        
        embeddings = self.embedding_model.encode(texts, show_progress_bar=True)
        
        # Store in analyses
        self.message_analyses = []
        for i, msg in enumerate(self.messages):
            analysis = MessageAnalysis(
                message=msg['current_message'],
                history=msg['history'],
                embedding=embeddings[i]
            )
            self.message_analyses.append(analysis)
        
        print(f"Generated embeddings for {len(self.message_analyses)} messages")
    
    def cluster_messages(self, eps: float = 0.5, min_samples: int = 3):
        """
        Cluster messages using DBSCAN based on semantic similarity
        
        Args:
            eps: Maximum distance between samples in a cluster
            min_samples: Minimum samples in a cluster
        """
        if not self.message_analyses or not any(a.embedding is not None for a in self.message_analyses):
            print("Warning: No embeddings available. Skipping clustering.")
            return
        
        if not SKLEARN_AVAILABLE:
            print("Warning: scikit-learn not available. Using simple similarity-based grouping.")
            self._simple_clustering()
            return
        
        print("Clustering messages...")
        embeddings = np.array([a.embedding for a in self.message_analyses])
        
        # Normalize embeddings
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings_norm = embeddings / (norms + 1e-8)
        
        # DBSCAN clustering
        clusterer = DBSCAN(eps=eps, min_samples=min_samples, metric='cosine')
        cluster_labels = clusterer.fit_predict(embeddings_norm)
        
        # Assign cluster IDs
        for i, label in enumerate(cluster_labels):
            self.message_analyses[i].cluster_id = int(label) if label >= 0 else -1
        
        # Statistics
        n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
        n_noise = list(cluster_labels).count(-1)
        print(f"Found {n_clusters} clusters, {n_noise} noise points")
        
        return cluster_labels
    
    def _simple_clustering(self):
        """Fallback clustering using cosine similarity"""
        print("Using simple similarity-based clustering...")
        embeddings = np.array([a.embedding for a in self.message_analyses])
        
        # Normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings_norm = embeddings / (norms + 1e-8)
        
        cluster_id = 0
        assigned = set()
        
        for i in range(len(self.message_analyses)):
            if i in assigned:
                continue
            
            # Find similar messages
            similarities = np.dot(embeddings_norm, embeddings_norm[i])
            similar_indices = np.where(similarities >= self.similarity_threshold)[0]
            
            if len(similar_indices) >= self.min_cluster_size:
                for idx in similar_indices:
                    if idx not in assigned:
                        self.message_analyses[idx].cluster_id = cluster_id
                        assigned.add(idx)
                cluster_id += 1
            else:
                self.message_analyses[i].cluster_id = -1
        
        print(f"Created {cluster_id} clusters")
    
    def analyze_intent_coverage(self):
        """Analyze how well current intents cover the messages"""
        if not self.llm_client:
            print("Warning: LLM not available. Skipping intent coverage analysis.")
            return
        
        print("Analyzing intent coverage...")
        
        # Get all secondary intents
        secondary_intents = self._get_all_secondary_intents()
        
        # Build intent classification prompt
        intent_list = []
        for primary in self.intent_mapper:
            primary_name = primary['primary_intent_name']
            for secondary in primary.get('secondary_intents', []):
                intent_list.append(
                    f"Primary: {primary_name} | Secondary: {secondary['name']} ({secondary['id']}) - {secondary['description']}"
                )
        
        intent_text = "\n".join(intent_list)
        
        # Analyze messages in batches
        batch_size = 10
        for i in range(0, len(self.message_analyses), batch_size):
            batch = self.message_analyses[i:i+batch_size]
            self._classify_batch(batch, intent_text)
    
    def _classify_batch(self, batch: List[MessageAnalysis], intent_text: str):
        """Classify a batch of messages using LLM"""
        for analysis in batch:
            prompt = f"""You are analyzing customer messages for intent classification.

Available Intents:
{intent_text}

Customer Message: {analysis.message}
Conversation History: {analysis.history[:500] if analysis.history else "None"}

Classify this message into the most appropriate primary and secondary intent.
Respond in JSON format:
{{
    "primary_id": "...",
    "secondary_id": "...",
    "confidence": 0.0-1.0,
    "reasoning": "..."
}}"""
            
            try:
                response = self.llm_client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    max_tokens=200
                )
                
                result = json.loads(response.choices[0].message.content)
                analysis.current_intent_primary = result.get('primary_id')
                analysis.current_intent_secondary = result.get('secondary_id')
                analysis.confidence = result.get('confidence', 0.5)
                
            except Exception as e:
                print(f"Error classifying message: {e}")
                analysis.confidence = 0.0
    
    def identify_intent_gaps(self):
        """Identify gaps in intent coverage and propose new intents"""
        print("Identifying intent gaps...")
        
        # Group messages by cluster
        cluster_groups = defaultdict(list)
        for analysis in self.message_analyses:
            if analysis.cluster_id is not None and analysis.cluster_id >= 0:
                cluster_groups[analysis.cluster_id].append(analysis)
        
        # Analyze each significant cluster
        proposals = []
        for cluster_id, messages in cluster_groups.items():
            if len(messages) < self.min_cluster_size:
                continue
            
            # Analyze cluster for intent gap
            proposal = self._analyze_cluster_for_intent(cluster_id, messages)
            if proposal:
                proposals.append(proposal)
        
        # Also analyze low-confidence classifications
        low_confidence = [a for a in self.message_analyses 
                         if a.confidence < 0.6 and a.current_intent_secondary]
        if len(low_confidence) >= self.min_cluster_size:
            proposal = self._analyze_low_confidence_messages(low_confidence)
            if proposal:
                proposals.append(proposal)
        
        self.intent_proposals = proposals
        return proposals
    
    def _analyze_cluster_for_intent(self, cluster_id: int, messages: List[MessageAnalysis]) -> Optional[IntentProposal]:
        """Analyze a cluster to determine if it represents a new intent"""
        if not self.llm_client:
            return None
        
        # Get sample messages
        sample_messages = [m.message for m in messages[:10]]
        message_text = "\n".join([f"- {msg}" for msg in sample_messages])
        
        # Get current intents
        secondary_intents = self._get_all_secondary_intents()
        intent_summary = "\n".join([
            f"- {si['name']}: {si['description']}" 
            for si in secondary_intents.values()
        ])
        
        prompt = f"""Analyze this cluster of {len(messages)} similar customer messages:

Messages:
{message_text}

Current Secondary Intents:
{intent_summary}

Determine if these messages represent:
1. A new secondary intent that doesn't exist
2. A split of an existing intent (too broad)
3. Messages that fit existing intents but need better classification

Respond in JSON:
{{
    "needs_new_intent": true/false,
    "needs_split": true/false,
    "proposed_intent": {{
        "name": "...",
        "id": "...",
        "description": "...",
        "parent_primary": "primary_intent_id"
    }},
    "rationale": "...",
    "quantitative_evidence": {{
        "message_count": {len(messages)},
        "percentage_of_total": ...,
        "distinct_patterns": ...
    }},
    "sample_patterns": ["pattern1", "pattern2"]
}}"""
        
        try:
            response = self.llm_client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=500
            )
            
            result = json.loads(response.choices[0].message.content)
            
            if result.get('needs_new_intent') or result.get('needs_split'):
                proposal = IntentProposal(
                    level='secondary',
                    name=result['proposed_intent']['name'],
                    id=result['proposed_intent']['id'],
                    description=result['proposed_intent']['description'],
                    parent_primary_id=result['proposed_intent']['parent_primary'],
                    rationale=result.get('rationale', ''),
                    quantitative_evidence=result.get('quantitative_evidence', {}),
                    qualitative_evidence=result.get('sample_patterns', []),
                    confidence_score=min(len(messages) / 50.0, 1.0),  # Higher confidence for larger clusters
                    sample_messages=sample_messages[:5]
                )
                return proposal
        except Exception as e:
            print(f"Error analyzing cluster {cluster_id}: {e}")
        
        return None
    
    def _analyze_low_confidence_messages(self, messages: List[MessageAnalysis]) -> Optional[IntentProposal]:
        """Analyze messages with low classification confidence"""
        # Similar to cluster analysis but for low-confidence cases
        return self._analyze_cluster_for_intent(-2, messages)
    
    def apply_guardrails(self):
        """Apply guardrails to prevent over-fragmentation"""
        print("Applying guardrails to intent proposals...")
        
        filtered_proposals = []
        secondary_intents = self._get_all_secondary_intents()
        
        for proposal in self.intent_proposals:
            # Guardrail 1: Check if intent already exists (similar name/description)
            if self._intent_already_exists(proposal, secondary_intents):
                print(f"Filtered out: {proposal.name} - too similar to existing intent")
                continue
            
            # Guardrail 2: Minimum message threshold
            msg_count = proposal.quantitative_evidence.get('message_count', 0)
            if msg_count < self.min_cluster_size:
                print(f"Filtered out: {proposal.name} - insufficient messages ({msg_count})")
                continue
            
            # Guardrail 3: Confidence threshold
            if proposal.confidence_score < 0.3:
                print(f"Filtered out: {proposal.name} - low confidence ({proposal.confidence_score:.2f})")
                continue
            
            # Guardrail 4: Check for semantic overlap with existing intents
            if self._has_high_overlap(proposal, secondary_intents):
                print(f"Filtered out: {proposal.name} - high overlap with existing intent")
                continue
            
            filtered_proposals.append(proposal)
        
        self.intent_proposals = filtered_proposals
        print(f"After guardrails: {len(self.intent_proposals)} proposals remain")
    
    def _intent_already_exists(self, proposal: IntentProposal, existing: Dict) -> bool:
        """Check if proposed intent is too similar to existing one"""
        proposal_lower = proposal.name.lower()
        proposal_desc_lower = proposal.description.lower()
        
        for existing_intent in existing.values():
            existing_name = existing_intent['name'].lower()
            existing_desc = existing_intent['description'].lower()
            
            # Check name similarity
            if proposal_lower in existing_name or existing_name in proposal_lower:
                return True
            
            # Check description overlap
            words_proposal = set(proposal_desc_lower.split())
            words_existing = set(existing_desc.split())
            overlap = len(words_proposal & words_existing) / max(len(words_proposal), 1)
            if overlap > 0.6:
                return True
        
        return False
    
    def _has_high_overlap(self, proposal: IntentProposal, existing: Dict) -> bool:
        """Check semantic overlap using embeddings if available"""
        if not self.embedding_model:
            return False
        
        proposal_text = f"{proposal.name} {proposal.description}"
        proposal_emb = self.embedding_model.encode([proposal_text])[0]
        
        for existing_intent in existing.values():
            existing_text = f"{existing_intent['name']} {existing_intent['description']}"
            existing_emb = self.embedding_model.encode([existing_text])[0]
            
            similarity = np.dot(proposal_emb, existing_emb) / (
                np.linalg.norm(proposal_emb) * np.linalg.norm(existing_emb)
            )
            
            if similarity > 0.85:  # High similarity threshold
                return True
        
        return False
    
    def generate_metrics(self) -> Dict:
        """Generate quantitative metrics about the analysis"""
        metrics = {
            'total_messages': len(self.messages),
            'total_clusters': len(set(a.cluster_id for a in self.message_analyses if a.cluster_id and a.cluster_id >= 0)),
            'unclustered_messages': sum(1 for a in self.message_analyses if a.cluster_id == -1),
            'proposed_intents': len(self.intent_proposals),
            'current_primary_intents': len(self.intent_mapper),
            'current_secondary_intents': sum(len(p.get('secondary_intents', [])) for p in self.intent_mapper),
        }
        
        # Coverage metrics
        if self.message_analyses:
            confidences = [a.confidence for a in self.message_analyses if a.confidence > 0]
            if confidences:
                avg_confidence = (sum(confidences) / len(confidences)) if not NUMPY_AVAILABLE else float(np.mean(confidences))
                metrics['average_classification_confidence'] = float(avg_confidence)
            
            low_confidence_count = sum(1 for a in self.message_analyses if a.confidence < 0.6)
            metrics['low_confidence_messages'] = low_confidence_count
            metrics['low_confidence_percentage'] = (low_confidence_count / len(self.message_analyses)) * 100
        
        return metrics
    
    def run_full_pipeline(self):
        """Execute the complete analysis pipeline"""
        print("=" * 60)
        print("INTENT EXPANSION PIPELINE")
        print("=" * 60)
        
        # Step 1: Generate embeddings
        self.generate_embeddings()
        
        # Step 2: Cluster messages
        self.cluster_messages()
        
        # Step 3: Analyze intent coverage
        self.analyze_intent_coverage()
        
        # Step 4: Identify gaps
        proposals = self.identify_intent_gaps()
        
        # Step 5: Apply guardrails
        self.apply_guardrails()
        
        # Step 6: Generate metrics
        metrics = self.generate_metrics()
        
        print("\n" + "=" * 60)
        print("PIPELINE COMPLETE")
        print("=" * 60)
        print(f"\nMetrics: {json.dumps(metrics, indent=2)}")
        print(f"\nProposed Intents: {len(self.intent_proposals)}")
        
        return {
            'proposals': self.intent_proposals,
            'metrics': metrics
        }
    
    def save_results(self, output_path: str = "intent_expansion_results.json"):
        """Save analysis results to JSON"""
        results = {
            'timestamp': datetime.now().isoformat(),
            'metrics': self.generate_metrics(),
            'proposals': [asdict(p) for p in self.intent_proposals],
            'sample_analyses': [
                {
                    'message': a.message,
                    'cluster_id': a.cluster_id,
                    'confidence': a.confidence,
                    'current_intent': f"{a.current_intent_primary}/{a.current_intent_secondary}"
                }
                for a in self.message_analyses[:50]  # Sample
            ]
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\nResults saved to: {output_path}")


def main():
    """Main execution function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Intent Expansion Pipeline')
    parser.add_argument('--input', type=str, default='inputs_for_assignment.json',
                       help='Input JSON file path')
    parser.add_argument('--output', type=str, default='intent_expansion_results.json',
                       help='Output JSON file path')
    parser.add_argument('--api-key', type=str, default=None,
                       help='OpenAI API key (or set OPENAI_API_KEY env var)')
    parser.add_argument('--model', type=str, default='gpt-4o-mini',
                       help='LLM model to use')
    parser.add_argument('--skip-llm', action='store_true',
                       help='Skip LLM-based analysis (faster, less accurate)')
    parser.add_argument('--no-embeddings', action='store_true',
                       help='Skip embedding generation (useful for quick validation)')
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = IntentExpansionPipeline(
        api_key=args.api_key,
        model=args.model
    )
    
    # Load data
    if not os.path.exists(args.input):
        fallback_path = 'message.json'
        if os.path.exists(fallback_path):
            print(f"Warning: Input file not found: {args.input}. Using fallback: {fallback_path}")
            args.input = fallback_path
        else:
            print(f"Error: Input file not found: {args.input}")
            return
    
    pipeline.load_data(args.input)

    # Optional: disable embeddings entirely
    if args.no_embeddings:
        pipeline.embedding_model = None
    
    # Run pipeline
    if args.skip_llm:
        print("Running without LLM analysis...")
        pipeline.generate_embeddings()
        pipeline.cluster_messages()
    else:
        results = pipeline.run_full_pipeline()
    
    # Save results
    pipeline.save_results(args.output)
    
    # Print summary
    print("\n" + "=" * 60)
    print("INTENT PROPOSALS SUMMARY")
    print("=" * 60)
    for i, proposal in enumerate(pipeline.intent_proposals, 1):
        print(f"\n{i}. {proposal.name} ({proposal.id})")
        print(f"   Level: {proposal.level}")
        print(f"   Parent: {proposal.parent_primary_id}")
        print(f"   Description: {proposal.description}")
        print(f"   Confidence: {proposal.confidence_score:.2f}")
        print(f"   Rationale: {proposal.rationale[:200]}...")
        print(f"   Evidence: {proposal.quantitative_evidence}")


if __name__ == "__main__":
    main()
