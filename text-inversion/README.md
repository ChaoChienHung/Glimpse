# Text / RAG Embedding Inversion (Reserved)

Reserved module for future **text and RAG vector-store embedding privacy** experiments (e.g., Vec2Text inversion audits, quantization / differential-privacy noise vs. retrieval utility tradeoffs).

Planned scope:
- Measure reconstruction leakage from dense text embeddings (sentence-transformers / OpenAI-style vectors)
- Compare protection schemes (dimensionality reduction, scalar quantization, calibrated Gaussian DP noise) on retrieval recall vs. token-level recovery
