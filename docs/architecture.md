# Architecture
```mermaid
flowchart TD
  A[User prompt or document] --> B[Preprocessing]
  B --> R[Rules] --> H[Hybrid engine]
  B --> M[TF-IDF models] --> H
  B --> L[LLM API, optional] --> H
  H --> D[Dashboard and history]
  E[Dataset] --> T[Train and evaluate] --> M
  T --> P[Reports] --> D
```
