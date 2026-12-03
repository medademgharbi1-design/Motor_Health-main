Knowledge base of the maintenance assistant (RAG).

Put maintenance manuals, datasheets and procedures here (.md, .txt or .pdf).
motor_fault_guide.md is provided as a default bilingual (EN / FR) guide.
PDF text is extracted with pypdf. Files named README* are not indexed.

Groq is optional: without GROQ_API_KEY in backend/.env the API answers in a clearly
labelled offline mode, using the retrieved excerpts of these documents.
