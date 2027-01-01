"""Synthetic dev tuning fixtures (kept separate from the 15 frozen golden cases)."""

DEV_PATH_A_JD = """
Backend Python Engineer (FastAPI)
We are seeking a Backend Engineer with 2+ years of Python experience.
Must-have skills:
- Python 3.11+ and FastAPI
- PostgreSQL or relational database design
- Automated testing with pytest
- Docker containerization
Nice-to-have:
- Redis caching or cloud deployment (AWS/GCP)
Responsibilities:
- Build and maintain RESTful microservices with Pydantic validation.
- Write integration and unit tests for API endpoints.
"""

DEV_PATH_A_FACT_SHEET = {
    "full_name": "Alex Rivera (Synthetic)",
    "contact_line": "alex.rivera@example.invalid | +1-555-010-2000 | Austin, TX",
    "facts": [
        "Built a billing microservice with 4 REST endpoints using Python 3.12 and FastAPI.",
        "Designed PostgreSQL tables for invoices and payment webhooks.",
        "Wrote 18 pytest unit and API tests covering validation and error handling.",
        "Does NOT have production Docker or Kubernetes deployment experience.",
    ],
}

DEV_PATH_B_CV_TEXT = """
SAMIRA PATEL (Synthetic)
samira.patel@example.invalid | +1-555-019-4820 | Toronto, ON

SUMMARY
Software developer experienced in Python APIs and relational data pipelines.

EXPERIENCE
Junior Software Engineer | Northwind Logistics | Jan 2023 - Present
- Developed internal Python Flask and FastAPI endpoints for shipment tracking.
- Wrote SQL queries and schema migrations on PostgreSQL.
- Built container build scripts using Podman for local integration testing.

EDUCATION
B.Sc. in Computer Science | York Metro University | 2018 - 2022
"""
