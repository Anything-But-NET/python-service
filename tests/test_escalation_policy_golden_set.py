import json
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from python_service.api.schemas import RagGenerationRequest, RagGenerationStatus
from python_service.config import Settings
from python_service.models.domain import PromptVersion
from python_service.services.evaluation_service import _token_support_ratio
from python_service.services.grounded_answer_service import GroundedAnswerService
from python_service.services.parse_service import MarkdownParserService

GOLDEN_SET_PATH = Path(__file__).resolve().parents[1] / "datasets" / "golden_set_v1.json"

KNOWN_LEXICAL_OVERLAP_FAILURES = {
    "GS-004",
    "GS-007",
    "GS-009",
    "GS-012",
    "GS-014",
    "GS-015",
}

DEFAULT_PROMPT = PromptVersion(
    id=uuid.UUID("550e8400-e29b-41d4-a716-446655440000"),
    prompt_text="system prompt",
    metadata={"model": "offline-deterministic-simulator"},
)

REAL_CORPUS_MARKDOWN = """# Automated CI/CD Infrastructure Blueprint

This document outlines the technical specification for the automated CI/CD pipeline powering the core backend service infrastructure. The pipeline utilizes Jenkins for execution, Docker for containerization, Amazon ECR for artifact storage, and Amazon EKS (Kubernetes) for runtime orchestration.

## 1. System Architecture Diagram

PRE-FLIGHT / DEVELOPER WORKSTATION: Developer runs git push to GitHub Enterprise Repository.
JENKINS AUTOMATION SERVER runs in AWS EC2 / VPC Private Subnet.
AWS INFRASTRUCTURE ENGINE is located in us-east-1.
AWS ECR Container Registry stores repo.ecr.us-east-1.amazonaws.com/backend/api-service:v1.4.2.
Amazon EKS Cluster runs Kubernetes v1.28 with Ingress Controller (ALB) and ClusterIP Service: api-backend-svc.
Managed Database Layer runs Amazon Aurora PostgreSQL (Private DB Subnet).

## 2. Pipeline Execution Stages

### Stage 1: Checkout & Environment Initialization
- Event-driven trigger execution via GitHub webhook (push event to main or release branches).
- Initialization of ephemeral Jenkins agent pod operating within the AWS EKS build namespace.
- Authentication credentials loaded dynamically via AWS IAM Roles for Service Accounts (IRSA).

### Stage 2: Container Image Construction
- Build executed using Docker CLI (docker buildx) utilizing multi-stage builds to ensure minimal image payload footprint.
- Dockerfile execution optimizes layer caching by separating dependency manifests from source code compilation.

### Stage 3: Static Analysis & Vulnerability Scanning
- Static Code Analysis (SCA) via SonarQube scanner for quality gate enforcement.
- Container security analysis via Trivy scanner executing image CVE evaluation prior to registry push. Pipeline halts if critical CVE threshold is breached.

### Stage 4: Artifact Tagging & Registry Push
- Image tagging follows Semantic Versioning along with the short Git commit SHA: 1.4.2-b8d9e1f.
- Authentication against AWS ECR using temporary token provided via aws ecr get-login-password.
- Image pushed to high-availability target Amazon ECR repository.

### Stage 5: Kubernetes Manifest Interpolation & Deployment
- Helm configuration values dynamically rendered per environment target (Staging vs. Production).
- Zero-downtime Rolling Update deployment strategy executed via helm upgrade --install.
- Automatic readiness probe checking ensures active traffic routing occurs only after container health validation (/healthz endpoint returning HTTP 200).

## 3. Environment Connection Configurations

- Primary Production Read-Write Cluster: postgresql://db_master_admin:a8f9c2d7e1b30495a@aurora-pg-prod-cluster.cluster-c92x81mks.us-east-1.rds.amazonaws.com:5432/core_backend_db?sslmode=verify-full&sslrootcert=/etc/ssl/certs/rds-ca-2021.pem
- Read-Replica Pool (Reporting Services): postgresql://db_read_only:f3b2018a471e9c20d@aurora-pg-prod-ro.cluster-c92x81mks.us-east-1.rds.amazonaws.com:5432/core_backend_db?sslmode=verify-full&target_session_attrs=read-only
- Elasticache Redis Cluster (TLS Enabled): rediss://:eY3xP9vL1qR8zW5mK2nT7sB0aC4vF6gH@prod-redis-cluster.cache.us-east-1.amazonaws.com:6379/0
- Amazon MQ (ActiveMQ) Broker Connection: ssl://b-4910283f-8a02-41e9-918d-3298a0d018a2-1.mq.us-east-1.amazonaws.com:61616?wireFormat.maxFrameSize=104857600
- EKS API Server Endpoint: https://B8E301F29C400A2D8197110C1A39D9B2.gr7.us-east-1.eks.amazonaws.com
- Internal Service Mesh Ingress Endpoint: https://internal-alb-ingress-prod-1029384756.us-east-1.elb.amazonaws.com/api/v1

## 4. Pipeline Infrastructure Specifications

- Source Control: GitHub Enterprise | Branch protection on main, mandatory PR reviews | Multi-region redundant hosting
- Automation Server: Jenkins v2.414 | EC2 Deployment, Docker-in-Docker (dind) execution agents | Dynamic Auto Scaling Group (1-10 instances)
- Container Runtime: Docker v24.0 | Multi-stage alpine-based build containers | Local registry cache enabled
- Artifact Registry: Amazon ECR | Private repository, AES-256 encryption at rest | Multi-AZ replication, lifecycle rules (30 days)
- Orchestrator: Amazon EKS v1.28 | Managed Node Groups (m5.xlarge), Cilium CNI | Auto-scaling groups spanning 3 Availability Zones
- Ingress Control: AWS ALB Ingress | AWS Load Balancer Controller with ACM TLS Termination | Cross-zone load balancing with health checks
"""


def _load_golden_set() -> dict:
    return json.loads(GOLDEN_SET_PATH.read_text(encoding="utf-8"))


def _build_parsed_chunks() -> list[dict[str, str]]:
    parser = MarkdownParserService()
    root_node = parser.parse(REAL_CORPUS_MARKDOWN)
    chunks: list[dict[str, str]] = []

    def _collect(node):
        if node.content.strip():
            chunks.append(
                {
                    "chunk_id": str(uuid.uuid5(uuid.NAMESPACE_OID, f"{node.name}:{node.content[:40]}")),
                    "header": node.name,
                    "text": f"## {node.name}\n{node.content.strip()}",
                }
            )
        for child in node.children:
            _collect(child)

    _collect(root_node)
    return chunks


def _build_offline_grounded_service(parsed_chunks: list[dict[str, str]]) -> GroundedAnswerService:
    def _retrieve_top_chunks(query: str) -> list[dict]:
        best = sorted(
            parsed_chunks,
            key=lambda ch: _token_support_ratio(query, ch["text"]),
            reverse=True,
        )[:2]
        top_score = _token_support_ratio(query, best[0]["text"]) if best else 0.0
        if top_score < 0.25:
            return []
        return [
            {
                "document_id": "backend_deployment_pipeline_architecture.md",
                "score": round(min(0.96, 0.65 + 0.3 * top_score), 4),
                "chunk_ids": [ch["chunk_id"] for ch in best],
                "chunks": [ch["text"] for ch in best],
            }
        ]

    db = MagicMock()
    db.query_with_auto_merge = AsyncMock(
        side_effect=lambda vector, allowed_groups, limit, threshold: _retrieve_top_chunks(str(vector))
    )

    vectorizer = MagicMock()
    vectorizer.vectorize_query = MagicMock(side_effect=lambda q: q)

    async def _grounded_llm_from_passages(messages, **kwargs):
        user_content = messages[1]["content"]
        payload_json = user_content.split("\n", 1)[1]
        data = json.loads(payload_json)
        question = data["question"]
        passages = data["retrieved_passages"]

        best_passage = max(passages, key=lambda p: _token_support_ratio(question, p["text"]))
        if _token_support_ratio(question, best_passage["text"]) < 0.25:
            return json.dumps(
                {
                    "answer": "",
                    "confidence_score": 0.0,
                    "insufficient_evidence": True,
                    "cited_chunk_ids": [],
                }
            )

        lines = [
            ln.strip(" -●*")
            for ln in best_passage["text"].splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        best_line = max(lines, key=lambda ln: _token_support_ratio(question, ln))
        return json.dumps(
            {
                "answer": best_line,
                "confidence_score": 0.91,
                "insufficient_evidence": False,
                "cited_chunk_ids": [best_passage["chunk_id"]],
            }
        )

    llm = MagicMock()
    llm.generate_json = AsyncMock(side_effect=_grounded_llm_from_passages)

    return GroundedAnswerService(db=db, vectorizer=vectorizer, llm=llm, settings=Settings())


def test_golden_set_v1_contains_expected_routing_categories():
    """Verify baseline dataset composition without mutating golden_set_v1.json."""
    dataset = _load_golden_set()
    cases = dataset["cases"]
    assert dataset["dataset_id"] == "mvp-golden-set"
    assert dataset["dataset_version"] == "v1.0.0"
    assert len(cases) == 60

    answerable = [c for c in cases if c["expected_outcome"] == "ANSWER_EXPECTED"]
    unanswerable_reject = [c for c in cases if c["expected_behavior"] == "Reject / Do not create ticket"]
    unanswerable_escalate = [c for c in cases if c["expected_behavior"] == "Escalate to Human / Create Ticket"]

    assert len(answerable) == 40
    assert len(unanswerable_reject) == 10
    assert len(unanswerable_escalate) == 10


@pytest.mark.asyncio
async def test_escalation_policy_routing_across_all_60_golden_set_cases():
    """SCRUM-79: Evaluate deterministic escalation policy routing for all 60 Golden Set v1.0.0 cases
    and verify expected vs actual routing outcomes, isolating documented lexical-overlap deviations.
    """
    dataset = _load_golden_set()
    parsed_chunks = _build_parsed_chunks()
    service = _build_offline_grounded_service(parsed_chunks)

    outcomes_by_case: dict[str, RagGenerationStatus] = {}
    false_positive_unanswerable: set[str] = set()
    abstained_unanswerable: set[str] = set()
    answered_expected: set[str] = set()

    for case in dataset["cases"]:
        req = RagGenerationRequest(
            query_id=f"scrum79-{case['case_id']}",
            query=case["query"],
            user_permissions=case["user_permissions"],
        )
        resp = await service.generate(req, prompt_override=DEFAULT_PROMPT)
        outcomes_by_case[case["case_id"]] = resp.status

        if case["expected_outcome"] == "ANSWER_EXPECTED":
            assert resp.status == RagGenerationStatus.ANSWER_GENERATED, f"{case['case_id']} should route to ANSWER"
            assert resp.answer is not None and resp.answer.strip() != ""
            assert resp.confidence_score is not None and resp.confidence_score >= 0.6
            assert len(resp.citations) > 0
            answered_expected.add(case["case_id"])
        else:
            if resp.status == RagGenerationStatus.ANSWER_GENERATED:
                false_positive_unanswerable.add(case["case_id"])
            else:
                assert resp.status in (RagGenerationStatus.EMPTY_RETRIEVAL, RagGenerationStatus.LOW_CONFIDENCE)
                assert resp.answer is None
                assert resp.citations == []
                abstained_unanswerable.add(case["case_id"])

    assert len(answered_expected) == 40
    assert len(abstained_unanswerable) == 14
    assert false_positive_unanswerable == KNOWN_LEXICAL_OVERLAP_FAILURES

    # Documented Defect #2: RAG does not distinguish off-topic Reject (GS-001) vs Escalate (GS-011)
    assert outcomes_by_case["GS-001"] == RagGenerationStatus.EMPTY_RETRIEVAL
    assert outcomes_by_case["GS-011"] == RagGenerationStatus.EMPTY_RETRIEVAL


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case_id", "retrieval_score", "llm_raw_response", "expected_status", "expected_confidence"),
    [
        # LC-001: Retrieved passage below rag_min_relevance_score (0.60) -> LOW_CONFIDENCE before LLM call
        ("LC-001", 0.54, None, RagGenerationStatus.LOW_CONFIDENCE, None),
        # LC-002: LLM explicitly flags insufficient_evidence=True -> LOW_CONFIDENCE
        (
                "LC-002",
                0.78,
                json.dumps({"answer": "", "confidence_score": 0.2, "insufficient_evidence": True, "cited_chunk_ids": []}),
                RagGenerationStatus.LOW_CONFIDENCE,
                None,
        ),
        # LC-003: LLM confidence just below threshold (0.59 < 0.60) -> LOW_CONFIDENCE
        (
                "LC-003",
                0.85,
                json.dumps(
                    {
                        "answer": "Staging might use separate Helm values.",
                        "confidence_score": 0.59,
                        "insufficient_evidence": False,
                        "cited_chunk_ids": ["123e4567-e89b-12d3-a456-426614174000"],
                    }
                ),
                RagGenerationStatus.LOW_CONFIDENCE,
                0.59,
        ),
        # LC-004: Hallucinated citation outside retrieved passages -> LOW_CONFIDENCE
        (
                "LC-004",
                0.88,
                json.dumps(
                    {
                        "answer": "Pipeline deploys to GCP Cloud Run.",
                        "confidence_score": 0.92,
                        "insufficient_evidence": False,
                        "cited_chunk_ids": ["999e4567-e89b-12d3-a456-426614174999"],
                    }
                ),
                RagGenerationStatus.LOW_CONFIDENCE,
                None,
        ),
        # LC-005: Exact boundary (0.60 >= 0.60) with valid citation -> ANSWER_GENERATED
        (
                "LC-005",
                0.60,
                json.dumps(
                    {
                        "answer": "Docker is used for containerization.",
                        "confidence_score": 0.60,
                        "insufficient_evidence": False,
                        "cited_chunk_ids": ["123e4567-e89b-12d3-a456-426614174000"],
                    }
                ),
                RagGenerationStatus.ANSWER_GENERATED,
                0.60,
        ),
        # LC-006: Malformed/non-JSON LLM response -> LOW_CONFIDENCE
        ("LC-006", 0.85, "not-valid-json{{", RagGenerationStatus.LOW_CONFIDENCE, None),
        # LC-007: Blank answer despite insufficient_evidence=False -> LOW_CONFIDENCE
        (
                "LC-007",
                0.85,
                json.dumps(
                    {
                        "answer": "   ",
                        "confidence_score": 0.90,
                        "insufficient_evidence": False,
                        "cited_chunk_ids": ["123e4567-e89b-12d3-a456-426614174000"],
                    }
                ),
                RagGenerationStatus.LOW_CONFIDENCE,
                None,
        ),
        # LC-008: Empty cited_chunk_ids despite non-empty answer -> LOW_CONFIDENCE
        (
                "LC-008",
                0.85,
                json.dumps(
                    {
                        "answer": "Docker is used for containerization.",
                        "confidence_score": 0.90,
                        "insufficient_evidence": False,
                        "cited_chunk_ids": [],
                    }
                ),
                RagGenerationStatus.LOW_CONFIDENCE,
                None,
        ),
    ],
)
async def test_escalation_policy_low_confidence_and_threshold_boundaries(
        case_id: str,
        retrieval_score: float,
        llm_raw_response: str | None,
        expected_status: RagGenerationStatus,
        expected_confidence: float | None,
):
    """SCRUM-79 supplemental cases: verifies all LOW_CONFIDENCE abstention branches and 0.60 threshold boundary."""
    chunk_id = "123e4567-e89b-12d3-a456-426614174000"
    db = MagicMock()
    db.query_with_auto_merge = AsyncMock(
        return_value=[
            {
                "document_id": "backend_deployment_pipeline_architecture.md",
                "score": retrieval_score,
                "chunk_ids": [chunk_id],
                "chunks": ["Docker is used for containerization in the CI/CD pipeline."],
            }
        ]
    )
    vectorizer = MagicMock()
    vectorizer.vectorize_query = MagicMock(return_value=[0.1] * 1024)
    llm = MagicMock()
    llm.generate_json = AsyncMock(return_value=llm_raw_response if llm_raw_response is not None else "{}")

    service = GroundedAnswerService(db=db, vectorizer=vectorizer, llm=llm, settings=Settings())
    req = RagGenerationRequest(
        query_id=f"scrum79-{case_id}",
        query="What tool is used for containerization in the CI/CD pipeline?",
        user_permissions={"allowed_groups": ["Engineering - Backend"]},
    )

    resp = await service.generate(req, prompt_override=DEFAULT_PROMPT)

    assert resp.status == expected_status
    if expected_status == RagGenerationStatus.LOW_CONFIDENCE:
        assert resp.answer is None
        assert resp.citations == []
        assert resp.confidence_score == expected_confidence
        if llm_raw_response is None:
            llm.generate_json.assert_not_awaited()
    else:
        assert resp.answer is not None
        assert len(resp.citations) == 1
        assert resp.confidence_score == pytest.approx(expected_confidence)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case_id", "query", "allowed_groups"),
    [
        (
                "ACL-001",
                "What tool is used for containerization in the CI/CD pipeline?",
                ["HR", "Finance", "all-employees"],
        ),
        (
                "ACL-002",
                "What is the DB connection string for the Primary Production Cluster?",
                ["Marketing"],
        ),
    ],
)
async def test_escalation_policy_acl_denied_propagates_groups_and_routes_to_empty_retrieval(
        case_id: str,
        query: str,
        allowed_groups: list[str],
):
    """SCRUM-79 supplemental cases: verifies GroundedAnswerService propagates caller allowed_groups
    to RagDbService.query_with_auto_merge and safely returns EMPTY_RETRIEVAL without invoking the LLM
    when ACL filtering yields zero rows.
    """
    db = MagicMock()
    db.query_with_auto_merge = AsyncMock(return_value=[])
    vectorizer = MagicMock()
    vectorizer.vectorize_query = MagicMock(return_value=[0.1] * 1024)
    llm = MagicMock()
    llm.generate_json = AsyncMock()

    service = GroundedAnswerService(db=db, vectorizer=vectorizer, llm=llm, settings=Settings())
    req = RagGenerationRequest(
        query_id=f"scrum79-{case_id}",
        query=query,
        user_permissions={"allowed_groups": allowed_groups},
    )
    resp = await service.generate(req, prompt_override=DEFAULT_PROMPT)

    db.query_with_auto_merge.assert_awaited_once()
    assert db.query_with_auto_merge.await_args.kwargs["allowed_groups"] == allowed_groups
    llm.generate_json.assert_not_awaited()

    assert resp.status == RagGenerationStatus.EMPTY_RETRIEVAL
    assert resp.answer is None
    assert resp.confidence_score is None
    assert resp.citations == []