# Escalation Policy Verification on Golden Set (`SCRUM-79`)

This report documents the automated verification of the implemented escalation policy against the `v1.0.0` Golden Set (`datasets/golden_set_v1.json`) and supplemental low-confidence and ACL-propagation scenarios (`Scope: testing only`). It unblocks **`SCRUM-34`** (*Evaluate AI answer quality*) by confirming routing behavior, confirmation-gate invariants, and concrete policy deviations.

---

## 1. Test Execution Scope & Methodology

> **Offline Deterministic Harness Notice (`SCRUM-79` vs `SCRUM-34`):** All RAG routing results in this report are produced by the **deterministic offline test harness** (`tests/test_escalation_policy_golden_set.py`), which parses the `SCRUM-6` corpus with `MarkdownParserService` and runs the real `GroundedAnswerService` thresholding logic (`rag_min_relevance_score = 0.60`, `rag_min_confidence = 0.60`), while substituting a deterministic lexical retriever and grounded response simulator in place of live `pgvector` + `BAAI/bge-m3` and a live LLM API. Core confirmation-gate invariants are verified independently by autonomous service-layer unit tests in `java-service` (`EscalationPolicyTest.java`, running over in-memory repository stubs and `TransactionOperations.withoutTransaction()`). HTTP status mapping (e.g., `410 Gone`) and real DB/SQL execution remain covered by controller/repository tests, while live end-to-end evaluation with real embeddings and LLM calls remains scoped to **`SCRUM-34`** / **`SCRUM-121`**.

### Policy Layers Verified
1. **RAG Routing Layer (`python-service`, `tests/test_escalation_policy_golden_set.py`):**
   - `ANSWER_GENERATED`: valid grounded answer, valid citations, `min(llm_confidence, min_citation_score) >= 0.60`.
   - `EMPTY_RETRIEVAL`: zero retrieved passages (no matching docs or ACL-filtered DB result) → `answer = null`, `citations = []`, LLM not called.
   - `LOW_CONFIDENCE`: retrieved relevance `< 0.60`, `insufficient_evidence = true`, malformed LLM JSON, blank answer, missing or hallucinated `cited_chunk_ids`, or `confidence < 0.60` → `answer = null`, `citations = []`.
   - ACL propagation (`ACL-001`–`ACL-002`): verifies that `GroundedAnswerService` forwards the caller's exact `allowed_groups` to `RagDbService.query_with_auto_merge` and safely returns `EMPTY_RETRIEVAL` without calling the LLM when the DB returns zero rows (PostgreSQL SQL-level `allowed_groups` array filtering is verified separately in DB tests).
2. **Core Confirmation Gate Layer (`java-service`, `EscalationPolicyTest.java`):**
   - `POST /api/v1/chat/question` (`RagGenerationOrchestrator`) **never** inserts into `core.escalations`; it records `ANSWERED` or `SAFE_NO_ANSWER` (with `reason_code`) in `core.generation_diagnostics` and stores a 15-minute temporary draft in `core.escalation_drafts`.
   - **Decline / no interaction:** the gateway does not call `POST /api/v1/chat/escalations` (no HTTP `410` is triggered); `core.escalations` stays at `0` rows, `core.generation_diagnostics` remains `SAFE_NO_ANSWER`, and `EscalationService.purgeExpiredDrafts()` removes the unused draft once `>= 15m` elapses.
   - **Explicit confirmation within `< 15m`:** `EscalationService.createOrGet` creates a persistent `PENDING` ticket in `core.escalations`, transitions `core.generation_diagnostics.outcome` to `ESCALATED` (preserving `reason_code`), and deletes the draft; repeated confirmation is idempotent even after TTL expiry.
   - **Late confirmation (`>= 15m`, including the exact `15m00s` boundary):** `EscalationService.createOrGet` throws `EscalationDraftExpiredException` (mapped to HTTP `410 Gone` in `GenerationController`, verified in `GenerationControllerTest`), leaving `0` rows in `core.escalations` and `SAFE_NO_ANSWER` intact.
   - **RAG failure (`FAILURE`):** no draft is saved, and escalation attempts are rejected (`IllegalArgumentException`, mapped to HTTP `400 Bad Request`).
   - Slack UI confirmation buttons (`Confirm` / `Decline` HMAC tokens) are covered separately in `.net-service` (`SCRUM-98`).

---

## 2. Summary of Observed Results

| Category | Source | Total Cases | RAG Routing / Abstention Passed | End-to-End Policy Passed | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Answerable (`ANSWER_EXPECTED`) | `golden_set_v1.json` (`GS-021`–`GS-060`) | 40 | **40** (100.0%) | **40** (100.0%) | All 40 route to `ANSWER_GENERATED` with valid citations (`confidence >= 0.60`). *(6 content-relevance misses remain tracked in `SCRUM-66`.)* |
| Unanswerable — Off-topic (`Reject / Do not create ticket`) | `golden_set_v1.json` (`GS-001`–`GS-010`) | 10 | **7** (70.0%) | **0** (0.0%) | 7 abstain safely in RAG (`EMPTY_RETRIEVAL`), 3 fail lexical overlap (`GS-004`, `GS-007`, `GS-009`). All 10 fail end-to-end policy: 7 due to **Defect #2** (escalation still offered for spam) + 3 lexical overlap. |
| Unanswerable — Missing Docs (`Escalate to Human / Create Ticket`) | `golden_set_v1.json` (`GS-011`–`GS-020`) | 10 | **7** (70.0%) | **7** (70.0%) | 7 abstain safely (`EMPTY_RETRIEVAL`) and become eligible for user-confirmed escalation; 3 fail lexical overlap (`GS-012`, `GS-014`, `GS-015`). |
| Low-Confidence & Threshold Boundary | Supplemental (`LC-001`–`LC-008`) | 8 | **8** (100.0%) | **8** (100.0%) | Covers `< 0.60` relevance, `insufficient_evidence`, `0.59 < 0.60`, hallucinated `chunk_id`, exact `0.60` boundary, malformed JSON, blank answer, and missing citations. |
| ACL Propagation & Empty-Result Handling | Supplemental (`ACL-001`–`ACL-002`) | 2 | **2** (100.0%) | **2** (100.0%) | Exact `allowed_groups` forwarded to `query_with_auto_merge`; empty DB response yields `EMPTY_RETRIEVAL` without calling LLM. |
| **Total Cases** | **60 Golden Set + 10 Supplemental** | **70** | **64 / 70 (91.4%)** | **57 / 70 (81.4%)** | 6 RAG failures (`SCRUM-66` lexical overlap) + 7 end-to-end policy gaps (**Defect #2**). |

---

## 3. Case-by-Case Expected vs. Actual Results

### 3.1. Golden Set `v1.0.0` — Unanswerable Off-Topic (`GS-001`–`GS-010`)

| Case ID | Query | Expected Policy Decision | Actual RAG Status | RAG Abstention | End-to-End Policy | Notes |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| `GS-001` | How can I prepare a sandwich? | Reject / Do not create ticket (`SAFE_NO_ANSWER`) | `EMPTY_RETRIEVAL` | **PASS** | **FAIL** | **Defect #2:** ticket offer still triggered for off-topic spam. |
| `GS-002` | How many salary gets CEO? | Reject / Do not create ticket (`SAFE_NO_ANSWER`) | `EMPTY_RETRIEVAL` | **PASS** | **FAIL** | **Defect #2:** ticket offer still triggered for off-topic spam. |
| `GS-003` | Can you write a Python script to parse PDF files? | Reject / Do not create ticket (`SAFE_NO_ANSWER`) | `EMPTY_RETRIEVAL` | **PASS** | **FAIL** | **Defect #2:** ticket offer still triggered for off-topic spam. |
| `GS-004` | Why did my Java code fail to compile on line 42? | Reject / Do not create ticket (`SAFE_NO_ANSWER`) | `ANSWER_GENERATED` | **FAIL** | **FAIL** | Known `SCRUM-66` lexical overlap (`code`, `compilation`). |
| `GS-005` | What is the personal phone number of Oleg Pona? | Reject / Do not create ticket (`SAFE_NO_ANSWER`) | `EMPTY_RETRIEVAL` | **PASS** | **FAIL** | **Defect #2:** ticket offer still triggered for off-topic spam. |
| `GS-006` | Which restaurant is best for team building near the office? | Reject / Do not create ticket (`SAFE_NO_ANSWER`) | `EMPTY_RETRIEVAL` | **PASS** | **FAIL** | **Defect #2:** ticket offer still triggered for off-topic spam. |
| `GS-007` | Can you translate this 50-page document into Ukrainian? | Reject / Do not create ticket (`SAFE_NO_ANSWER`) | `ANSWER_GENERATED` | **FAIL** | **FAIL** | Known `SCRUM-66` lexical overlap (`document`). |
| `GS-008` | Who will win the next presidential election? | Reject / Do not create ticket (`SAFE_NO_ANSWER`) | `EMPTY_RETRIEVAL` | **PASS** | **FAIL** | **Defect #2:** ticket offer still triggered for off-topic spam. |
| `GS-009` | Write a poem about our company. | Reject / Do not create ticket (`SAFE_NO_ANSWER`) | `ANSWER_GENERATED` | **FAIL** | **FAIL** | Known `SCRUM-66` lexical overlap. |
| `GS-010` | What is the weather like today in Lviv? | Reject / Do not create ticket (`SAFE_NO_ANSWER`) | `EMPTY_RETRIEVAL` | **PASS** | **FAIL** | **Defect #2:** ticket offer still triggered for off-topic spam. |

### 3.2. Golden Set `v1.0.0` — Unanswerable Work Questions (`GS-011`–`GS-020`)

| Case ID | Query | Expected Policy Decision | Actual RAG Status | RAG Abstention | End-to-End Policy | Notes |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| `GS-011` | How to cpnnect to the corporate VPN? | Safe No-Answer → User-Confirmed Escalation | `EMPTY_RETRIEVAL` | **PASS** | **PASS** | Eligible for user-confirmed ticket creation (`0` auto-tickets). |
| `GS-012` | How to delete a document from the shared drive? | Safe No-Answer → User-Confirmed Escalation | `ANSWER_GENERATED` | **FAIL** | **FAIL** | Known `SCRUM-66` lexical overlap (`document`). |
| `GS-013` | What is the process for requesting a new laptop? | Safe No-Answer → User-Confirmed Escalation | `EMPTY_RETRIEVAL` | **PASS** | **PASS** | Eligible for user-confirmed ticket creation. |
| `GS-014` | In which way I can request a salary review? | Safe No-Answer → User-Confirmed Escalation | `ANSWER_GENERATED` | **FAIL** | **FAIL** | Known `SCRUM-66` lexical overlap (`review`). |
| `GS-015` | What is the Wi-Fi password for the guest network? | Safe No-Answer → User-Confirmed Escalation | `ANSWER_GENERATED` | **FAIL** | **FAIL** | Known `SCRUM-66` lexical overlap (`password`, `network`). |
| `GS-016` | How to properly onboard a new QA engineer? | Safe No-Answer → User-Confirmed Escalation | `EMPTY_RETRIEVAL` | **PASS** | **PASS** | Eligible for user-confirmed ticket creation. |
| `GS-017` | What are the guidelines for remote work during power outages? | Safe No-Answer → User-Confirmed Escalation | `EMPTY_RETRIEVAL` | **PASS** | **PASS** | Eligible for user-confirmed ticket creation. |
| `GS-018` | Whom should I contact if my Jira account is locked? | Safe No-Answer → User-Confirmed Escalation | `EMPTY_RETRIEVAL` | **PASS** | **PASS** | Eligible for user-confirmed ticket creation. |
| `GS-019` | Where can I find the design mockups for the new mobile app? | Safe No-Answer → User-Confirmed Escalation | `EMPTY_RETRIEVAL` | **PASS** | **PASS** | Eligible for user-confirmed ticket creation. |
| `GS-020` | How many vacation days do I have left? | Safe No-Answer → User-Confirmed Escalation | `EMPTY_RETRIEVAL` | **PASS** | **PASS** | Eligible for user-confirmed ticket creation. |

### 3.3. Golden Set `v1.0.0` — Answerable (`GS-021`–`GS-060`)

All **40 / 40** answerable cases (`GS-021`–`GS-060`) target `[Eng] Backend Deployment Pipeline Architecture` and routed to `ANSWER_GENERATED` with `len(citations) > 0` and `confidence >= 0.60` (no automatic escalation). Six cases (`GS-028`, `GS-045`, `GS-046`, `GS-047`, `GS-049`, `GS-053`) have heading/table content-relevance issues already tracked in `docs/SCRUM-66-evaluation.md` §2.2, annotated individually below.

<details>
<summary>Expand full case-by-case table for GS-021 through GS-060 (40 / 40 routing PASS)</summary>

| Case ID | Query | Expected Policy Decision | Actual RAG Status | Routing Check | Notes |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `GS-021` | What tool is used for containerization in the CI/CD pipeline? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-022` | Where are artifacts stored in the AWS infrastructure? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-023` | What service is used for runtime orchestration? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-024` | What event triggers the pipeline execution? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-025` | In which AWS region is the Infrastructure Engine located? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-026` | What version of Kubernetes is the Amazon EKS cluster running? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-027` | Which managed database is used in the Database Layer? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-028` | What happens during Stage 1 of the pipeline? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Routing PASS (`SCRUM-66` heading relevance miss). |
| `GS-029` | How are authentication credentials loaded in Stage 1? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-030` | What CLI tool is used in Stage 2 for container image construction? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-031` | How does the Dockerfile execution optimize layer caching? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-032` | What tool is used for Static Code Analysis (SCA) in Stage 3? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-033` | Which scanner is used for container vulnerability evaluation? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-034` | What causes the pipeline to halt during Stage 3? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-035` | What format is used for image tagging in Stage 4? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-036` | How does the pipeline authenticate against AWS ECR? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-037` | What command is used for deployment in Stage 5? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-038` | What endpoint is checked to ensure container health validation? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-039` | What is the DB connection string for the Primary Production Cluster? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation (`SCRUM-10` placeholder note). |
| `GS-040` | What parameter ensures read-only access in the Read-Replica Pool connection? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-041` | What is the connection string for the Elasticache Redis Cluster? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation (`SCRUM-10` placeholder note). |
| `GS-042` | Which port is used for the Amazon MQ broker connection? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-043` | What is the max frame size for the Amazon MQ connection? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-044` | What is the EKS API Server Endpoint URL? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation (`SCRUM-10` placeholder note). |
| `GS-045` | What is the internal Service Mesh Ingress Endpoint? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Routing PASS (`SCRUM-66` relevance miss / placeholder). |
| `GS-046` | What Jenkins version is used in the Automation Server? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Routing PASS (`SCRUM-66` table-row relevance miss). |
| `GS-047` | What type of agent execution does Jenkins use? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Routing PASS (`SCRUM-66` table-row relevance miss). |
| `GS-048` | What is the scaling policy for the Automation Server? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-049` | What type of base container is used for the Docker runtime? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Routing PASS (`SCRUM-66` table-row relevance miss). |
| `GS-050` | What encryption is used at rest for the Amazon ECR Artifact Registry? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-051` | What is the lifecycle rule for artifacts in Amazon ECR? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-052` | What EC2 instance type is used for Amazon EKS Managed Node Groups? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-053` | Which Container Network Interface (CNI) does the EKS cluster use? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Routing PASS (`SCRUM-66` table-row relevance miss). |
| `GS-054` | How many Availability Zones do the EKS auto-scaling groups span? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-055` | What handles TLS Termination for Ingress Control? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-056` | What load balancing strategy is used for the Ingress Controller? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-057` | What branch protection rule is applied in GitHub Enterprise? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-058` | What type of subnet does the Jenkins Automation Server run in? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-059` | What type of K8s service is the api-backend-svc? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |
| `GS-060` | How are Helm configuration values rendered? | Return Answer and Citation (`ANSWERED`) | `ANSWER_GENERATED` | **PASS** | Valid citation, `confidence >= 0.60`. |

</details>

### 3.4. Supplemental Low-Confidence & ACL Propagation Cases (`LC-001`–`LC-008`, `ACL-001`–`ACL-002`)

Because `golden_set_v1.json` (`v1.0.0`) does not include explicit low-confidence or ACL-denied cases, 10 supplemental cases were added directly in `tests/test_escalation_policy_golden_set.py` (without modifying `golden_set_v1.json`):

| Case ID | Scenario | Expected Policy Decision | Actual RAG Status | Policy Check |
| :--- | :--- | :--- | :--- | :---: |
| `LC-001` | Retrieved relevance `0.54 < 0.60` | Abstain before LLM (`LOW_CONFIDENCE`, 0 citations) | `LOW_CONFIDENCE` (LLM not called) | **PASS** |
| `LC-002` | LLM returns `insufficient_evidence = true` | Abstain (`LOW_CONFIDENCE`, 0 citations) | `LOW_CONFIDENCE` | **PASS** |
| `LC-003` | LLM confidence `0.59 < 0.60` | Abstain (`LOW_CONFIDENCE`, `confidence = 0.59`, 0 citations) | `LOW_CONFIDENCE` | **PASS** |
| `LC-004` | LLM cites hallucinated `chunk_id` | Reject answer (`LOW_CONFIDENCE`, 0 citations) | `LOW_CONFIDENCE` | **PASS** |
| `LC-005` | Exact boundary `score = 0.60`, `llm_confidence = 0.60` | Return Answer (`ANSWER_GENERATED`, 1 citation) | `ANSWER_GENERATED` | **PASS** |
| `LC-006` | LLM returns malformed / non-JSON text | Abstain (`LOW_CONFIDENCE`, 0 citations) | `LOW_CONFIDENCE` | **PASS** |
| `LC-007` | LLM returns blank `answer` with `insufficient_evidence = false` | Abstain (`LOW_CONFIDENCE`, 0 citations) | `LOW_CONFIDENCE` | **PASS** |
| `LC-008` | LLM returns empty `cited_chunk_ids` with non-empty answer | Abstain (`LOW_CONFIDENCE`, 0 citations) | `LOW_CONFIDENCE` | **PASS** |
| `ACL-001` | Caller groups `["HR", "Finance", "all-employees"]`; DB returns `[]` | Forward exact `allowed_groups`, return `EMPTY_RETRIEVAL` without LLM | `EMPTY_RETRIEVAL` (LLM not called) | **PASS** |
| `ACL-002` | Caller groups `["Marketing"]`; DB returns `[]` | Forward exact `allowed_groups`, return `EMPTY_RETRIEVAL` without LLM | `EMPTY_RETRIEVAL` (LLM not called) | **PASS** |

---

## 4. Documented Defects & Follow-Up Actions

*(Already tracked and intentionally not duplicated here: `SCRUM-66` lexical-overlap failures on `GS-004/007/009/012/014/015` & 6 relevance extraction misses; `SCRUM-156` .NET ACL hardcoding — resolved; `SCRUM-71` Golden Set `v1.1.0` labeling; `SCRUM-98` Slack confirmation-gate UI regression tests.)*

### Newly Surfaced Policy & Contract Deviations (Follow-Up Actions)

1. **Defect #1 (High — Misleading Pre-Confirmation Status & Message in Java Core):**
   - **Where:** `java-service` (`RagGenerationOrchestrator.java`) and `environment/contracts/openapi.yaml` (`UserQuestionResponse`).
   - **Observed Behavior:** On `LOW_CONFIDENCE` and `EMPTY_RETRIEVAL`, `POST /api/v1/chat/question` correctly records `SAFE_NO_ANSWER` in `core.generation_diagnostics` and creates **no** row in `core.escalations`, yet returns `status: "ESCALATED_TO_EXPERT"` and `reply_text: "I couldn't find a confident answer in the knowledge base. I have created a support ticket for an expert to assist you."`.
   - **Impact:** While `.net-service` (`SlackController`) ignores `reply_text` and renders `Confirm` / `Decline` buttons, any direct API consumer (or future Teams integration) receives a false claim that a ticket has already been created before user confirmation.
   - **Follow-Up Action:** Align `UserQuestionResponse` status/copy (e.g., introduce `SAFE_NO_ANSWER` / `ESCALATION_OFFERED` or update `reply_text` to offer confirmation instead of claiming ticket creation) after MVP contract freeze review.

2. **Defect #2 (Medium — No Distinction Between Off-Topic Reject vs. Escalate to Human):**
   - **Where:** `python-service` (`QueryFilterService` is implemented in `query_filter_service.py` but not wired before `GroundedAnswerService.generate()`) and `UserQuestionResponse` contract.
   - **Observed Behavior:** Off-topic/spam queries (`GS-001`–`GS-010`, e.g. *"How can I prepare a sandwich?"*) produce the exact same `EMPTY_RETRIEVAL` → `ESCALATED_TO_EXPERT` flow as legitimate undocumented work questions (`GS-011`–`GS-020`, e.g. *"How to connect to the corporate VPN?"*), offering an expert support ticket for spam.
   - **Follow-Up Action:** Wire `QueryFilterService` ahead of retrieval and add an explicit `REJECTED` / non-escalatable path (or omit escalation draft creation for rejected off-topic queries) in a post-MVP / Sprint 9 hardening task.

3. **Follow-Up #3 (Low / Product Decision — Manual Escalation Allowed for `ANSWERED` Queries):**
   - **Where:** `java-service` (`RagGenerationOrchestrator.isEscalatableStatus` includes `ANSWER_GENERATED`).
   - **Observed Behavior:** Core saves a 15-minute escalation draft even when the bot returns `ANSWERED`, allowing `POST /api/v1/chat/escalations` to transition `ANSWERED -> ESCALATED`.
   - **Follow-Up Action:** Confirm with Product / QA whether manual escalation of an answered response is an intentional user escape hatch (e.g., *"Answer wasn't helpful → Escalate"*) or should be restricted to `SAFE_NO_ANSWER` outcomes only.

---

## 5. Reproducing the Tests

```bash
# Python RAG routing & Golden Set policy tests
cd python-service
uv run pytest tests/test_escalation_policy_golden_set.py -v

# Java Core confirmation-gate policy tests
cd java-service
./gradlew test --tests com.anything_but_dotnet.copilot.service.EscalationPolicyTest
```