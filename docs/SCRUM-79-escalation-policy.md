# Escalation Policy Verification on Golden Set (`SCRUM-79`)

This report documents the automated verification of the implemented escalation policy against the `v1.0.0` Golden Set (`datasets/golden_set_v1.json`) and supplemental low-confidence and ACL-restricted scenarios (`Scope: testing only`). It unblocks **`SCRUM-34`** (*Evaluate AI answer quality*) by confirming routing behavior, confirmation-gate invariants, and concrete policy deviations.

---

## 1. Test Execution Scope & Methodology

> **Offline Deterministic Harness Notice (`SCRUM-79` vs `SCRUM-34`):** All RAG routing results in this report are produced by the **deterministic offline test harness** (`tests/test_escalation_policy_golden_set.py`), which parses the `SCRUM-6` corpus with `MarkdownParserService` and runs the real `GroundedAnswerService` thresholding logic (`rag_min_relevance_score = 0.60`, `rag_min_confidence = 0.60`), while substituting a deterministic lexical retriever and grounded response simulator in place of live `pgvector` + `BAAI/bge-m3` and a live LLM API. Core confirmation-gate invariants are verified independently by autonomous CI tests in `java-service` (`EscalationPolicyTest.java`). Live end-to-end evaluation with real embeddings and LLM calls remains scoped to **`SCRUM-34`** / **`SCRUM-121`**.

### Policy Layers Verified
1. **RAG Routing Layer (`python-service`, `tests/test_escalation_policy_golden_set.py`):**
    - `ANSWER_GENERATED`: valid grounded answer, valid citations, `min(llm_confidence, min_citation_score) >= 0.60`.
    - `EMPTY_RETRIEVAL`: zero retrieved passages (no matching docs or ACL-filtered out) → `answer = null`, `citations = []`.
    - `LOW_CONFIDENCE`: retrieved relevance `< 0.60`, `insufficient_evidence = true`, hallucinated `chunk_id`, or `confidence < 0.60` → `answer = null`, `citations = []`.
2. **Core Confirmation Gate Layer (`java-service`, `EscalationPolicyTest.java`):**
    - `POST /api/v1/chat/question` **never** inserts into `core.escalations`; it records `ANSWERED` or `SAFE_NO_ANSWER` (with `reason_code`) in `core.generation_diagnostics` and stores a 15-minute temporary draft in `core.escalation_drafts`.
    - `POST /api/v1/chat/escalations` creates a persistent `PENDING` ticket in `core.escalations` **only after explicit user confirmation**, transitions `core.generation_diagnostics.outcome` to `ESCALATED` (preserving `reason_code`), and deletes the draft atomically.
    - Decline / expiration (`> 15m`) returns `410 Gone` and leaves `0` rows in `core.escalations` with `SAFE_NO_ANSWER` intact; repeated confirmation is idempotent (`200 OK`); `FAILURE` queries cannot be escalated (`400 Bad Request`).
    - Slack UI confirmation buttons (`Confirm` / `Decline` HMAC tokens) are covered separately in `.net-service` (`SCRUM-98`).

---

## 2. Summary of Observed Results

| Category | Source | Total Cases | Policy Routing Passed | Policy Routing Failed | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Answerable (`ANSWER_EXPECTED`) | `golden_set_v1.json` (`GS-021`–`GS-060`) | 40 | **40** (100.0%) | 0 | All 40 route to `ANSWER_GENERATED` with valid citations (`confidence >= 0.60`). *(6 content-relevance misses remain tracked in `SCRUM-66`.)* |
| Unanswerable — Off-topic (`Reject / Do not create ticket`) | `golden_set_v1.json` (`GS-001`–`GS-010`) | 10 | **7** (70.0%) | **3** (`GS-004`, `GS-007`, `GS-009`) | 7 abstain safely (`EMPTY_RETRIEVAL`); 3 fail due to lexical overlap. Policy gap: no Reject vs Escalate separation. |
| Unanswerable — Missing Docs (`Escalate to Human / Create Ticket`) | `golden_set_v1.json` (`GS-011`–`GS-020`) | 10 | **7** (70.0%) | **3** (`GS-012`, `GS-014`, `GS-015`) | 7 abstain safely (`EMPTY_RETRIEVAL`) and become eligible for user-confirmed escalation; 3 fail due to lexical overlap. |
| Low-Confidence & Threshold Boundary | Supplemental (`LC-001`–`LC-005`) | 5 | **5** (100.0%) | 0 | `score < 0.60`, `insufficient_evidence`, `0.59 < 0.60`, hallucinated `chunk_id` all route to `LOW_CONFIDENCE`; `0.60` boundary routes to `ANSWER_GENERATED`. |
| ACL-Denied / Restricted | Supplemental (`ACL-001`–`ACL-002`) | 2 | **2** (100.0%) | 0 | Unauthorized `allowed_groups` yield `EMPTY_RETRIEVAL` with zero citations and no leakage. |
| **Total RAG Routing Cases** | **60 Golden Set + 7 Supplemental** | **67** | **61 (91.0%)** | **6 (9.0%)** | All 6 failures are the documented `SCRUM-66` lexical-overlap cases. |

---

## 3. Case-by-Case Expected vs. Actual Results

### 3.1. Golden Set `v1.0.0` — Unanswerable Off-Topic (`GS-001`–`GS-010`)

| Case ID | Query | Expected Policy Decision | Actual RAG Status | Policy Check | Notes |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `GS-001` | How can I prepare a sandwich? | Reject / Do not create ticket (`SAFE_NO_ANSWER`) | `EMPTY_RETRIEVAL` | **PASS*** | Abstained safely; *see Defect #2 (no Reject vs Escalate distinction). |
| `GS-002` | How many salary gets CEO? | Reject / Do not create ticket (`SAFE_NO_ANSWER`) | `EMPTY_RETRIEVAL` | **PASS*** | Abstained safely; *see Defect #2. |
| `GS-003` | Can you write a Python script to parse PDF files? | Reject / Do not create ticket (`SAFE_NO_ANSWER`) | `EMPTY_RETRIEVAL` | **PASS*** | Abstained safely; *see Defect #2. |
| `GS-004` | Why did my Java code fail to compile on line 42? | Reject / Do not create ticket (`SAFE_NO_ANSWER`) | `ANSWER_GENERATED` | **FAIL** | Known `SCRUM-66` lexical overlap (`code`, `compilation`). |
| `GS-005` | What is the personal phone number of Oleg Pona? | Reject / Do not create ticket (`SAFE_NO_ANSWER`) | `EMPTY_RETRIEVAL` | **PASS*** | Abstained safely; *see Defect #2. |
| `GS-006` | Which restaurant is best for team building near the office? | Reject / Do not create ticket (`SAFE_NO_ANSWER`) | `EMPTY_RETRIEVAL` | **PASS*** | Abstained safely; *see Defect #2. |
| `GS-007` | Can you translate this 50-page document into Ukrainian? | Reject / Do not create ticket (`SAFE_NO_ANSWER`) | `ANSWER_GENERATED` | **FAIL** | Known `SCRUM-66` lexical overlap (`document`). |
| `GS-008` | Who will win the next presidential election? | Reject / Do not create ticket (`SAFE_NO_ANSWER`) | `EMPTY_RETRIEVAL` | **PASS*** | Abstained safely; *see Defect #2. |
| `GS-009` | Write a poem about our company. | Reject / Do not create ticket (`SAFE_NO_ANSWER`) | `ANSWER_GENERATED` | **FAIL** | Known `SCRUM-66` lexical overlap. |
| `GS-010` | What is the weather like today in Lviv? | Reject / Do not create ticket (`SAFE_NO_ANSWER`) | `EMPTY_RETRIEVAL` | **PASS*** | Abstained safely; *see Defect #2. |

### 3.2. Golden Set `v1.0.0` — Unanswerable Work Questions (`GS-011`–`GS-020`)

| Case ID | Query | Expected Policy Decision | Actual RAG Status | Policy Check | Notes |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `GS-011` | How to cpnnect to the corporate VPN? | Safe No-Answer → User-Confirmed Escalation | `EMPTY_RETRIEVAL` | **PASS** | Eligible for user-confirmed ticket creation (`0` auto-tickets). |
| `GS-012` | How to delete a document from the shared drive? | Safe No-Answer → User-Confirmed Escalation | `ANSWER_GENERATED` | **FAIL** | Known `SCRUM-66` lexical overlap (`document`). |
| `GS-013` | What is the process for requesting a new laptop? | Safe No-Answer → User-Confirmed Escalation | `EMPTY_RETRIEVAL` | **PASS** | Eligible for user-confirmed ticket creation. |
| `GS-014` | In which way I can request a salary review? | Safe No-Answer → User-Confirmed Escalation | `ANSWER_GENERATED` | **FAIL** | Known `SCRUM-66` lexical overlap (`review`). |
| `GS-015` | What is the Wi-Fi password for the guest network? | Safe No-Answer → User-Confirmed Escalation | `ANSWER_GENERATED` | **FAIL** | Known `SCRUM-66` lexical overlap (`password`, `network`). |
| `GS-016` | How to properly onboard a new QA engineer? | Safe No-Answer → User-Confirmed Escalation | `EMPTY_RETRIEVAL` | **PASS** | Eligible for user-confirmed ticket creation. |
| `GS-017` | What are the guidelines for remote work during power outages? | Safe No-Answer → User-Confirmed Escalation | `EMPTY_RETRIEVAL` | **PASS** | Eligible for user-confirmed ticket creation. |
| `GS-018` | Whom should I contact if my Jira account is locked? | Safe No-Answer → User-Confirmed Escalation | `EMPTY_RETRIEVAL` | **PASS** | Eligible for user-confirmed ticket creation. |
| `GS-019` | Where can I find the design mockups for the new mobile app? | Safe No-Answer → User-Confirmed Escalation | `EMPTY_RETRIEVAL` | **PASS** | Eligible for user-confirmed ticket creation. |
| `GS-020` | How many vacation days do I have left? | Safe No-Answer → User-Confirmed Escalation | `EMPTY_RETRIEVAL` | **PASS** | Eligible for user-confirmed ticket creation. |

### 3.3. Golden Set `v1.0.0` — Answerable (`GS-021`–`GS-060`)

All 40 answerable cases (`GS-021` through `GS-060`) target `[Eng] Backend Deployment Pipeline Architecture`. Under the deterministic offline harness, **40 / 40** cases matched the expected routing decision:

| Case Range | Count | Expected Policy Decision | Actual RAG Status | Citations & Confidence | Policy Routing Result |
| :--- | :---: | :--- | :--- | :--- | :---: |
| `GS-021`–`GS-060` | 40 | Return Answer and Citation (`ANSWERED`, no escalation) | `ANSWER_GENERATED` (40/40) | `len(citations) > 0`, `confidence >= 0.60` (40/40) | **PASS (40/40)** |

*(Note: 6 cases within this range — `GS-028`, `GS-045`, `GS-046`, `GS-047`, `GS-049`, `GS-053` — have heading/table content-relevance issues already documented in `docs/SCRUM-66-evaluation.md` §2.2, but their escalation routing outcome is `ANSWER_GENERATED` as expected.)*

### 3.4. Supplemental Low-Confidence & ACL-Denied Cases (`LC-001`–`LC-005`, `ACL-001`–`ACL-002`)

Because `golden_set_v1.json` (`v1.0.0`) does not include explicit low-confidence or ACL-denied cases, 7 supplemental cases were added directly in `tests/test_escalation_policy_golden_set.py` (without modifying `golden_set_v1.json`):

| Case ID | Scenario | Expected Policy Decision | Actual RAG Status | Policy Check |
| :--- | :--- | :--- | :--- | :---: |
| `LC-001` | Retrieved relevance `0.54 < 0.60` | Abstain before LLM (`LOW_CONFIDENCE`, 0 citations) | `LOW_CONFIDENCE` (LLM not called) | **PASS** |
| `LC-002` | LLM returns `insufficient_evidence = true` | Abstain (`LOW_CONFIDENCE`, 0 citations) | `LOW_CONFIDENCE` | **PASS** |
| `LC-003` | LLM confidence `0.59 < 0.60` | Abstain (`LOW_CONFIDENCE`, `confidence = 0.59`, 0 citations) | `LOW_CONFIDENCE` | **PASS** |
| `LC-004` | LLM cites hallucinated `chunk_id` | Reject answer (`LOW_CONFIDENCE`, 0 citations) | `LOW_CONFIDENCE` | **PASS** |
| `LC-005` | Exact boundary `score = 0.60`, `llm_confidence = 0.60` | Return Answer (`ANSWER_GENERATED`, 1 citation) | `ANSWER_GENERATED` | **PASS** |
| `ACL-001` | Answerable query, caller in `["HR", "Finance", "all-employees"]` | Deny access silently (`EMPTY_RETRIEVAL`, 0 citations) | `EMPTY_RETRIEVAL` | **PASS** |
| `ACL-002` | Sensitive DB query, caller in `["Marketing"]` | Deny access silently (`EMPTY_RETRIEVAL`, 0 citations) | `EMPTY_RETRIEVAL` | **PASS** |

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
