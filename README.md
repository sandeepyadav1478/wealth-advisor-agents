# Wealth Advisor Assistant

A small multi-agent system that reviews a client's finances for a wealth advisor. It reads a
statement and a CRM profile, looks for risks, explains each one with evidence, recommends what to
do next, and holds anything serious until a person has approved it.

- **Code decides, a model only words.** Every figure, severity and recommendation comes from tested
  code. A language model is optional and can only write the summary.
- **Nothing is hidden.** If a source is down or a record is invalid, the report says what was not
  checked. It never looks like a clean result.
- **Nothing serious goes out unread.** High-severity findings, incomplete analysis and
  model-written text all wait for a reviewer.

It runs without an API key.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer. Run everything from the
repository root.

```bash
uv sync
uv run wealth-advisor run C002
```

The report is printed as JSON. C002 has two serious findings, so the report is held, and the
command to release it is printed below it:

```bash
uv run wealth-advisor review RUN_ID --decision approve --reviewer "Your Name"
uv run wealth-advisor review RUN_ID --decision reject  --reviewer "Your Name" --comment "Reason"
uv run wealth-advisor review RUN_ID --decision edit    --reviewer "Your Name" --summary "New text"
```

If a run is interrupted, `uv run wealth-advisor resume RUN_ID` continues from the last completed
step.

<details>
<summary>Using pip instead of uv</summary>

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install .
wealth-advisor run C002
```

</details>

**Sample clients**

| Client | Situation | Result |
|---|---|---|
| `C001` | Healthy | Complete, released without review |
| `C002` | Large transfer, repeated payment, rising spending, wrong allocation, low cash | Five findings, two high, held for review |
| `C003` | The CRM is down | Partial: the allocation check needs the CRM risk profile, so it is reported as not run |
| `C004` | Seven bad transactions, a holding with no value, no cash balance | Partial: every bad record is listed, the other 60 transactions are still checked |

**Optional model.** Set the three variables in [`.env.example`](.env.example) in your shell to use
any OpenAI-compatible endpoint. If the model fails, or uses a figure that is not in the findings,
the report falls back to template wording and records why.

**Tests:** `uv run pytest`. **Static checks:** `uv run ruff check .` and `uv run mypy`.

## Architecture

```mermaid
flowchart TB
    CLI["Command line"] --> O{{"Orchestrator<br/>chooses the next step from the run state"}}
    O <--> F["Data Fetcher"]
    O <--> A["Analyzer"]
    O <--> V["Advisor"]
    O <--> H["Human review<br/>approve, edit or reject"]
    O --> R["Report (JSON)"]
    F --> T["Tool executor<br/>typed requests, retries, logging"]
    A --> T
    V --> T
    T --> P["Client statement<br/>JSON file"]
    T --> C["CRM API<br/>simulated server"]
    T --> E["Anomaly checks"]
    T --> M[("Past reports<br/>SQLite")]
    T -. optional .-> L["Language model"]
    O -. after every step .-> S[("Run state<br/>SQLite")]
    R --> M
```

| Part | Responsibility | Code |
|---|---|---|
| **Orchestrator** | Chooses the next step, saves progress, pauses for review, finishes the run | [`orchestrator.py`](src/wealth_advisor/orchestrator.py) |
| **Data Fetcher** | Loads the statement and the CRM profile | [`agents/data_fetcher.py`](src/wealth_advisor/agents/data_fetcher.py) |
| **Analyzer** | Runs the checks and marks findings the client has had before | [`agents/analyzer.py`](src/wealth_advisor/agents/analyzer.py) |
| **Advisor** | Matches each finding to an action and writes the summary | [`agents/advisor.py`](src/wealth_advisor/agents/advisor.py) |
| **Tools** | Do the actual work behind typed requests | [`tools/`](src/wealth_advisor/tools) |
| **Checks** | One class per anomaly check | [`analysis/`](src/wealth_advisor/analysis) |
| **Review policy and report** | Decide when a person is needed and build the output | [`reporting.py`](src/wealth_advisor/reporting.py) |
| **Composition root** | The only place that connects interfaces to implementations | [`application.py`](src/wealth_advisor/application.py) |

**Tool abstraction.** An agent sends a typed request, such as `FetchCrmProfile("C002")`, and gets a
typed response. It never learns which class answered. Swapping the simulated CRM for a real one
changes `application.py` and no agent.

**Rules live in configuration.** Every threshold and target allocation is in
[`config/policy.toml`](config/policy.toml). Its version is written into each report, so an old
report can be traced to the rules that produced it.

## Agent interactions and flow

Agents never call each other. Each one reads the shared run state, returns only what it changed, and
hands control back to the orchestrator.

1. **Fetch.** The Data Fetcher loads and validates the statement, then asks the CRM for the risk
   profile. The statement is essential. The CRM is not.
2. **Analyze.** The Analyzer runs the five checks, then looks up whether each finding was in an
   earlier released report.
3. **Advise.** The Advisor attaches a recommended action to each finding and writes the summary.
4. **Review, if needed.** The run stops, its state is saved, and the process can exit. A reviewer can
   decide days later, from another process.
5. **Finish.** The report is stored once and returned.

The routing rules are plain conditions on the state, and each decision is logged with its reason:

| State | Next step |
|---|---|
| A step failed | Finish with a failed report |
| No client data | Data Fetcher |
| No analysis | Analyzer |
| No recommendations | Advisor |
| Review needed and not yet given | Human review |
| Anything else | Finish |

### Anomaly checks

| Check | Reports when | High severity when |
|---|---|---|
| Unusual amount | A payment or deposit in the last 90 days is at least 5,000, at least twice the median, and has a modified z-score above 3.5 | At least 50,000 or 5% of wealth, or wealth is unknown |
| Duplicate payment | The same amount goes to the same counterparty within 3 days | The possible overpayment is at least 50,000 |
| Spending trend | Typical monthly spending rose more than 25% in the last 3 months | Never |
| Allocation drift | An asset class is more than 10 points from the target for the client's risk profile | More than 20 points |
| Low cash | Cash covers less than 3 months of typical spending | Less than 1 month, or overdrawn |

Typical values are medians, so one very large payment cannot hide itself or look like a trend.

### When something goes wrong

| Problem | What happens |
|---|---|
| A service times out, cannot be reached, or returns HTTP 408, 425, 429, 500, 502, 503 or 504 | Up to 3 attempts with growing random delays. No retry starts after 20 seconds |
| CRM still down | The report continues without the profile, is marked partial and needs review |
| Invalid record | Left out and listed in `issues`. Rejected values are never repeated |
| Missing cash balance or holding value | Total wealth becomes unknown, not a wrong number, and the checks that need it are skipped |
| Unknown client, or a file that cannot be trusted | Failed report and exit code 1 |
| A check or agent has a bug | The error is logged. A broken check does not stop the others, and a broken agent ends in a failed report |
| The process stops mid-run | `resume` continues without repeating completed steps |
| Two reviewers decide at once | The first decision stands, and the other reviewer is told |

### Memory

- **Short-term:** the state of one run, saved after every step. This is what makes review and resume
  work across processes.
- **Long-term:** every finished report. A finding has a stable fingerprint, so a new report can say
  how often it was reported before and since when. Only released reports count, so a rejected finding
  does not become history.

### Logs

Each run writes one JSON line per event to `var/events.jsonl`: routing decisions and reasons, tool
attempts and durations, check results, fallbacks and errors. Every line has the run ID. Events carry
IDs and counts, not names or amounts. See [`samples/C002-events.jsonl`](samples/C002-events.jsonl).

## Sample input and output

**Input:** [`data/clients/C002.json`](data/clients/C002.json) (shortened) and the CRM reply in
[`data/crm_responses.json`](data/crm_responses.json)

```json
{
  "client_id": "C002",
  "base_currency": "USD",
  "period_start": "2026-01-01",
  "as_of": "2026-12-31",
  "cash_balance": "18000.00",
  "holdings": [
    {"symbol": "Global equity fund", "asset_class": "equity", "market_value": "200000.00"}
  ],
  "transactions": [
    {"transaction_id": "C002-T062", "booked_on": "2026-12-18", "direction": "debit",
     "category": "transfer", "counterparty": "Overseas account holder",
     "amount": "85000.00", "currency": "USD"}
  ]
}
```

**Output** (one of five findings):

```json
{
  "client_id": "C002",
  "policy_version": "2026.1",
  "status": "complete",
  "released": false,
  "highest_severity": "high",
  "review": {"status": "pending", "reasons": ["high-severity findings: 2"], "decision": null},
  "findings": [
    {
      "fingerprint": "ccee5679e12867a0",
      "check": "unusual_amount",
      "severity": "high",
      "title": "Unusually large payment",
      "detail": "Payment of 85,000.00 USD on 2026-12-18, counterparty Overseas account holder, category transfer. The median of 51 debit transactions is 1,246.77 USD.",
      "evidence": [
        {"label": "payment amount", "value": "85000.00", "unit": "USD", "threshold": "5000"},
        {"label": "median amount", "value": "1246.77", "unit": "USD", "threshold": null},
        {"label": "deviation score", "value": "66.95", "unit": "score", "threshold": "3.5"}
      ],
      "transaction_ids": ["C002-T062"],
      "history": {"times_reported": 0, "first_reported_at": null}
    }
  ],
  "recommendations": [
    {
      "finding": "ccee5679e12867a0",
      "check": "unusual_amount",
      "priority": "high",
      "action": "Confirm with the client that they authorised this transaction and what it was for."
    }
  ]
}
```

**Full outputs**, all produced without a model:
[healthy](samples/C001-healthy.json) ·
[held for review](samples/C002-held-for-review.json) ·
[approved](samples/C002-approved.json) ·
[CRM unavailable](samples/C003-crm-unavailable.json) ·
[invalid records](samples/C004-invalid-records.json) ·
[event log](samples/C002-events.jsonl)

## Key decisions and trade-offs

| Decision | Why | Cost |
|---|---|---|
| **Routing is code, not a model** | The same state always gives the same route, so it can be tested and explained | It cannot plan a path nobody wrote. This workflow does not need one |
| **Checks and actions are code, not a model** | A finance figure must be exact and repeatable. Money uses decimals, never floats | A new kind of risk needs a new check |
| **A model may only word the summary, and a person reads it** | The guard rejects any figure that is not in the findings. It cannot catch a false claim that has no figure in it, so a reviewer must | Every model-written summary needs a person |
| **The model sees very little** | The prompt has finding titles, figures and actions, but no client ID, counterparty or transaction ID. LangGraph's external tracing is switched off | Summaries are less specific, and tracing uses the local log only |
| **LangGraph for the workflow** | Saved state, pausing for a person and resuming are its core features, and hard to write correctly by hand | A dependency to keep updated. Only `orchestrator.py` and `application.py` use it |
| **Missing data gives a partial report, not an error** | An advisor can still use four checks out of five, as long as the gap is obvious | Every partial report needs review |
| **One bad record is left out, not the whole file** | One bad row should not hide a real risk in the others | Results can be incomplete, so each excluded record is listed |
| **Fixed thresholds in a file** | Easy to read, audit and change | They are not tuned for each client |

**Left out on purpose:** a web interface, Docker, a real CRM connection and model-based routing. The
first three would add setup without showing more of the agent design. The last would make a financial
workflow harder to predict.

## Assumptions

- All clients and data are invented.
- A statement is in US dollars, amounts are positive, and `direction` says which way the money went.
- `cash_balance` is separate from `holdings`, and the two together are the client's total wealth.
- Transaction IDs stay the same between statements, so a finding can be recognised again.
- The statement's `as_of` date is correct. The 90-day window is measured from it, not from today.
- Investments and internal transfers are not spending.
- The thresholds and target allocations are examples. A firm would set its own.
- The output helps an advisor. It is not financial advice. It suggests what to discuss with the client, not what to buy or sell.

## Scaling and production

Runs share nothing except the two databases, and each is identified by its own ID, so many workers
can process clients in parallel. The current limits are the local storage and the command line. This
version has not been load-tested.

| Now | At scale | What changes |
|---|---|---|
| Run state in SQLite | PostgreSQL, using LangGraph's Postgres checkpointer | `application.py` |
| Past reports in SQLite | PostgreSQL | A new `InsightStore` |
| Command line | An API that queues runs, with workers calling the same `Orchestrator` | A new entry point |
| Statements in files | Custodian or data-warehouse feed | A new `LoadPortfolio` tool |
| Simulated CRM | The firm's CRM, with authentication | The HTTP client settings and the response mapping |
| Log file | Central log service, with alerts on failures and fallbacks | `LogSetup` |

**Needed before real client data:**

- Reviewer login and permissions. The reviewer is currently a typed name.
- Encryption and a retention period for stored data. `var/` holds unencrypted reports. On Linux and
  macOS, only the user who created the folder can open it.
- Rate limits and a circuit breaker for shared services. `Retry-After` headers are not used yet.
- Support for more than one currency.
- Thresholds approved by the firm and tested on past cases.
