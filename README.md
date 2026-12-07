# BriefReady

**Turn messy client messages into clear, verified project briefs—before work begins.**

🔗 **Live Demo:** https://briefready-d9l6.onrender.com

---

## The Problem
Freelancers and builders lose hours—and take on unpaid scope creep—when clients send vague or contradictory messages over WhatsApp, email, or DMs (*"Need a simple 1-page site with full e-commerce checkout, launch by Friday, assets coming soon"*).

## What BriefReady Does
1. **Separates Fact from Ambiguity:** Extracts **Confirmed Requirements** vs. **Unclear Wording** with exact verbatim quotes from the client's message.
2. **Detects Scope Conflicts:** Flags internal contradictions (e.g., tight deadlines vs. missing assets, or "simple budget" vs. complex features) and calculates a **Clarity Score**.
3. **Surfaces Missing Decisions:** Identifies gaps in content ownership, deliverables, deadlines, and budget, then ranks **Prioritized Follow-Up Questions** by impact.
4. **Shareable Client Portal & Reconciliation:** Generates a lightweight client Q&A link (`zlib` + base64 token backed by SQLite) so clients can answer questions directly and auto-update the brief.
5. **Effort Estimation:** Produces realistic fast/slow hour ranges per deliverable plus risk buffers for unresolved items.

---

## Tech Stack
* **Backend:** Python, FastAPI, Pydantic (strict structured JSON schema validation)
* **AI:** Google GenAI SDK (`gemini-3.5-flash-lite` with exponential-backoff retry handling & response caching)
* **Storage:** SQLite (persistent portal links & client submissions)
* **Frontend:** Vanilla HTML, CSS, JavaScript (single-file zero-build UI with inline editing & quote verification)

---

## Run Locally

1. **Clone the repository**
   ```bash
   git clone [https://github.com/siddheshkumar555-dotcom/BriefReady.git](https://github.com/siddheshkumar555-dotcom/BriefReady.git)
   cd BriefReady