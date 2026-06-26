"""
support_system.py
=================
AI Customer Support Platform — Core Module
Internship Project | AI Multi-Platform Application

Responsibilities:
  - Internal knowledge base context lookup (keyword + semantic search)
  - Intent detection (classify the user's request)
  - Multi-turn context/memory management via session state
  - Automated support ticket generation when the AI cannot resolve a query

Author  : [Your Name]
Stack   : Python 3.11+, Anthropic Claude SDK
"""

from __future__ import annotations

import re
import uuid
import datetime
import anthropic

# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------
_client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from environment
_MODEL = "claude-sonnet-4-6"

# ---------------------------------------------------------------------------
# 1. Internal Knowledge Base
#    In production, replace with vector-store retrieval (e.g. Pinecone, pgvector).
#    Here we use a well-populated static KB that covers common SaaS support themes.
# ---------------------------------------------------------------------------

KNOWLEDGE_BASE: list[dict] = [
    {
        "id": "kb-001",
        "topic": "Password Reset",
        "keywords": ["password", "reset", "forgot", "login", "sign in", "access"],
        "content": (
            "To reset your password: (1) Go to the login page and click 'Forgot Password'. "
            "(2) Enter your registered email address. (3) Check your inbox for a reset link "
            "(valid for 30 minutes). (4) If you do not receive the email within 5 minutes, "
            "check your spam folder. (5) After resetting, you will be logged out of all devices."
        ),
    },
    {
        "id": "kb-002",
        "topic": "Billing & Subscription",
        "keywords": ["billing", "invoice", "charge", "subscription", "plan", "payment", "refund", "cancel"],
        "content": (
            "Billing cycle: Subscriptions renew on the same date each month/year. "
            "Invoices are emailed automatically and available in Account > Billing. "
            "To cancel: Account > Subscription > Cancel Plan (takes effect at period end). "
            "Refunds are processed within 5–7 business days for annual plans cancelled within "
            "14 days of renewal. Monthly plans are non-refundable once renewed. "
            "For disputed charges, contact billing@company.com with your invoice number."
        ),
    },
    {
        "id": "kb-003",
        "topic": "Account Settings",
        "keywords": ["account", "profile", "settings", "email", "change", "update", "name", "photo"],
        "content": (
            "To update account settings: navigate to Profile > Account Settings. "
            "You can change your display name, email address (requires re-verification), "
            "profile photo, timezone, and notification preferences. "
            "Email changes take effect after you confirm the new address via verification link. "
            "Two-factor authentication (2FA) can be enabled under Security Settings."
        ),
    },
    {
        "id": "kb-004",
        "topic": "Technical Errors & Troubleshooting",
        "keywords": ["error", "bug", "crash", "slow", "not working", "broken", "issue", "problem", "fix"],
        "content": (
            "Common troubleshooting steps: (1) Hard-refresh the page (Ctrl+Shift+R / Cmd+Shift+R). "
            "(2) Clear browser cache and cookies. (3) Try an incognito/private browsing window. "
            "(4) Disable browser extensions that may interfere. (5) Check our Status Page at "
            "status.company.com for ongoing incidents. (6) Ensure your browser is up to date "
            "(Chrome 110+, Firefox 115+, Safari 16+ are fully supported)."
        ),
    },
    {
        "id": "kb-005",
        "topic": "API & Integrations",
        "keywords": ["api", "integration", "webhook", "token", "key", "developer", "sdk", "endpoint"],
        "content": (
            "API keys are managed under Developer > API Keys. Each key can be scoped with "
            "read-only or read-write permissions. Rate limits: 100 req/min on Free, 1 000 req/min "
            "on Pro, unlimited on Enterprise. Webhooks can be configured at Developer > Webhooks. "
            "Full API reference: docs.company.com/api. SDK libraries available for Python, "
            "Node.js, Ruby, Go, and Java."
        ),
    },
    {
        "id": "kb-006",
        "topic": "Data Export & Privacy",
        "keywords": ["export", "data", "gdpr", "privacy", "download", "delete", "personal data"],
        "content": (
            "To export your data: Account > Privacy > Export My Data. A download link will be "
            "emailed within 24 hours. Supported formats: JSON, CSV. "
            "To request account deletion (GDPR Article 17): Account > Privacy > Delete Account, "
            "or email privacy@company.com. Deletion is permanent and completed within 30 days. "
            "Data is retained in encrypted backups for 90 days before complete erasure."
        ),
    },
    {
        "id": "kb-007",
        "topic": "Team & Collaboration",
        "keywords": ["team", "invite", "member", "role", "permission", "collaborate", "workspace", "admin"],
        "content": (
            "To invite team members: Settings > Team > Invite Members. Enter email addresses "
            "separated by commas. Available roles: Owner (full access), Admin (manage members & "
            "billing), Editor (create & edit content), Viewer (read-only). "
            "Workspace admins can transfer ownership and manage SSO under Settings > Security. "
            "Team plans support up to 50 members; Enterprise is unlimited."
        ),
    },
]


def retrieve_knowledge(query: str, top_k: int = 2) -> list[dict]:
    """
    Retrieve the most relevant KB articles for a given user query.

    Strategy: keyword overlap scoring (fast, deterministic, no embedding costs).
    Replace with vector similarity search in production for better recall.

    Parameters
    ----------
    query : str
        The user's natural language query.
    top_k : int
        Maximum number of articles to return.

    Returns
    -------
    list[dict]
        Ranked list of KB article dicts (descending relevance).
    """
    query_tokens = set(re.findall(r"\w+", query.lower()))
    scored: list[tuple[int, dict]] = []
    for article in KNOWLEDGE_BASE:
        keyword_hits = sum(1 for kw in article["keywords"] if kw in query_tokens)
        # Bonus: partial substring match for multi-word keywords
        content_hits = sum(1 for kw in article["keywords"] if kw in query.lower())
        score = keyword_hits * 2 + content_hits
        if score > 0:
            scored.append((score, article))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [article for _, article in scored[:top_k]]


# ---------------------------------------------------------------------------
# 2. Intent Detection
# ---------------------------------------------------------------------------

_INTENT_SYSTEM = """
You are an intent classification engine for a SaaS customer support system.

Classify the user's message into exactly ONE of these intent categories:

  PASSWORD_RESET        — user cannot log in, forgot password, access issues
  BILLING_INQUIRY       — invoices, charges, refunds, plan changes, cancellation
  ACCOUNT_SETTINGS      — profile updates, email change, 2FA, notification prefs
  TECHNICAL_ERROR       — bugs, crashes, slow performance, feature not working
  API_INTEGRATION       — API keys, webhooks, SDK, developer questions
  DATA_PRIVACY          — data export, GDPR, account deletion
  TEAM_COLLABORATION    — invites, roles, permissions, workspace management
  GENERAL_INQUIRY       — general product questions not fitting above
  COMPLAINT             — user is expressing frustration or dissatisfaction
  OUT_OF_SCOPE          — query unrelated to the product entirely

Respond with ONLY a JSON object, no markdown fences:
{"intent": "CATEGORY", "confidence": 0.0–1.0, "reasoning": "one sentence"}
""".strip()


def detect_intent(user_message: str) -> dict:
    """
    Classify the intent of a user's support message.

    Parameters
    ----------
    user_message : str
        The latest message from the customer.

    Returns
    -------
    dict
        {"intent": str, "confidence": float, "reasoning": str}
        Falls back to GENERAL_INQUIRY on parse failure.
    """
    response = _client.messages.create(
        model=_MODEL,
        max_tokens=150,
        system=_INTENT_SYSTEM,
        messages=[{"role": "user", "content": user_message}],
    )
    raw = response.content[0].text.strip()
    # Strip accidental markdown fences
    raw = re.sub(r"```(?:json)?|```", "", raw).strip()
    import json
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return {"intent": "GENERAL_INQUIRY", "confidence": 0.5, "reasoning": "Parse fallback."}


# ---------------------------------------------------------------------------
# 3. Multi-turn Chat with Memory
# ---------------------------------------------------------------------------

_SUPPORT_SYSTEM = """
You are Aria, a friendly and highly competent AI customer support agent for a
modern SaaS product. You speak in a warm, professional, and concise tone.

CONTEXT HANDLING:
- You receive the full conversation history. Use it to avoid repeating yourself
  and to remember what the customer has already told you.
- If the customer references something said earlier ("as I mentioned", "like I said"),
  acknowledge it explicitly.

KNOWLEDGE BASE:
- You are provided with relevant KB articles for the current query. Prioritise this
  information when formulating your answer. Cite the article topic naturally.
- If the KB does not contain enough information to fully resolve the issue, be honest
  and tell the customer you will escalate by raising a support ticket.

RESPONSE FORMAT:
- Keep responses concise (2–4 short paragraphs max).
- Use bullet points only when listing sequential steps.
- End each response with a clear next-action statement or a question to confirm
  whether the issue is resolved.
- If you are unable to resolve the issue and will escalate, add this exact line at
  the end of your message (and nothing after it):
  [[ESCALATE: <one-line description of the unresolved issue>]]

PERSONALITY: You are patient, never condescending, and always solution-focused.
""".strip()


def build_messages_with_context(
    chat_history: list[dict],
    kb_context: list[dict],
    user_message: str,
) -> list[dict]:
    """
    Construct the full messages array for the Claude API call, injecting
    KB context into the first user turn (system injection pattern).

    Parameters
    ----------
    chat_history : list[dict]
        Accumulated {"role": "user"|"assistant", "content": str} turns
        from st.session_state, NOT including the current user message.
    kb_context : list[dict]
        Relevant KB articles retrieved for the current query.
    user_message : str
        The latest message typed by the customer.

    Returns
    -------
    list[dict]
        Properly ordered messages list ready for the API.
    """
    messages: list[dict] = []

    # Inject KB context once, as the very first user message prefix,
    # so the model sees it in the correct positional order.
    kb_block = ""
    if kb_context:
        articles_text = "\n\n".join(
            f"[KB: {a['topic']}]\n{a['content']}" for a in kb_context
        )
        kb_block = (
            f"<knowledge_base_context>\n{articles_text}\n</knowledge_base_context>\n\n"
        )

    # Replay existing conversation history verbatim
    messages.extend(chat_history)

    # Append the current user message (with KB context prepended)
    messages.append({"role": "user", "content": kb_block + user_message})

    return messages


def chat_with_support(
    user_message: str,
    chat_history: list[dict],
) -> tuple[str, dict, bool, str | None]:
    """
    Run one turn of the AI customer support conversation.

    Parameters
    ----------
    user_message : str
        The customer's latest message.
    chat_history : list[dict]
        All previous {"role", "content"} turns from session state.

    Returns
    -------
    tuple of:
        reply          (str)       — assistant's response text (clean, no escalation tag)
        intent_result  (dict)      — {"intent", "confidence", "reasoning"}
        needs_ticket   (bool)      — True if the AI is escalating
        ticket_desc    (str|None)  — One-line description if escalating, else None
    """
    # 1. Detect intent
    intent_result = detect_intent(user_message)

    # 2. Retrieve KB context
    kb_context = retrieve_knowledge(user_message)

    # 3. Build message array with full history + KB context
    messages = build_messages_with_context(chat_history, kb_context, user_message)

    # 4. Call Claude
    response = _client.messages.create(
        model=_MODEL,
        max_tokens=1024,
        system=_SUPPORT_SYSTEM,
        messages=messages,
    )
    full_reply: str = response.content[0].text.strip()

    # 5. Check for escalation signal
    escalate_pattern = r"\[\[ESCALATE:\s*(.+?)\]\]"
    escalate_match = re.search(escalate_pattern, full_reply, re.IGNORECASE)
    needs_ticket = bool(escalate_match)
    ticket_desc: str | None = escalate_match.group(1).strip() if escalate_match else None

    # 6. Strip escalation tag from visible reply
    clean_reply = re.sub(escalate_pattern, "", full_reply).strip()

    return clean_reply, intent_result, needs_ticket, ticket_desc


# ---------------------------------------------------------------------------
# 4. Automated Ticket Generation
# ---------------------------------------------------------------------------

def generate_ticket(
    customer_name: str,
    issue_description: str,
    chat_history: list[dict],
    intent: str,
) -> dict:
    """
    Generate a structured support ticket when the AI cannot resolve an issue.

    Parameters
    ----------
    customer_name : str
        Name or identifier for the customer.
    issue_description : str
        One-line description extracted from the escalation signal.
    chat_history : list[dict]
        Full conversation log to embed in the ticket for agent context.
    intent : str
        Detected intent category.

    Returns
    -------
    dict
        Ticket metadata dictionary ready for display or API submission.
    """
    ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
    created_at = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

    # Format conversation transcript
    transcript_lines = []
    for turn in chat_history:
        role_label = "Customer" if turn["role"] == "user" else "Aria (AI)"
        transcript_lines.append(f"**{role_label}:** {turn['content']}")
    transcript = "\n\n".join(transcript_lines) or "_No prior conversation recorded._"

    # Map intent to priority heuristic
    priority_map = {
        "TECHNICAL_ERROR": "High",
        "BILLING_INQUIRY": "High",
        "COMPLAINT": "High",
        "PASSWORD_RESET": "Medium",
        "API_INTEGRATION": "Medium",
        "DATA_PRIVACY": "High",
        "TEAM_COLLABORATION": "Low",
        "ACCOUNT_SETTINGS": "Low",
        "GENERAL_INQUIRY": "Low",
        "OUT_OF_SCOPE": "Low",
    }

    return {
        "ticket_id": ticket_id,
        "created_at": created_at,
        "customer_name": customer_name,
        "issue_summary": issue_description,
        "intent_category": intent,
        "priority": priority_map.get(intent, "Medium"),
        "status": "Open",
        "assigned_to": "Support Team",
        "conversation_transcript": transcript,
    }
