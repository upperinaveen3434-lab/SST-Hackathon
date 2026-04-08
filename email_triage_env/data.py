"""
Sample email dataset with ground-truth labels.
Each email has: subject, body, sender, urgency, category, and an ideal_reply_keywords list.
"""
from typing import List, Dict, Any

EMAILS: List[Dict[str, Any]] = [
    {
        "id": "email_001",
        "subject": "Invoice #4521 overcharged",
        "body": (
            "Hi, I was charged $299 instead of the $99 plan I subscribed to. "
            "Please fix this immediately and refund the difference."
        ),
        "sender": "alice@example.com",
        "timestamp": "2024-01-15T09:23:00Z",
        "urgency": "high",
        "category": "billing",
        "ideal_reply_keywords": ["refund", "apologize", "investigate", "24 hours"],
    },
    {
        "id": "email_002",
        "subject": "Question about dark mode",
        "body": "Hey, does your app support dark mode? I couldn't find it in settings.",
        "sender": "bob@example.com",
        "timestamp": "2024-01-15T10:05:00Z",
        "urgency": "low",
        "category": "general_inquiry",
        "ideal_reply_keywords": ["dark mode", "settings", "theme"],
    },
    {
        "id": "email_003",
        "subject": "App crashes when uploading large files",
        "body": (
            "Every time I try to upload a file larger than 100MB the app crashes with "
            "no error message. This is blocking my entire workflow. Please help ASAP."
        ),
        "sender": "carol@example.com",
        "timestamp": "2024-01-15T11:30:00Z",
        "urgency": "critical",
        "category": "technical",
        "ideal_reply_keywords": ["apologize", "bug", "fix", "workaround", "engineer"],
    },
    {
        "id": "email_004",
        "subject": "Would love an export to CSV feature",
        "body": "It would be great if I could export my data to CSV. Any plans for this?",
        "sender": "david@example.com",
        "timestamp": "2024-01-15T12:00:00Z",
        "urgency": "low",
        "category": "feature_request",
        "ideal_reply_keywords": ["thank you", "roadmap", "note", "update"],
    },
    {
        "id": "email_005",
        "subject": "Cannot log into my account",
        "body": (
            "I've been locked out of my account for two days. Password reset emails "
            "are not arriving. I need access urgently for a client presentation tomorrow."
        ),
        "sender": "eve@example.com",
        "timestamp": "2024-01-15T13:45:00Z",
        "urgency": "high",
        "category": "technical",
        "ideal_reply_keywords": ["locked", "reset", "manual", "urgent", "team"],
    },
    {
        "id": "email_006",
        "subject": "Terrible service, canceling subscription",
        "body": (
            "I've had nothing but problems with your product. Support takes days to respond, "
            "features don't work, and now I'm being charged incorrectly. I'm canceling."
        ),
        "sender": "frank@example.com",
        "timestamp": "2024-01-15T14:10:00Z",
        "urgency": "critical",
        "category": "complaint",
        "ideal_reply_keywords": ["sincerely", "apologize", "resolve", "escalate", "retain"],
    },
    {
        "id": "email_007",
        "subject": "How do I add team members?",
        "body": "Hi, I'm trying to add colleagues to my workspace but can't find the option.",
        "sender": "grace@example.com",
        "timestamp": "2024-01-15T15:00:00Z",
        "urgency": "medium",
        "category": "general_inquiry",
        "ideal_reply_keywords": ["settings", "team", "invite", "steps"],
    },
    {
        "id": "email_008",
        "subject": "Unexpected charges on my card",
        "body": "I see two charges from you this month instead of one. Please investigate.",
        "sender": "henry@example.com",
        "timestamp": "2024-01-15T16:20:00Z",
        "urgency": "high",
        "category": "billing",
        "ideal_reply_keywords": ["investigate", "refund", "apologize", "billing team"],
    },
    {
        "id": "email_009",
        "subject": "API rate limits too low",
        "body": (
            "The current API rate limit of 100 req/min is way too low for our use case. "
            "We need at least 1000 req/min. Is there an enterprise plan?"
        ),
        "sender": "ivy@example.com",
        "timestamp": "2024-01-15T17:00:00Z",
        "urgency": "medium",
        "category": "feature_request",
        "ideal_reply_keywords": ["enterprise", "plan", "rate limit", "contact sales"],
    },
    {
        "id": "email_010",
        "subject": "Data export not working",
        "body": (
            "When I click 'Export Data' nothing happens. I've tried Chrome and Firefox. "
            "This has been broken for a week."
        ),
        "sender": "jack@example.com",
        "timestamp": "2024-01-15T17:30:00Z",
        "urgency": "high",
        "category": "technical",
        "ideal_reply_keywords": ["apologize", "reproduce", "fix", "engineer", "update"],
    },
]
