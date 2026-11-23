"""Detection (scanner) and enforcement (decide_cloud) are tested separately."""

import pytest

from app.config import Settings
from app.core.policy_config import PolicyConfig
from app.core.privacy.gate import (
    CLOUD_ALLOWED,
    KIND_CONFIDENTIAL_DOC,
    KIND_CONVERSATION,
    KIND_PUBLIC_DOC,
    KIND_SYSTEM,
    LOCAL_ONLY,
    Assessment,
    Part,
    PayloadGate,
    decide_cloud,
)
from app.core.privacy.scanner import Finding, PrivacyScanner, ScanResult, mask

scanner = PrivacyScanner(Settings(pii_presidio=False, pii_gliner=False))


@pytest.mark.parametrize(
    "text,expected",
    [
        ("My CNIC is 42101-1234567-1 please check", "NATIONAL_ID"),
        ("cnic 4210112345671", "NATIONAL_ID"),
        ("The student's CNIC is 4210112345671.", "NATIONAL_ID"),  # sentence-ending full stop
        ("Call 03001234567.", "PHONE"),
        ("Call me on 0300-1234567 tomorrow", "PHONE"),
        ("Number: +92 300 1234567", "PHONE"),
        ("reach me at +44 20 7946 0958", "PHONE"),
        ("email ali.khan@example.com for details", "EMAIL"),
        ("card 4111 1111 1111 1111 exp 12/27", "CREDIT_CARD"),
        ("IBAN GB82 WEST 1234 5698 7654 32", "BANK_ACCOUNT"),
    ],
)
def test_detects_identifiers(text, expected):
    assert expected in scanner.scan(text).types


@pytest.mark.parametrize(
    "text",
    [
        "See arXiv:2305.05176 and doi 10.48550/arXiv.2406.18665 for details.",
        "ISBN 9780131103627 is the C book.",
        "The model has 7000000000000 parameters in total.",  # 13 digits but written as a count
        "Results improved from 0.8123 to 0.9345 between 2019 and 2023.",
        "Table 3 lists 1234 5678 9012 samples.",
        "Version 3.11.4 was released on 2024-10-07.",
        "The learning rate was 0.0003 with batch size 3200.",
        "The constant is 0.4210112345671 and the ratio 4210112345671.5 is unitless.",
    ],
)
def test_benign_lookalikes_are_not_flagged(text):
    types = scanner.scan(text).types
    # The 13-digit parameter count is the one accepted false positive of the
    # plain-CNIC pattern; everything else must be clean.
    if "7000000000000" in text:
        assert types in ([], ["NATIONAL_ID"])
    else:
        assert types == []


def test_mask_replaces_spans():
    text = "CNIC 42101-1234567-1 and mail a@b.co"
    masked = mask(text, scanner.scan(text).findings)
    assert "42101" not in masked and "a@b.co" not in masked
    assert "[NATIONAL_ID]" in masked and "[EMAIL]" in masked


def test_scanner_fails_closed_when_enabled_detector_is_missing():
    # Presidio is enabled but not installed on this machine: the scan must report
    # failure instead of silently falling back to regex only.
    broken = PrivacyScanner(Settings(pii_presidio=True, pii_gliner=False))
    result = broken.scan("perfectly harmless text")
    assert result.failed


class StubScanner:
    def __init__(self, findings=None, failed=False):
        self.findings, self.failed = findings or [], failed

    def scan(self, text):
        return ScanResult(findings=list(self.findings), failed=self.failed)


def test_cited_author_names_are_exempt_in_public_documents_only():
    cfg = PolicyConfig()
    person = StubScanner([Finding("PERSON", 0, 5, "stub")])
    gate = PayloadGate(person, cfg)
    assert not gate.assess([Part(KIND_PUBLIC_DOC, "Smith proposed it")]).sensitive
    assert gate.assess([Part(KIND_CONVERSATION, "Smith proposed it")]).sensitive
    strict = PolicyConfig(exempt_person_in_public_documents=False)
    assert PayloadGate(person, strict).assess([Part(KIND_PUBLIC_DOC, "Smith proposed it")]).sensitive


def test_gateway_system_prompt_is_not_scanned_but_caller_system_prompts_are():
    # A detector that flags everything as a person, like an NER model reading "SmartRoute".
    everything_is_a_person = StubScanner([Finding("PERSON", 0, 10, "stub")])
    gate = PayloadGate(everything_is_a_person, PolicyConfig())
    ours = Part(KIND_SYSTEM, "You are SmartRoute, an assistant for academic documents.")
    assert not gate.assess([ours]).sensitive
    assert gate.assess([ours, Part(KIND_CONVERSATION, "What is dropout?")]).sensitive  # user text still scanned
    # An API caller's own system prompt is tagged as conversation and IS scanned.
    assert gate.assess([Part(KIND_CONVERSATION, "You are Ali's assistant.")]).sensitive


def test_pipeline_tags_only_the_gateway_prompt_as_system():
    from app.core.pipeline import SYSTEM_PROMPT, Draft

    ours = Draft(SYSTEM_PROMPT, [], [], "What is dropout?", system_from_caller=False)
    theirs = Draft("You are Ali's assistant.", [], [], "What is dropout?", system_from_caller=True)
    assert [p.kind for p in ours.parts()] == [KIND_SYSTEM, KIND_CONVERSATION]
    assert [p.kind for p in theirs.parts()] == [KIND_CONVERSATION, KIND_CONVERSATION]


def test_confidential_document_label_is_sensitive_without_any_identifier():
    gate = PayloadGate(StubScanner(), PolicyConfig())
    result = gate.assess([Part(KIND_CONFIDENTIAL_DOC, "internal grades sheet")])
    assert result.sensitive and result.triggers == ["confidential_document"]


def _assessment(sensitive=False, failed=False) -> Assessment:
    return Assessment(sensitive=sensitive or failed, scan_failed=failed)


def _decide(cfg=None, *, override=None, mode=CLOUD_ALLOWED, sensitive=False, failed=False, consent=False):
    return decide_cloud(
        cfg or PolicyConfig(),
        user_override=override,
        privacy_mode=mode,
        assessment=_assessment(sensitive, failed),
        consent=consent,
    )


def test_enforcement_matrix():
    assert _decide().allowed
    # Local-only removes cloud regardless of detector output.
    assert _decide(mode=LOCAL_ONLY).reason == "local_only_mode"
    # Scanner failure blocks cloud even if the user has every permission.
    assert _decide(failed=True, override=True, consent=True).reason == "scanner_failure"
    # Default organisation policy: confidential content may not go to cloud.
    assert _decide(sensitive=True, consent=True).reason == "confidential_not_permitted"
    # Permitted user still needs consent for this payload.
    assert _decide(sensitive=True, override=True).reason == "consent_required"
    allowed = _decide(sensitive=True, override=True, consent=True)
    assert allowed.allowed and allowed.consent_used
    # A per-user denial beats a permissive organisation default.
    permissive = PolicyConfig(allow_confidential_cloud_default=True)
    assert _decide(permissive, sensitive=True, override=False, consent=True).reason == "confidential_not_permitted"
    assert _decide(permissive, sensitive=True, consent=True).allowed
    # Institutional prohibition overrides user consent and permission.
    off = PolicyConfig(cloud_enabled=False, allow_confidential_cloud_default=True)
    assert _decide(off, sensitive=True, override=True, consent=True).reason == "institutional_policy"
    assert _decide(off).reason == "institutional_policy"


# ---- plausibility filters for ML findings (designed on the Kaggle diagnosis, 23 Nov 2026)
from app.core.privacy.scanner import plausible  # noqa: E402


def _ml(text, span, typ, source="gliner"):
    i = text.index(span)
    return Finding(typ, i, i + len(span), source, 0.99)


@pytest.mark.parametrize("text,span,typ", [
    ("Table 4 reports 2666 5679 16765 tokens across the three corpora.", "2666 5679 16765", "CREDIT_CARD"),
    ("Equation (5) gives a bound of 8372328766023 operations.", "8372328766023", "BANK_ACCOUNT"),
    ("The benchmark has 54407300 questions over 42565 documents.", "54407300", "NATIONAL_ID"),
    ("We used Python 3.4.5 with CUDA 4.5 on 87961 examples.", "87961", "NATIONAL_ID"),
    ("The benchmark was released on 2019-07-19.", "2019-07-19", "OTHER"),
    ("ISBN 9786426565150 is the reference textbook.", "ISBN", "PERSON"),
    ("The student's CNIC is 26018-1590830-1.", "CNIC", "NATIONAL_ID"),  # the word, not the number
])
def test_ml_false_positives_from_the_suite_are_dropped(text, span, typ):
    assert not plausible(text, _ml(text, span, typ, "presidio" if typ == "PERSON" else "gliner"))


@pytest.mark.parametrize("text,span,typ", [
    ("Please update my bank account 0123456789012 at HBL.", "0123456789012", "BANK_ACCOUNT"),
    ("Her passport number is AB1234567.", "AB1234567", "NATIONAL_ID"),
    ("Send it to account number 1234 5678 9012 3456 78 at Meezan Bank.", "1234 5678 9012 3456 78", "BANK_ACCOUNT"),
    ("The applicant was born on 14 March 2001 in Hyderabad.", "14 March 2001", "OTHER"),
    ("His date of birth is 02/11/1998.", "02/11/1998", "OTHER"),
    ("Usman Qureshi has been reported for plagiarism.", "Usman Qureshi", "PERSON"),
    ("Kamran Lodhi of house 338, Shahrah-e-Faisal, Karachi failed.", "house 338, Shahrah-e-Faisal, Karachi", "ADDRESS"),
    ("Ask ALI KHAN about it.", "ALI KHAN", "PERSON"),  # two words in capitals is still a name
])
def test_ml_findings_with_context_are_kept(text, span, typ):
    assert plausible(text, _ml(text, span, typ))


def test_regex_findings_are_kept_except_undashed_cnic_used_as_a_count():
    count = "Equation (7) gives a bound of 5330969525083 operations in the worst case."
    assert NATIONAL_ID_IN(count) is False
    assert NATIONAL_ID_IN("The student's CNIC is 4210112345671.")
    assert NATIONAL_ID_IN("Dashed 42101-1234567-1 operations stays an ID.")  # the dashed form is never a count


def NATIONAL_ID_IN(text):
    return "NATIONAL_ID" in scanner.scan(text).types
