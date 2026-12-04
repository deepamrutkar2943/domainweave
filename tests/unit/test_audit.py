"""Unit tests for the Audit subsystem."""

from domainweave.tools.audit import AuditEvent, AuditEventType, AuditSink


class TestAuditSubsystem:
    def test_record_audit_event(self) -> None:
        sink = AuditSink()
        event = AuditEvent(
            event_type=AuditEventType.POLICY_DECISION,
            request_id="req_test_123",
            domain_id="payments",
            tool_name="lookup_payment_status",
            principal_id="anonymous",
            decision="allow",
        )

        sink.record(event)
        assert len(sink.events) == 1
        assert sink.events[0].request_id == "req_test_123"
        assert sink.events[0].domain_id == "payments"
        assert sink.events[0].decision == "allow"

    def test_audit_sink_clear(self) -> None:
        sink = AuditSink()
        sink.record(
            AuditEvent(
                event_type=AuditEventType.TOOL_EXECUTION,
                request_id="req_1",
                domain_id="general",
                tool_name="tool_1",
            )
        )
        assert len(sink.events) == 1
        sink.clear()
        assert len(sink.events) == 0

    def test_generate_unique_request_id(self) -> None:
        id1 = AuditSink.generate_request_id()
        id2 = AuditSink.generate_request_id()
        assert id1 != id2
        assert len(id1) > 10
