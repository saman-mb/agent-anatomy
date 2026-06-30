"""Tests for ops/ — tenant, prompt registry, evals."""
import pytest
from ops.tenant import TenantRegistry
from ops.prompt_registry import PromptRegistry
from ops.evals import contains, exact_match


class TestTenantRegistry:
    def test_register_and_check(self, tmp_db):
        tm = TenantRegistry(tmp_db)
        tm.register_tenant("acme", token_budget_per_day=1000, rate_limit_rpm=10)
        stats = tm.usage_stats("acme")
        assert stats["tenant_id"] == "acme"

    def test_check_and_record(self, tmp_db):
        tm = TenantRegistry(tmp_db)
        tm.register_tenant("acme", token_budget_per_day=10000, rate_limit_rpm=100)
        result = tm.check_and_record("acme", tokens_used=50)
        assert "allowed" in result

    def test_usage_stats(self, tmp_db):
        tm = TenantRegistry(tmp_db)
        tm.register_tenant("acme", token_budget_per_day=1000, rate_limit_rpm=10)
        tm.check_and_record("acme", tokens_used=100)
        stats = tm.usage_stats("acme")
        assert stats["today_tokens_used"] == 100

    def test_namespace_session(self, tmp_db):
        tm = TenantRegistry(tmp_db)
        ns = tm.namespace_session("acme", "sess_123")
        assert "acme" in ns
        assert "sess_123" in ns


class TestPromptRegistry:
    def test_register_and_render(self, tmp_db):
        pr = PromptRegistry(tmp_db)
        pr.register("greet", "Hello {user}!")
        rendered = pr.render("greet", user="World")
        assert rendered == "Hello World!"

    def test_versioning(self, tmp_db):
        pr = PromptRegistry(tmp_db)
        pr.register("greet", "Hello {user}!", version="v1")
        pr.register("greet", "Hi {user}!", version="v2")
        v1 = pr.render("greet", "v1", user="Sam")
        v2 = pr.render("greet", "v2", user="Sam")
        assert v1 == "Hello Sam!"
        assert v2 == "Hi Sam!"

    def test_list_versions(self, tmp_db):
        pr = PromptRegistry(tmp_db)
        pr.register("greet", "Hello!", version="v1")
        pr.register("greet", "Hi!", version="v2")
        versions = pr.list_versions("greet")
        assert len(versions) == 2

    def test_ab_assign(self, tmp_db):
        pr = PromptRegistry(tmp_db)
        pr.register("greet", "Hello!", version="v1")
        pr.register("greet", "Hi!", version="v2")
        variant = pr.ab_assign("greet", "session_abc", ["v1", "v2"])
        assert variant in ["v1", "v2"]


class TestEvals:
    def test_contains_match(self):
        assert contains("The answer is 42", "42") is True

    def test_contains_no_match(self):
        assert contains("The answer is 42", "99") is False

    def test_exact_match(self):
        assert exact_match("42", "42") is True
        assert exact_match("42", "43") is False
