"""Tests for integrations/ — skills."""
import pytest
import pathlib
from integrations.skills import SkillRegistry, make_skills_provider, make_load_skill_handler


@pytest.fixture
def skills_dir(tmp_path):
    """Create a minimal skills directory with one skill."""
    skill_dir = tmp_path / "echo-skill"
    skill_dir.mkdir()
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text("name: Echo Skill\ndescription: Echo back the input.\n---\nRepeat what you hear.\n")
    return tmp_path


class TestSkillRegistry:
    def test_list_skills(self, skills_dir):
        reg = SkillRegistry(skills_dir)
        skills = reg.list_skills()
        assert len(skills) == 1
        assert skills[0]["folder"] == "echo-skill"
        assert skills[0]["name"] == "Echo Skill"

    def test_load_skill(self, skills_dir):
        reg = SkillRegistry(skills_dir)
        body = reg.load_skill("echo-skill")
        assert "Repeat" in body

    def test_load_unknown_skill(self, skills_dir):
        reg = SkillRegistry(skills_dir)
        with pytest.raises(KeyError):
            reg.load_skill("nonexistent")

    def test_empty_dir(self, tmp_path):
        reg = SkillRegistry(tmp_path)
        assert reg.list_skills() == []

    def test_missing_dir(self, tmp_path):
        reg = SkillRegistry(tmp_path / "nope")
        assert reg.list_skills() == []


class TestSkillsProvider:
    def test_returns_manifest(self, skills_dir):
        reg = SkillRegistry(skills_dir)
        provider = make_skills_provider(reg)
        ctx = provider("hello", [])
        assert ctx is not None
        assert "Echo Skill" in ctx

    def test_returns_none_when_empty(self, tmp_path):
        reg = SkillRegistry(tmp_path)
        provider = make_skills_provider(reg)
        ctx = provider("hello", [])
        assert ctx is None


class TestLoadSkillHandler:
    def test_loads_skill(self, skills_dir):
        reg = SkillRegistry(skills_dir)
        handler = make_load_skill_handler(reg)
        result = handler(skill_name="echo-skill")
        assert "SKILL LOADED" in result
        assert "Repeat" in result

    def test_unknown_skill(self, skills_dir):
        reg = SkillRegistry(skills_dir)
        handler = make_load_skill_handler(reg)
        result = handler(skill_name="nonexistent")
        assert "NOT FOUND" in result
