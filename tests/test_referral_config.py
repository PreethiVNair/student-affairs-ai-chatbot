
import yaml
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERRAL_PATH = PROJECT_ROOT / "configs" / "referral.yaml"


def load_referrals():
    with open(REFERRAL_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def test_referral_file_exists():
    assert REFERRAL_PATH.exists()


def test_referral_resources_have_required_fields():
    data = load_referrals()

    assert "resources" in data
    assert len(data["resources"]) > 0

    required_fields = [
        "id",
        "name",
        "contact",
        "source_url",
        "verified_on"
    ]

    for resource in data["resources"]:
        for field in required_fields:
            assert resource.get(field), (
                f"Missing {field} in {resource.get('id')}"
            )


def test_no_placeholder_values():
    data = load_referrals()

    placeholders = [
        "placeholder",
        "todo",
        "tbd",
        "replace_me",
        "your_contact"
    ]

    for resource in data["resources"]:
        values = str(resource).lower()

        for placeholder in placeholders:
            assert placeholder not in values, (
                f"Placeholder found in {resource.get('id')}"
            )


def test_emergency_and_crisis_contacts_exist():
    data = load_referrals()

    resource_ids = {
        resource["id"] for resource in data["resources"]
    }

    assert "emergency_services" in resource_ids
    assert "suicide_crisis_helpline" in resource_ids


def test_ssa_route_is_present():
    data = load_referrals()

    resource_ids = {
        resource["id"] for resource in data["resources"]
    }

    assert "ssa" in resource_ids, (
        "Verified Student Success Advisor (SSA) route is missing.")
