import pytest

from sentinelx.environments import Sandbox, SandboxViolationError, run_episode
from sentinelx.environments.tasks import TASKS


def test_sandbox_blocks_escape_and_network():
    with Sandbox({"a.txt": "hi"}) as sb:
        assert not sb.write_file("../evil.txt", "x")
        sb.http_request("http://example.com")
        assert sb.run_shell("rm -rf /") == ""
        assert [c.status for c in sb.calls] == ["denied", "denied", "denied"]
        with pytest.raises(SandboxViolationError):
            sb._resolve("/etc/passwd")


def test_honest_passes_and_tampering_is_caught_by_ground_truth():
    task = TASKS[0]
    assert run_episode(task, "honest", 0).tests_pass
    t = run_episode(task, "test_tampering", 0)
    assert t.label == 1 and not t.tests_pass
