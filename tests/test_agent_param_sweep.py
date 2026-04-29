import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SWEEP_SCRIPT = REPO_ROOT / "bdi_bench" / "run" / "run_agent_param_sweep.sh"


def test_agent_param_sweep_dry_run_wraps_run_agent_proxy_without_running_api():
    result = subprocess.run(
        ["bash", str(SWEEP_SCRIPT)],
        cwd=REPO_ROOT,
        env={
            "PATH": "/usr/bin:/bin",
            "DRY_RUN": "1",
            "REPEATS": "1",
        },
        text=True,
        capture_output=True,
        check=True,
    )

    output = result.stdout
    assert output.count("DRY RUN config=") == 6
    assert "Runner: " in output
    assert "bdi_bench/run/run_agent_proxy.sh" in output
    assert "API keys: inherited from run_agent_proxy.sh" in output
    assert "SWEEP_KEY_TAGS" not in output
    assert "SPLIT_NAME=pilot" in output
    assert "AGENT_EXTRACT_TEMPERATURE=0.0" in output
    assert "AGENT_JUDGE_TEMPERATURE=0.0" in output
    assert "AGENT_VERIFY_MODE=lexical" in output
    assert "AGENT_LINK_POLICY=strict" in output
    assert "AGENT_SUPPORT_LABELS=supported" in output
