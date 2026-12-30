"""lerobot-policy-server with the x14fpga plugin registered. Extra CLI flags override the yaml."""
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import x14fpga  # noqa: F401  registers the policy type before the config is parsed

from lerobot.scripts.lerobot_policy_server import main

if not any(a.startswith("--config_path") for a in sys.argv[1:]):
    sys.argv.insert(1, f"--config_path={HERE / 'server_x14fpga.yaml'}")
main()
