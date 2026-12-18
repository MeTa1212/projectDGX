"""Campus client.   python federated_clients/campus_client.py [--config ...] [--server-address host:port]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from federated_clients.client_common import main  # noqa: E402

if __name__ == "__main__":
    main("campus")
