"""Create fresh credentials and a new local protected Flower experiment."""
import argparse
import datetime as dt
import ipaddress
import sys
import uuid
from pathlib import Path
import yaml
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization as ser
from cryptography.hazmat.primitives.asymmetric import rsa

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.config import load_config
from shared.model import get_parameters, initial_model
from shared.protected import directory, provision


def tls(folder):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "localhost")])
    now = dt.datetime.now(dt.timezone.utc)
    san = x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
                                       x509.DNSName("localhost")])
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - dt.timedelta(minutes=1)).not_valid_after(now + dt.timedelta(days=1))
            .add_extension(san, critical=False).sign(key, hashes.SHA256()))
    (folder / "root.pem").write_bytes(cert.public_bytes(ser.Encoding.PEM))
    (folder / "server/key.pem").write_bytes(key.private_bytes(
        ser.Encoding.PEM, ser.PrivateFormat.PKCS8, ser.NoEncryption()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="pilot.yaml")
    parser.add_argument("--rounds", type=int, default=3)
    a = parser.parse_args()
    cfg = load_config(a.config)
    uid = uuid.uuid4().hex
    cfg["private_dir"] = ".private/" + uid
    cfg["paths"]["shared_dir"] += "/protected/" + uid
    cfg["federated"].update(rounds=a.rounds, server_address="127.0.0.1:18443")
    folder = directory(cfg)
    provision(folder, [x.shape for x in get_parameters(initial_model(cfg))], a.rounds)
    tls(folder)
    root = cfg.pop("_root")
    (root / "protected.yaml").write_text(yaml.safe_dump(cfg))
    print("Created one-use protected.yaml", uid)
