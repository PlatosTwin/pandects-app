"""Check the public TLS connections a current OpenSSL client negotiates."""

import subprocess
import sys


HOSTS = ("pandects.org", "www.pandects.org", "api.pandects.org", "docs.pandects.org", "bulk.pandects.org")


def check(host: str) -> bool:
    # Leave the client's normal group preferences intact so we detect fallback.
    try:
        result = subprocess.run(
            [
                "openssl", "s_client", "-brief", "-connect", f"{host}:443",
                "-servername", host, "-verify_hostname", host, "-verify_return_error",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"{host}: {exc}", file=sys.stderr)
        return False
    lines = result.stdout.splitlines()
    if result.returncode or "Verification: OK" not in lines or "Negotiated TLS1.3 group: X25519MLKEM768" not in lines:
        print(f"{host}: could not confirm hybrid TLS with this client\n{result.stdout}", file=sys.stderr)
        return False
    print(f"{host}: TLS 1.3, X25519MLKEM768, certificate verified")
    return True


if __name__ == "__main__":
    results = [check(host) for host in HOSTS]
    sys.exit(0 if all(results) else 1)
