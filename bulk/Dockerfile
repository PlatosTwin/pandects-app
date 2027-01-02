FROM python:3.12-slim-bookworm

# MariaDB updates mariadb_repo_setup in place. When it changes, the checksum
# check fails the build: read the new script, then update this hash.
# Pinned: script version 2026-12-01.
ARG MARIADB_REPO_SETUP_SHA256=8481e29c97100ed53465c0444e35eba044085dd7cea9c20f2484d12e73528d16

# Install MariaDB client, mydumper, and system tools
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      gnupg \
      lsb-release \
    && curl -fLsS -o /tmp/mariadb_repo_setup \
      https://downloads.mariadb.com/MariaDB/mariadb_repo_setup \
    && echo "${MARIADB_REPO_SETUP_SHA256}  /tmp/mariadb_repo_setup" | sha256sum -c - \
    && bash /tmp/mariadb_repo_setup --mariadb-server-version=11.8 \
    && rm /tmp/mariadb_repo_setup \
    && apt-get install -y --no-install-recommends \
      mariadb-client \
      mydumper \
      bash \
      gzip \
      openssl \
    && rm -rf /var/lib/apt/lists/*

# Install the pinned Python dependencies (restore_from_r2.py needs boto3)
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy the restore script and the modules it imports
COPY restore_from_r2.py bulk_common.py table_lists.py /app/
COPY public_tables.txt private_restore_tables.txt /app/

# Verify
CMD ["bash", "-lc", "echo bulk image ready"]
