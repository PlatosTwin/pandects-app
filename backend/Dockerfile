# syntax=docker/dockerfile:1

ARG PYTHON_VERSION=3.11
ARG NODE_VERSION=24

# The email templates render with Node at send time (emails/README.md). Take
# Node from the official image so it matches .nvmrc, not Debian's package.
FROM node:${NODE_VERSION}-slim AS node

FROM python:${PYTHON_VERSION}-slim

COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/npm
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm && \
    ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx

RUN python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel

LABEL fly_launch_runtime="flask"

# Give large buffers back to the system after use. Without this, glibc raises the limit
# after the first one, and each of the 8 threads then keeps about 20 MB.
ENV MALLOC_MMAP_THRESHOLD_=131072

WORKDIR /code

RUN mkdir -p /code/backend
COPY backend/requirements.txt /code/backend/requirements.txt
RUN mkdir -p /code/emails
COPY emails/package.json /code/emails/package.json
COPY emails/package-lock.json /code/emails/package-lock.json
RUN pip3 install -r /code/backend/requirements.txt
RUN npm ci --omit=dev --prefix /code/emails

COPY backend /code/backend
COPY emails /code/emails

# The app user cannot write here, so compile now and not at each start.
RUN python3 -m compileall -q /code/backend
# If someone breaks into the app, they are not root in the container.
RUN useradd --create-home app
USER app

EXPOSE 8080

CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--workers", "2", "--threads", "4", "--timeout", "60", "backend.app:app"]
