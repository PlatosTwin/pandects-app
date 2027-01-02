# syntax = docker/dockerfile:1

# Keep in sync with package.json engines (Node 24.x)
ARG NODE_VERSION=24
FROM node:${NODE_VERSION}-slim AS base

LABEL fly_launch_runtime="Vite"

# Vite app lives here
WORKDIR /app/frontend

# Set production environment
ENV NODE_ENV="production"


# Throw-away build stage to reduce size of final image
FROM base AS build

# Vite env vars are baked in at build time; pass as Docker build args (configured in fly.toml).
ARG VITE_API_BASE_URL
ENV VITE_API_BASE_URL="${VITE_API_BASE_URL}"

# Install node modules
COPY frontend/package-lock.json frontend/package.json ./
RUN npm ci --include=dev

# Copy application code and the repo-root license consumed by the frontend build
COPY frontend ./
COPY LICENSE.md /app/LICENSE.md
COPY branding /app/branding
COPY bulk/changelog/changelog.yml /app/bulk/changelog/changelog.yml

# Build application
RUN npm run build


# Final stage for app image. A fixed version, so that a deploy never brings a
# new nginx by itself. Dependabot proposes the next one.
FROM nginx:1.31.11

# clear out nginx’s html folder
RUN rm -rf /usr/share/nginx/html/*

# copy spa build into nginx root
COPY --from=build /app/frontend/dist/spa/. /usr/share/nginx/html/

# overwrite default config with an SPA-friendly one
COPY frontend/nginx.conf /etc/nginx/conf.d/default.conf

# The agreement pages and their sitemaps are built by the nginx JavaScript
# module, which the image has but does not load by default.
COPY --from=build /app/frontend/dist/nginx/pages.js /etc/nginx/njs/pages.js
COPY frontend/nginx/pages-api.conf.template /etc/nginx/templates/
COPY frontend/nginx/data /srv/agreement-pages
RUN sed -i '1i load_module modules/ngx_http_js_module.so;' /etc/nginx/nginx.conf
ENV NGINX_ENTRYPOINT_LOCAL_RESOLVERS=1
ARG VITE_API_BASE_URL=https://api.pandects.org
ENV PAGES_API_ORIGIN="${VITE_API_BASE_URL}"

EXPOSE 80
CMD [ "nginx", "-g", "daemon off;" ]
