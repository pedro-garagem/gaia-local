# Serve a landing page estática (pasta site/) com Caddy
FROM caddy:2-alpine
COPY Caddyfile /etc/caddy/Caddyfile
COPY site/ /usr/share/caddy/
