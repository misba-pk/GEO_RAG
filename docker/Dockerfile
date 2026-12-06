# PostgreSQL 16 with pgvector (embeddings) + PostGIS (spatial) in one image.
# We start from the pgvector image because it is built on a current Debian version,
# so PostgreSQL's package server still serves it (the older PostGIS image no longer can).
FROM pgvector/pgvector:pg16
RUN apt-get update \
 && apt-get install -y --no-install-recommends postgresql-16-postgis-3 \
 && rm -rf /var/lib/apt/lists/*