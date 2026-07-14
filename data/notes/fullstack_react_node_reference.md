# Fullstack (React / Node.js / TypeScript / PostgreSQL / AWS) Interview Reference

## TypeScript
- Superset of JS adding static types, compiled (erased) to JS. Catches errors at build time, improves refactoring and editor tooling.
- `interface` vs `type`: both describe shapes; interfaces are extendable/mergeable, types can express unions/intersections/mapped/conditional types. Generics `<T>` for reusable, type-safe utilities. `unknown` (safe any) vs `any` (opt-out). Discriminated unions + exhaustive `switch` for safe state handling. `strict` mode (strictNullChecks) is the standard baseline.
- Shared types across frontend and backend (monorepo) keep API contracts honest.

## Node.js & NestJS
- Node: single-threaded event loop (libuv), non-blocking I/O — great for I/O-heavy APIs, poor for CPU-bound work (offload to worker threads / separate services). async/await over Promises; never block the loop.
- NestJS: opinionated TypeScript backend framework on Express/Fastify. Core concepts: **Modules** (feature boundaries), **Controllers** (route handlers), **Providers/Services** (business logic), **Dependency Injection** (constructor-injected, testable). Pipes (validation/transform, e.g. class-validator DTOs), Guards (authz, e.g. JWT), Interceptors (cross-cutting: logging, caching, response shaping), Filters (error handling). Built-in support for microservices (transport layers), queues (@nestjs/bull), config, and testing.

## REST API design at scale
- Resource-oriented URLs, correct verbs (GET/POST/PUT/PATCH/DELETE) and status codes; consistent error envelopes. Versioning (`/v1`). Pagination (cursor > offset for large sets), filtering, sorting. Idempotency keys for safe retries on writes. Rate limiting, auth (JWT/OAuth), input validation, and clear contracts (OpenAPI). Statelessness enables horizontal scaling behind a load balancer.

## PostgreSQL & data modeling
- Relational modeling: normalize to remove redundancy (1NF→3NF), use foreign keys for integrity; denormalize deliberately for read performance. Pick correct types (uuid, timestamptz, jsonb, numeric for money).
- **Indexing**: B-tree (default, equality/range/sort), GIN (jsonb, full-text, arrays), partial and composite indexes (order columns by selectivity; leftmost-prefix rule). Indexes speed reads but slow writes and cost storage. Use `EXPLAIN (ANALYZE, BUFFERS)` to see the plan; watch for seq scans on large tables, missing indexes, and N+1 queries.
- **Transactions & ACID**: BEGIN/COMMIT/ROLLBACK; isolation levels (Read Committed default → Repeatable Read → Serializable) trade concurrency for anomaly protection. Postgres uses MVCC (readers don't block writers). Beware deadlocks and long-held locks.
- **Performance**: connection pooling (PgBouncer), avoid N+1 (JOIN or dataloader/batching), select only needed columns, keyset pagination, materialized views for heavy aggregates, `VACUUM`/autovacuum to reclaim bloat. Read replicas for scaling reads; partitioning for very large tables.

## Redis, queues & background workers
- Redis: in-memory store for caching (cache-aside pattern, TTLs), sessions, rate limiting, pub/sub, and as a queue backend. Fast but volatile (configure persistence if needed). Watch cache invalidation and stampedes (use locks / stale-while-revalidate).
- Background jobs: offload slow/async work (emails, image processing, webhooks) to a queue (BullMQ/Bull on Redis, SQS) processed by workers. Design jobs to be idempotent and retryable with backoff; use dead-letter queues for poison messages. Decouples request latency from heavy work.

## Microservices vs serverless
- Microservices: independently deployable services with clear boundaries; enable team autonomy and independent scaling, at the cost of distributed-systems complexity (network, consistency, observability). Communicate via REST/gRPC or async events (queues). Prefer a modular monolith until scale/team size justifies splitting.
- Serverless (AWS Lambda): event-driven functions, auto-scaling, pay-per-use; great for spiky/glue workloads. Tradeoffs: cold starts, execution limits, statelessness (state in a DB/cache).

## AWS essentials
- Compute: EC2 (VMs), ECS/Fargate (containers), Lambda (functions). Storage: S3 (objects), EBS. Database: RDS/Aurora (managed Postgres), ElastiCache (Redis). Networking: VPC, ALB (load balancing), CloudFront (CDN), Route 53 (DNS). Messaging: SQS (queues), SNS. IAM for least-privilege access; CloudWatch for logs/metrics/alarms. Secrets Manager/SSM for config.

## CI/CD, DevOps & reliability
- CI: on each PR run lint + type-check + tests + build; block merge on failure. CD: automated deploys (blue-green/canary/rolling) to reduce risk; migrations run safely (expand-then-contract). Infra as code (Terraform/CDK) for reproducible environments. Containers (Docker) + orchestration (ECS/Kubernetes).
- Reliability/observability: structured logging, metrics (RED/USE), distributed tracing, alerting on SLOs. Graceful shutdown, health checks, timeouts, retries with backoff, circuit breakers, idempotency. Design for failure; make failure modes explicit.

## Fullstack quick answers
- Why NestJS? Structure, DI, and TypeScript-first ergonomics make large backends maintainable and testable vs bare Express.
- Prevent N+1 in an API? Batch/JOIN queries, use a dataloader, or eager-load relations; verify with EXPLAIN.
- Scale a read-heavy endpoint? Cache in Redis (cache-aside + TTL), add DB indexes/read replicas, paginate, and CDN static responses.
- Handle a slow third-party call in a request? Move it to a background job/queue and return early; notify via webhook/polling.
- Ensure safe retries on a payment endpoint? Idempotency keys + a transactional outbox so a retry doesn't double-charge.
- Keep frontend and backend contracts in sync? Shared TypeScript types (monorepo) and/or generated clients from OpenAPI.
