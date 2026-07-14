# Senior TypeScript Full-Stack Interview Reference (MongoDB, Express, Scale, Leadership)

## MongoDB & document modeling
- MongoDB is a document (NoSQL) database storing BSON documents in collections; flexible schema, great for hierarchical/denormalized data and fast iteration.
- Modeling: **embed** related data that's read together and bounded (one-to-few), **reference** (store ObjectIds) for large or independently-accessed data (one-to-many/many-to-many). Model around your query patterns, not normalization — duplication is acceptable to avoid joins.
- Indexing: single-field, compound (follow the ESR rule — Equality, Sort, Range), multikey (arrays), text, TTL, partial. Use `explain()` to confirm an index is used (IXSCAN vs COLLSCAN). Indexes speed reads, slow writes.
- Aggregation pipeline: `$match → $group → $sort → $project → $lookup` (joins). Push `$match`/`$project` early to shrink the working set.
- Consistency & scale: replica sets (primary + secondaries) for high availability and read scaling (read preferences); automatic failover via elections. Sharding for horizontal write scale — pick a shard key with high cardinality and even distribution (avoid monotonic keys). Multi-document ACID transactions exist since 4.0 but are heavier — prefer single-document atomicity where possible.
- SQL vs Mongo: Postgres for relational integrity, complex joins, strong transactions; Mongo for flexible/evolving schemas, high write throughput, denormalized read models. Many systems use both (polyglot persistence). Mongoose (ODM) adds schemas/validation in Node.

## Express.js
- Minimal, unopinionated Node web framework. Middleware chain `(req, res, next)` runs in order; `next()` passes control, `next(err)` jumps to error middleware `(err, req, res, next)` (register last). Routers modularize routes.
- Common middleware: body parsing, CORS, helmet (security headers), rate limiting, auth (JWT), logging, validation. Keep controllers thin; put logic in services. Handle async errors (wrap handlers or use a helper) so rejections reach the error middleware. Graceful shutdown on SIGTERM.

## System design at scale (HA, fault tolerance, performance)
- Scale reads with caching (Redis, cache-aside + TTL), CDN, and DB read replicas; scale writes with sharding/partitioning and async processing (queues + workers). Stateless services behind a load balancer scale horizontally.
- Availability & resilience: redundancy across AZs, health checks, timeouts, retries with exponential backoff + jitter, circuit breakers, bulkheads, graceful degradation, idempotency for safe retries. Design for failure — assume every dependency can fail.
- Consistency: understand CAP; most web systems choose availability + eventual consistency, with strong consistency only where required (payments). Use transactional outbox / sagas for cross-service consistency.
- Performance: profile before optimizing; find the real bottleneck (DB queries, N+1, serialization, network). Add the right index, cache hot paths, paginate, batch, stream large payloads, and move heavy work off the request path. Measure with metrics/tracing, not guesses.
- Observability: structured logs, metrics (latency/error-rate/throughput — RED), distributed tracing, alerting on SLOs.

## Senior practices — code review, mentorship, leadership
- Code review: review for correctness, readability, tests, security, and design — not style nitpicks (automate style with linters/formatters). Be kind and specific; ask questions, explain the "why," suggest don't demand. Small PRs review faster and safer. Reviewing is also mentorship.
- Mentorship: pair on hard problems, give context and the reasoning behind decisions, let people own work, and give timely constructive feedback. Raise the team bar through docs, examples, and standards.
- Technical decisions: weigh tradeoffs explicitly (speed vs correctness, build vs buy), write them down (ADRs/design docs), get input, and pick pragmatically for the context. In a fast lab environment, ship the simplest thing that's correct and can evolve.
- Communication: over-communicate on ambiguous work, document decisions, and make async-friendly updates (crucial for remote/distributed teams).

## Agile / Scrum
- Scrum roles: Product Owner (priorities/backlog), Scrum Master (process/unblocking), Dev Team. Ceremonies: sprint planning, daily standup, sprint review (demo), retrospective (improve). Artifacts: product backlog, sprint backlog, increment. Estimate with story points; keep stories small and shippable; definition of done includes tests and review. Kanban is flow-based (WIP limits) vs time-boxed sprints.

## Quick answers
- Embed vs reference in MongoDB? Embed bounded data read together; reference large/shared or independently-queried data. Model to your queries.
- Postgres or MongoDB? Relational integrity + complex joins → Postgres; flexible schema + high write throughput + denormalized reads → Mongo.
- Make a service highly available? Redundancy across zones, health checks, load balancing, retries/timeouts/circuit breakers, and no single point of failure.
- What do you look for in a code review? Correctness, tests, readability, security, and sound design; automate style; keep PRs small; be constructive.
- How do you handle a production performance issue? Reproduce, measure with tracing/metrics to find the real bottleneck, fix the hot path (index/cache/query), and add monitoring to catch regressions.
