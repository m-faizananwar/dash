# Node.js Interview Reference

## Runtime & Event Loop
- Node.js is a single-threaded, event-driven JavaScript runtime built on Google's V8 engine, using libuv for the event loop and asynchronous non-blocking I/O.
- The event loop lets a single thread handle many concurrent connections: I/O (file, network, DB) is offloaded to libuv's thread pool / the OS, and callbacks are queued back when the work completes.
- Event loop phases (in order): timers (setTimeout/setInterval), pending callbacks, idle/prepare, poll (I/O), check (setImmediate), close callbacks.
- Microtasks vs macrotasks: `process.nextTick` callbacks and resolved Promise callbacks (microtasks) run AFTER the current operation and BEFORE the event loop continues to the next phase. `process.nextTick` fires before Promise microtasks. `setImmediate` (check phase) vs `setTimeout(fn,0)` (timers phase) — inside an I/O cycle setImmediate runs first.
- The libuv thread pool (default size 4, `UV_THREADPOOL_SIZE`) handles fs, dns, crypto, zlib — CPU-bound or blocking work. Network I/O uses the OS async facilities, not the pool.

## Asynchrony
- Three async styles: error-first callbacks `(err, data) => {}`, Promises, and async/await (syntactic sugar over Promises).
- async/await: an `async` function returns a Promise; `await` pauses within it until the Promise settles. Always wrap awaits in try/catch, or the rejection becomes an unhandled rejection.
- Run in parallel with `Promise.all` (fails fast on first rejection), `Promise.allSettled` (waits for all), `Promise.race`, `Promise.any`.
- "Callback hell" is mitigated by Promises/async-await. Never block the event loop with long synchronous CPU work — offload to worker threads or a separate service.

## Modules
- CommonJS: `require()` / `module.exports`, synchronous, has a require cache (a module is evaluated once and cached by resolved path). ES Modules: `import`/`export`, asynchronous, static analysis, top-level await. `.mjs` or `"type":"module"` in package.json selects ESM.
- `package.json` defines dependencies, scripts, entry point; `package-lock.json` pins exact versions. `dependencies` vs `devDependencies` vs `peerDependencies`.

## Streams & Buffers
- Streams process data in chunks instead of loading everything into memory: Readable, Writable, Duplex, Transform. Use `.pipe()` (or `pipeline()` for proper error handling/cleanup) to connect them. Great for large files and proxying.
- Buffers are fixed-size raw binary data outside the V8 heap.
- Backpressure: when a writable stream can't keep up, it signals the readable to pause; `pipe`/`pipeline` handle this automatically.

## Express & Web
- Express middleware are functions `(req, res, next)` executed in order; call `next()` to pass control, or `next(err)` to jump to error-handling middleware `(err, req, res, next)`.
- Middleware uses: body parsing, logging, auth, CORS, rate limiting, error handling. Order matters; error handlers go last.
- Auth: stateless JWT (signed token in Authorization header) vs session cookies (server-side session store). Hash passwords with bcrypt/argon2, never store plaintext.
- REST vs GraphQL: REST has multiple endpoints and can over/under-fetch; GraphQL has one endpoint with a typed query the client shapes.

## Scaling & Reliability
- Node is single-threaded per process; use the `cluster` module or a process manager (PM2) to fork one process per CPU core and load-balance, or run behind a reverse proxy (nginx) with multiple instances.
- `worker_threads` for CPU-bound work sharing memory; `child_process` (spawn/exec/fork) for separate processes.
- Handle `uncaughtException` and `unhandledRejection` for logging, but let the process restart (crash-only) rather than continuing in a bad state.
- Graceful shutdown: stop accepting new connections, drain in-flight requests, close DB pools on SIGTERM.

## Performance & Debugging
- Don't block the event loop: avoid large synchronous JSON.parse/loops, sync fs calls, or heavy crypto on the main thread.
- Tools: `--inspect` + Chrome DevTools, `clinic.js`, `node --prof`, `console.time`. Monitor event-loop lag.
- Caching (Redis), connection pooling, compression, and streaming responses improve throughput.

## Security
- Validate/sanitize input (avoid injection), use `helmet` for headers, configure CORS explicitly, rate-limit, keep dependencies patched (`npm audit`), never trust client data, use parameterized DB queries.

## Common quick answers
- Why is Node good for I/O-heavy apps? Non-blocking event loop handles many concurrent connections cheaply on one thread.
- Why is Node bad for CPU-heavy work? A long synchronous computation blocks the single event-loop thread and stalls all requests.
- `setImmediate` vs `process.nextTick`? nextTick fires before the event loop continues (and before Promise microtasks); setImmediate fires in the check phase after I/O.
- How to handle errors in async/await? try/catch around awaits; centralized Express error middleware; handle unhandledRejection.
