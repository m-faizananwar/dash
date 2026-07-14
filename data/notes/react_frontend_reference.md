# React & Frontend Interview Reference (Frontend Developer, React)

## React core
- React is a declarative, component-based UI library. You describe what the UI should look like for a given state, and React efficiently updates the DOM.
- JSX is syntactic sugar compiled (by Babel) to `React.createElement` calls. Components are functions returning JSX; they must return a single root (or a Fragment `<>...</>`).
- The Virtual DOM is an in-memory tree; on state change React re-renders, diffs (reconciliation) against the previous tree, and applies the minimal real-DOM updates. `key` props give list items stable identity so diffing is correct and efficient — never use array index as key for reorderable lists.
- One-way data flow: data passes down via props; children communicate up via callbacks. "Lifting state up" moves shared state to the nearest common ancestor.

## Hooks
- `useState` — local state; setter can take an updater function `setX(prev => ...)` to avoid stale closures.
- `useEffect` — side effects (data fetching, subscriptions, DOM). Runs after render; the dependency array controls when it re-runs; return a cleanup function to avoid leaks. `[]` = run once on mount. `useLayoutEffect` runs synchronously before paint (for measuring/avoiding flicker).
- `useContext` — read a Context value without prop drilling.
- `useRef` — mutable value that persists across renders without causing re-render; also holds DOM refs.
- `useMemo` — memoize an expensive computed value; `useCallback` — memoize a function identity so child components (wrapped in `React.memo`) don't re-render needlessly.
- `useReducer` — state via a reducer for complex/related state transitions.
- Rules of Hooks: only call at the top level of a component/custom hook, never in conditions or loops; only in React functions. Custom hooks (`useSomething`) compose built-in hooks to reuse stateful logic.

## Rendering & performance
- A component re-renders when its state or props change, or its parent re-renders. Avoid unnecessary re-renders with `React.memo`, `useMemo`, `useCallback`, stable keys, and by not creating new object/array/function literals in props each render.
- Code-split with `React.lazy` + `Suspense` and dynamic `import()` to reduce bundle size; lazy-load routes and heavy components.
- Virtualize long lists (react-window / react-virtualized). Debounce/throttle expensive handlers. Measure with the React DevTools Profiler and Lighthouse.
- Keys, batching (React 18 auto-batches state updates), and avoiding inline anonymous functions in hot paths all help.

## State management
- Local state (`useState`/`useReducer`) → lift up → Context for low-frequency global state (theme, auth). For large/complex app state use Redux Toolkit, Zustand, Jotai, or Recoil. React Query / TanStack Query or SWR for server state (caching, revalidation) — don't hand-roll fetch caching.

## Data fetching & APIs
- Fetch in `useEffect` or via a data library; handle loading/error/success states. Abort in-flight requests on unmount with `AbortController`. Use RESTful endpoints (GET/POST/PUT/PATCH/DELETE) or GraphQL. Handle auth tokens, retries, and error boundaries for render errors (`componentDidCatch` / error boundary components).

## JavaScript essentials
- Closures, hoisting, `this` binding, `call`/`apply`/`bind`, prototypes and the prototype chain.
- `var` (function-scoped, hoisted) vs `let`/`const` (block-scoped). `==` vs `===` (strict, no coercion). Truthy/falsy.
- Event loop: call stack, task/macrotask queue (setTimeout) and microtask queue (Promises) — microtasks drain before the next macrotask.
- Promises, async/await, `Promise.all/allSettled/race`. Array methods: map/filter/reduce/find/some/every. Destructuring, spread/rest, optional chaining `?.`, nullish coalescing `??`, modules (import/export).
- Event delegation, bubbling vs capturing, `preventDefault`/`stopPropagation`. Debounce vs throttle.

## HTML5, CSS3 & responsive/accessible UI
- Semantic HTML (`header`, `nav`, `main`, `section`, `article`, `footer`, `button` vs clickable div) improves accessibility and SEO.
- CSS layout: Flexbox (1-D) and Grid (2-D); the box model; positioning; specificity and the cascade. Responsive design with mobile-first media queries, relative units (rem/%/vw), and `max-width`.
- Accessibility (a11y): use semantic elements, `alt` text, labels for inputs, sufficient color contrast, keyboard navigation and focus management, ARIA roles only when native semantics aren't enough. Test with axe / screen readers.
- Cross-browser: use feature detection, autoprefixing, and test in multiple browsers. Modern tooling: Vite/Webpack, ESLint/Prettier, TypeScript.

## Testing
- Unit/integration: Jest + React Testing Library (test behavior/DOM as a user, query by role/label, not implementation details). E2E: Cypress or Playwright. Mock network with MSW.

## Common quick answers
- Why keys in lists? Stable identity for reconciliation — correct, efficient updates; avoid index keys for dynamic lists.
- Controlled vs uncontrolled input? Controlled = value driven by React state (`value` + `onChange`); uncontrolled = DOM holds the value (read via ref).
- useMemo vs useCallback? useMemo memoizes a computed VALUE; useCallback memoizes a FUNCTION reference.
- How to prevent unnecessary re-renders? React.memo, memoized props/callbacks, stable keys, splitting components, moving state down.
- Reconciliation? React's diffing of the new vs previous virtual DOM tree to compute minimal real-DOM mutations.
