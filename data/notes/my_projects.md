# My projects and experience (Muhammad Faizan Anwar)

Full-stack and AI engineer based in Islamabad, Pakistan. About 2 years of professional experience. React and Next.js on the front end, Python (Django REST Framework, FastAPI) and Node on the back end, AWS underneath. Founder of Zune (zune.studio). Portfolio at m-faizananwar.com.

## werkr (LYTE Studios, Belgium) — Full-stack Engineer, Dec 2024 to present
- Main engineer on werkr, a live staffing and payroll platform in Belgium.
- Flutter apps on iOS and Android (push notifications, GPS, Google Maps) and a Flutter web admin panel, all on one Django REST backend with PostgreSQL, Celery and Redis on AWS (ECS, RDS).
- Owns features from database design to production release.
- Found and fixed a government payroll integration that was failing silently. Approach: added structured logging and an audit trail first, then traced each failure through the submit-and-reconcile flow.
- Brought the cloud setup under Terraform, moved the production database into private subnets, and shipped access control, login protection and GDPR privacy work as staged rollouts with a rollback plan.
- Good story for "debugging a hard production issue": make the failure visible first (logging, audit trail), then fix with evidence.

## Tinrate (tinrate.io)
- Built sign-in, booking and payments (Mollie, Google Meet) for a marketplace for paid one-to-one video calls with experts.

## ProjectFlow AI (projectflowai.io) — Particula Tech, Jun 2025 to Mar 2026
- Built it from scratch: a B2B SaaS that turns a team's chats and documents into tasks, risks and forecasts.
- RAG and agent workflows on LangChain and LangGraph, multi-model routing through OpenRouter, answers streamed live, structured reports product teams act on.
- Product lead on ProjectFlow, decided what the team built next, and mentored an intern for six months.

## OnHealth (on-health.ru) — Particula Tech
- Nutrition app: photograph a meal, a vision model estimates its macros, and the app rebuilds the meal plan. Supabase with row-level security, English and Russian.

## Zune (zune.studio) — Founder, Dec 2025 to present
- Design, software and AI studio. Runs client builds end to end, from the first call through design, build, launch and support, at a fixed price with the code handed over.

## Blovio (blovio.com)
- AI telephonist for veterinary practices. Answers the calls a clinic misses, books the appointment or takes a message, and reads the on-call text out of hours. Built its product side with LYTE.

## Amplio (amplio-mvp.vercel.app), 2026
- Marketplace where brands book LinkedIn creators for paid posts. Creators are ranked against the brief, the fee is held in the brand's wallet until the creator accepts, every click is traced back to the creator who earned it, and an AI agent can run the whole booking from a chat, asking before it changes anything.

## Atlas (atlas.m-faizananwar.com), 2026
- AI DevOps agent that investigates a failure, writes the fix, and is only allowed to open a pull request once it proves the same command fails before the fix and passes after it in an isolated container. Also writes and policy-checks Terraform for AWS, GCP and Azure.

## Propivue, 2026 (client project)
- Turns real-estate listing photos into a branded property reel. Generative clips from ten video models behind one adapter, an FFmpeg pipeline for voiceover, captions and title cards, and a member site plus admin console in Next.js.

## Flowra, 2026
- Led a team of six building an assistant that reads team chat on Slack, Discord and Telegram, checks it against real GitHub activity, and proposes Jira updates for a person to approve.

## MogDesk, 2025
- Founded a multi-tenant helpdesk SaaS: isolated workspace per customer, roles, MFA and an AI assistant that drafts support replies.

## Dash, 2026
- Real-time speech pipeline: voice activity detection, Whisper transcription, a BiLSTM question classifier, retrieval from ChromaDB with a reranker, and streamed LLM answers in a PyQt overlay.

## Education
- BS Computer Science, NUST (SEECS), Islamabad.
