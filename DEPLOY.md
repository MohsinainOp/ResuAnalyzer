# Deploy in about 10 minutes (Render, free tier)

1. **Push to GitHub.** Create a new repo, then:
   ```bash
   git init && git add . && git commit -m "Talk to Syed: voice AI portfolio agent"
   git branch -M main && git remote add origin https://github.com/<you>/talk-to-syed.git && git push -u origin main
   ```
   `.env` is git-ignored, so your keys are never committed.

2. **Create the service.** On [render.com](https://render.com): New → Web Service → connect the repo →
   Language/Runtime: **Docker**. Render builds the included `Dockerfile` (it honours `$PORT`).

3. **Set environment variables** (Environment tab):
   | Variable | Value |
   |---|---|
   | `LLM_API_KEY` | your OpenRouter or OpenAI key (optional, enables fluent answers) |
   | `LLM_BASE_URL` / `LLM_MODEL` | defaults work with OpenRouter |
   | `RESEND_API_KEY` | from resend.com, so approved messages reach your inbox |
   | `OWNER_EMAIL` | `colleagebrain@gmail.com` |
   | `RATE_LIMIT_PER_MIN` | `20` (protects your API credit) |

   With Resend's default sender (`onboarding@resend.dev`) mail can only be delivered to the email you
   signed up to Resend with, so sign up with `colleagebrain@gmail.com`.

4. **Health check path:** `/api/health`. Deploy, then open your `https://<name>.onrender.com` URL.

5. **Test like a recruiter:** ask a question, ask something off-topic, then say "I want to hire Syed"
   and approve. Check your inbox.

## Things to know
- Free instances sleep after inactivity, so the first visit can take about a minute to wake. Mention this or use a paid instance before sending the link to recruiters.
- Without `RESEND_API_KEY`, approved messages are written to `outbox/messages.jsonl` on the instance's disk, which is **wiped on redeploy**. Set the key before going live.
- Put a spending cap on your LLM key. The per-IP rate limit helps but is in-memory per instance.
- Railway and Fly.io work the same way from the same Dockerfile.
